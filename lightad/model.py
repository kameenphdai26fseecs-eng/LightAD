"""LightAD model: frozen DINOv2 + small adapter + training-free patch-contrast feature (+ optional LoRA)."""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = {
    # name used on the command line -> timm model id (weights come from the Hugging Face hub)
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
    # DINOv2 with 4 register tokens: cleaner patch features (fewer high-norm "artifact" patches) [Darcet et al., ICLR 2024]
    "dinov2reg_vits14": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov2reg_vitb14": "vit_base_patch14_reg4_dinov2.lvd142m",
    "dinov2reg_vitl14": "vit_large_patch14_reg4_dinov2.lvd142m",
}


def layer_set(name: str, depth: int):
    """Named sets of 0-based block indices, defined relative to the backbone depth (12 for S/B, 24 for L)."""
    d = depth
    sets = {"default": [d // 4 - 1, d // 2 - 1, 3 * d // 4 - 1, d - 1],
            "last": [d - 1],
            "upper2": [3 * d // 4 - 1, d - 1],
            "upper3": [d // 2 - 1, 3 * d // 4 - 1, d - 1],
            "middle2": [d // 2 - 1, 3 * d // 4 - 1],
            "mid_range": list(range(d // 2 - 1, 3 * d // 4)),        # every block from the middle to 3/4 depth
            "lower_mid": [d // 3 - 1, d // 2 - 1]}
    return sets[name]


def backbone_depth(backbone: str) -> int:
    return 24 if "vitl" in backbone else 12


# --------------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen. B starts at zero so training starts from the frozen model."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = (alpha or rank) / rank
        self.A = nn.Parameter(torch.empty(rank, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale


def add_lora(vit: nn.Module, rank: int, n_blocks: int):
    """Wrap the qkv projection of the last `n_blocks` transformer blocks with LoRA."""
    blocks = vit.blocks
    for blk in list(blocks)[-n_blocks:]:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank)


# --------------------------------------------------------------------------- patch contrast
def _local_exclusion(h, w, radius, device):
    """(N, N) boolean mask that is True for patch pairs within `radius` patches of each other (incl. self)."""
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    yy, xx = yy.flatten(), xx.flatten()
    return ((yy[:, None] - yy[None, :]).abs() <= radius) & ((xx[:, None] - xx[None, :]).abs() <= radius)


def patch_contrast_multi(feat: torch.Tensor, k_fracs=(0.05,), radius: int = 0) -> torch.Tensor:
    """Training-free within-image anomaly score for several neighbourhood sizes.

    feat: (B, C, h, w). For every patch: 1 - mean cosine similarity to its k most similar patches in the
    same image, ignoring itself and (if radius > 0) patches within `radius` of it, so that a defect cannot be
    "explained" by its own surroundings. A defect patch has few look-alikes elsewhere, so it scores high.
    Computed in float32 (similarities are close to 1, where float16 is too coarse). Returns (B, len(k_fracs), h, w).
    """
    b, c, h, w = feat.shape
    with torch.autocast(device_type=feat.device.type, enabled=False):
        x = F.normalize(feat.float().flatten(2).transpose(1, 2), dim=-1)  # B, N, C
        sim = torch.bmm(x, x.transpose(1, 2))                              # B, N, N
        n = sim.shape[-1]
        excl = _local_exclusion(h, w, radius, sim.device) if radius > 0 else torch.eye(n, dtype=torch.bool, device=sim.device)
        sim = sim.masked_fill(excl.unsqueeze(0), -2.0)
        ks = [max(1, int(round(f * n))) for f in k_fracs]
        top = sim.topk(max(ks), dim=-1).values.cumsum(-1)                 # B, N, kmax (descending)
        maps = [1.0 - top[..., k - 1] / k for k in ks]
    return torch.stack(maps, 1).view(b, len(ks), h, w)


def patch_contrast(feat: torch.Tensor, k_frac: float = 0.05, radius: int = 0) -> torch.Tensor:
    """Single neighbourhood size version of patch_contrast_multi. Returns (B, 1, h, w)."""
    return patch_contrast_multi(feat, (k_frac,), radius)


# --------------------------------------------------------------------------- model
class LightAD(nn.Module):
    def __init__(self, backbone: str = "dinov2_vitb14", layers=None, image_size: int = 448,
                 proj_dim: int = 64, hidden: int = 64, use_contrast: bool = True, contrast_k_frac: float = 0.05,
                 head: str = "adapter", lora_rank: int = 0, lora_blocks: int = 4, pretrained: bool = True,
                 norm: str = "gn", contrast_norm: str = "global", contrast_skip: bool = True,
                 contrast_k_fracs=(0.01, 0.05, 0.2)):
        super().__init__()
        model_id = BACKBONES.get(backbone, backbone)
        self.vit = timm.create_model(model_id, pretrained=pretrained, img_size=image_size, dynamic_img_size=True)
        for p in self.vit.parameters():
            p.requires_grad = False
        depth = len(self.vit.blocks)
        # default: 4 evenly spaced layers ending at the last block (ViT-B: 3, 6, 9, 12 in 1-based terms)
        self.layers = list(layers) if layers else [depth // 4 - 1, depth // 2 - 1, 3 * depth // 4 - 1, depth - 1]
        self.lora_rank = lora_rank
        if lora_rank > 0:
            add_lora(self.vit, lora_rank, lora_blocks)
        c = self.vit.embed_dim
        L = len(self.layers)
        self.head_type = head
        self.use_contrast = (use_contrast and head == "adapter") or head == "contrast"
        self.contrast_k_frac = contrast_k_frac
        # v3 ("contrast" head) sees several neighbourhood sizes; v1/v2 use the single contrast_k_frac
        self.k_fracs = tuple(contrast_k_fracs) if head == "contrast" else (contrast_k_frac,)
        nC = L * len(self.k_fracs)
        if head == "linear":
            # baseline: one 1x1 conv on the last selected layer only, no contrast
            self.head = nn.Conv2d(c, 1, 1)
        elif head == "contrast":
            # v3: the head sees ONLY the calibrated contrast maps, never the raw DINOv2 features, so it can learn
            # what anomalous contrast patterns look like (lines, blobs) but cannot memorise the training products.
            self.head = nn.Sequential(
                nn.Conv2d(nC, hidden // 2, 3, padding=1), nn.GroupNorm(8, hidden // 2), nn.GELU(),
                nn.Conv2d(hidden // 2, hidden // 2, 3, padding=1), nn.GroupNorm(8, hidden // 2), nn.GELU(),
                nn.Conv2d(hidden // 2, 1, 1),
            )
        elif head == "adapter":
            self.proj = nn.ModuleList([nn.Conv2d(c, proj_dim, 1) for _ in range(L)])
            in_ch = proj_dim * L + (L if self.use_contrast else 0)
            # GroupNorm keeps no running statistics, so nothing learned from the training domain's
            # feature statistics is carried to the test domain (BatchNorm did, in v1).
            Norm = (lambda ch: nn.GroupNorm(8, ch)) if norm == "gn" else nn.BatchNorm2d
            self.head = nn.Sequential(
                nn.Conv2d(in_ch, hidden, 3, padding=1), Norm(hidden), nn.GELU(),
                nn.Conv2d(hidden, hidden, 3, padding=1), Norm(hidden), nn.GELU(),
                nn.Conv2d(hidden, 1, 1),
            )
        else:
            raise ValueError(head)
        # contrast normalisation: "global" = one fixed mean/std per layer measured on normal training
        # images (keeps absolute values, so a defect-free image stays low); "image" = per-image z-score (v1).
        self.contrast_norm = contrast_norm
        self.register_buffer("contrast_mu", torch.zeros(nC))
        self.register_buffer("contrast_sd", torch.ones(nC))
        # skip path: the prediction starts as a calibrated copy of the training-free contrast score and
        # the adapter learns a correction on top (its last layer starts at zero).
        self.contrast_skip = contrast_skip and self.use_contrast
        if self.contrast_skip:
            self.skip = nn.Conv2d(nC, 1, 1)
            nn.init.constant_(self.skip.weight, 1.0 / nC)
            nn.init.constant_(self.skip.bias, -3.0)
            nn.init.zeros_(self.head[-1].weight)
            nn.init.zeros_(self.head[-1].bias)

    # ---- helpers
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def n_trainable(self):
        return sum(p.numel() for p in self.trainable_parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        if self.lora_rank == 0:
            self.vit.eval()  # frozen backbone always in eval mode
        return self

    def features(self, x):
        grad = self.lora_rank > 0 and self.training
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            feats = self.vit.forward_intermediates(x, indices=self.layers, output_fmt="NCHW", intermediates_only=True)
        # per-patch LayerNorm over channels (parameter-free) so layers are on a common scale
        return [F.layer_norm(f.permute(0, 2, 3, 1), (f.shape[1],)).permute(0, 3, 1, 2).contiguous() for f in feats]

    def contrast_maps(self, feats):
        if len(self.k_fracs) == 1:
            return torch.cat([patch_contrast(f.float(), self.k_fracs[0]) for f in feats], 1)
        return torch.cat([patch_contrast_multi(f.float(), self.k_fracs) for f in feats], 1)

    # ---- forward
    def forward(self, x):
        """Returns dict with 'logits' (B,1,H,W) at input resolution and 'patch_logits' at patch resolution."""
        feats = self.features(x)
        if self.head_type == "linear":
            z = self.head(feats[-1].float())
        elif self.head_type == "contrast":
            cn = self._norm_contrast(self.contrast_maps(feats))
            z = self.head(cn)
            if self.contrast_skip:
                z = z + self.skip(cn)
        else:
            parts = [p(f.float()) for p, f in zip(self.proj, feats)]
            cn = None
            if self.use_contrast:
                cn = self._norm_contrast(self.contrast_maps(feats))
                parts.append(cn)
            z = self.head(torch.cat(parts, 1))
            if self.contrast_skip:
                z = z + self.skip(cn)
        logits = F.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return {"logits": logits, "patch_logits": z}

    def _norm_contrast(self, cm):
        if self.contrast_norm == "image":
            mu = cm.mean((2, 3), keepdim=True)
            sd = cm.std((2, 3), keepdim=True) + 1e-6
        else:
            mu = self.contrast_mu.view(1, -1, 1, 1)
            sd = self.contrast_sd.view(1, -1, 1, 1)
        return (cm - mu) / sd

    @torch.no_grad()
    def calibrate_contrast(self, loader, device, max_batches: int = 16):
        """Measure the mean/std of the raw contrast score per layer on normal (defect-free) images."""
        was = self.training
        self.eval()
        vals = []
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            feats = self.features(batch["image"].to(device))
            vals.append(self.contrast_maps(feats).transpose(0, 1).flatten(1).cpu())
        v = torch.cat(vals, 1)
        self.contrast_mu.copy_(v.mean(1).to(self.contrast_mu.device))
        self.contrast_sd.copy_((v.std(1) + 1e-6).to(self.contrast_sd.device))
        self.train(was)
        return self.contrast_mu.tolist(), self.contrast_sd.tolist()

    @torch.no_grad()
    def contrast_raw(self, img, k_fracs, radius: int = 0, feat_pool: int = 1):
        """Per-layer, per-neighbourhood-size contrast maps at patch resolution: (B, L*K, h, w).
        feat_pool > 1 first averages each patch's features with its neighbours (feat_pool x feat_pool window)."""
        feats = self.features(img)
        if feat_pool > 1:
            feats = [F.avg_pool2d(f, feat_pool, stride=1, padding=feat_pool // 2, count_include_pad=False) for f in feats]
        return torch.cat([patch_contrast_multi(f, k_fracs, radius) for f in feats], 1)

    @torch.no_grad()
    def calibrate_training_free(self, loader, device, k_fracs, radius=0, feat_pool=1, max_batches=8):
        """Per-layer mean/std of the raw contrast on normal images (from the dev dataset, never the test dataset),
        so that layers with larger raw values do not dominate the average."""
        vals = []
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            cm = self.contrast_raw(batch["image"].to(device), tuple(k_fracs), radius, feat_pool)
            vals.append(cm.transpose(0, 1).flatten(1).float().cpu())
        v = torch.cat(vals, 1)
        self.tf_mu = v.mean(1).to(device)
        self.tf_sd = (v.std(1) + 1e-6).to(device)
        return self.tf_mu.tolist(), self.tf_sd.tolist()

    @torch.no_grad()
    def contrast_only(self, x, k_fracs=None, radius: int = 0, tta: bool = False, feat_pool: int = 1):
        """Training-free anomaly map: patch contrast averaged over the selected layers and neighbourhood sizes.
        If calibrate_training_free() was called, each layer is standardised first. tta=True also scores the
        horizontally flipped image and averages the two maps."""
        k_fracs = tuple(k_fracs) if k_fracs else (self.contrast_k_frac,)
        mu, sd = getattr(self, "tf_mu", None), getattr(self, "tf_sd", None)

        def one(img):
            cm = self.contrast_raw(img, k_fracs, radius, feat_pool)
            if mu is not None:
                cm = (cm - mu.view(1, -1, 1, 1)) / sd.view(1, -1, 1, 1)
            cm = cm.mean(1, keepdim=True)
            return F.interpolate(cm, size=img.shape[-2:], mode="bilinear", align_corners=False)

        m = one(x)
        if tta:
            m = 0.5 * (m + one(torch.flip(x, dims=[-1])).flip(dims=[-1]))
        return m


class ContrastEnsemble(nn.Module):
    """Averages the training-free maps of several backbones (each with its own layers and calibration)."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.layers = [m.layers for m in members]

    @torch.no_grad()
    def contrast_only(self, x, **kw):
        return torch.stack([m.contrast_only(x, **kw) for m in self.members]).mean(0)


def image_score(prob_map: torch.Tensor, top_frac: float = 0.01) -> torch.Tensor:
    """Image-level score = mean of the top 1% pixel scores (robust alternative to the max)."""
    flat = prob_map.flatten(1)
    k = max(1, int(top_frac * flat.shape[1]))
    return flat.topk(k, dim=1).values.mean(1)


# --------------------------------------------------------------------------- losses
def focal_loss(logits, target, gamma: float = 2.0, alpha: float = 0.75):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return (a_t * (1 - p_t) ** gamma * ce).mean()


def dice_loss(logits, target, eps: float = 1.0):
    p = torch.sigmoid(logits).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    return (1 - (2 * inter + eps) / (p.sum(1) + t.sum(1) + eps)).mean()
