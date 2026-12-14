#!/usr/bin/env bash
# All LightAD experiments, in priority order. Usage:
#   VISA=/data/visa MVTEC=/data/mvtec DTD=/data/dtd bash run_experiments.sh 1      # tier 1 only
#   ... bash run_experiments.sh 2      # tiers 1 and 2, and so on
# Approximate times on one T4 (ViT-B/14, 448 px): ~20 min per 3000-iteration run + ~3 min evaluation.
set -euo pipefail
TIER=${1:-1}
: "${VISA:?set VISA}"; : "${MVTEC:?set MVTEC}"; DTD=${DTD:-}
OUT=${OUT:-runs}
ITERS=${ITERS:-3000}            # main runs
ABL_ITERS=${ABL_ITERS:-2000}    # ablations (shorter to save GPU time)
DTD_ARG=""; [ -n "$DTD" ] && DTD_ARG="--dtd-root $DTD"
EXTRA=${EXTRA:-}                # extra flags for every training run, e.g. "--workers 2 --batch-size 4"
EVAL_EXTRA=${EVAL_EXTRA:-}      # extra flags for evaluate.py
P1="--train-dataset visa --train-root $VISA --test-dataset mvtec --test-root $MVTEC $DTD_ARG"
P2="--train-dataset mvtec --train-root $MVTEC --test-dataset visa --test-root $VISA $DTD_ARG"

run() { local name=$1; shift; if [ -f "$OUT/$name/eval/metrics.json" ]; then echo "skip $name (done)"; return; fi
        echo "=== $name"; python train.py "$@" $EXTRA --out "$OUT/$name" 2>&1 | tee "$OUT/$name.log" | grep -E "iter .*000/|MEAN|trainable|Error" || true; }
mkdir -p "$OUT"

# Run names: "p1_full_s0" / "p2_full_s0" (if present) are design v1. "*_v2_*" = v2 (DINOv2 features + calibrated
# contrast skip + GroupNorm). "*_v3_*" = v3 (head sees only multi-scale contrast maps, ~13k parameters).
# Tiers 2-3 use the design in DESIGN (default v3); set DESIGN=v2 to run the ablations on v2 instead.
DESIGN=${DESIGN:-v3}
if [ "$DESIGN" = "v3" ]; then DFLAGS="--head contrast"; else DFLAGS=""; fi

evalonly() { local name=$1; shift; if [ -f "$OUT/$name/metrics.json" ]; then echo "skip $name (done)"; return; fi
            echo "=== $name"; python evaluate.py "$@" $EVAL_EXTRA --out "$OUT/$name" 2>&1 | tee "$OUT/$name.log" | grep -E "MEAN|warning|Error" || true; }

# ---------------- Tier 1: the main result (RQ1) + training-free and linear baselines
evalonly p1_contrast_only --contrast-only --backbone dinov2_vitb14 --test-dataset mvtec --test-root "$MVTEC"
evalonly p2_contrast_only --contrast-only --backbone dinov2_vitb14 --test-dataset visa --test-root "$VISA"
run p1_linear_s0 $P1 --iters $ABL_ITERS --seed 0 --head linear
run p1_v2_s0     $P1 --iters $ITERS --seed 0
run p2_v2_s0     $P2 --iters $ITERS --seed 0
run p1_v3_s0     $P1 --iters $ITERS --seed 0 --head contrast
run p2_v3_s0     $P2 --iters $ITERS --seed 0 --head contrast
[ "$TIER" -lt 2 ] && exit 0

# ---------------- Tier 2: which parts matter (RQ2, RQ3), on design $DESIGN
D=$DESIGN
[ "$D" = "v2" ] && run p1_v2_no_contrast_s0 $P1 --iters $ABL_ITERS --seed 0 --no-contrast
run p1_${D}_no_skip_s0 $P1 --iters $ABL_ITERS --seed 0 $DFLAGS --no-contrast-skip
for g in texture cutpaste scratch crack holestain; do
  keep=$(echo texture cutpaste scratch crack holestain | tr ' ' '\n' | grep -v "^$g$" | tr '\n' ' ')
  run p1_${D}_without_${g}_s0 $P1 --iters $ABL_ITERS --seed 0 $DFLAGS --generators $keep
done
run p1_${D}_lora4_s0 $P1 --iters $ABL_ITERS --seed 0 $DFLAGS --lora-rank 4 --lora-blocks 4
[ "$TIER" -lt 3 ] && exit 0

# ---------------- Tier 3: seeds, P3, capacity, on design $DESIGN
run p1_${D}_s1 $P1 --iters $ITERS --seed 1 $DFLAGS
run p1_${D}_s2 $P1 --iters $ITERS --seed 2 $DFLAGS
run p3_${D}_real_anomalies_s0 $P1 --iters $ITERS --seed 0 $DFLAGS --real-anomalies
run p1_${D}_lora8_s0 $P1 --iters $ABL_ITERS --seed 0 $DFLAGS --lora-rank 8 --lora-blocks 4
run p1_${D}_vits_s0  $P1 --iters $ABL_ITERS --seed 0 $DFLAGS --backbone dinov2_vits14
run p1_${D}_no_capsules_s0 $P1 --iters $ABL_ITERS --seed 0 $DFLAGS --exclude-train-categories capsules

python tools/summarize.py "$OUT" --out "$OUT/results_table.md"
