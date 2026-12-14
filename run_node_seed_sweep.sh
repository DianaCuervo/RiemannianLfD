#!/bin/bash

# NODE seed sweep: for each (shape, beta), trains energy_only and energy_imitation at one fixed
# seed, benchmarks both variants (standard + reactivity suites, NODE only — graph/stochman don't
# depend on seed and already have results, so they're skipped here), then rebuilds the
# "NODE Seed Variance" sheet of Benchmark Tests.xlsx. See .claude/node_seed_sweep_plan.md.
#
# Scope (TEMPORARY verification pass): Angle/beta=5, seeds 42 & 123 — Angle/beta=10 has now
# completed all 3 seeds (42, 123, 2024); this pass gives a beta=5 data point for comparison before
# committing to the full Angle/Leaf_1/N/Sine x beta{5,10} sweep.
SHAPES_BETAS=("Angle:5")
VARIANTS=(energy_only energy_imitation)

SEEDS=(42)

CLAUDE_DIR="/home/acm/Desktop/lsy/.claude"
SHEET_VENV_PYTHON="$CLAUDE_DIR/sheet_tools/.venv_openpyxl/bin/python"

# Run from the repo root (configs use relative paths) with the geodesic1 env, unless PYTHON is set
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/home/acm/miniconda3/envs/geodesic1/bin/python}"
# Non-interactive plotting backend: plt.show() must not block unattended runs (figures are still saved)
export MPLBACKEND=Agg

# Failed runs are collected here and listed at the end; the sweep continues with the next run
FAILED=()

train() {
    local label=$1
    shift
    "$PYTHON" main_new.py --mode train "$@"
    if [ $? -ne 0 ]; then
        echo "❌ CRASH DETECTED during $label"
        FAILED+=("$label")
    fi
}

bench() {
    local label=$1
    shift
    "$PYTHON" run_benchmark.py --framework node --device cpu "$@"
    if [ $? -ne 0 ]; then
        echo "❌ CRASH DETECTED during $label"
        FAILED+=("$label")
    fi
}

for sb in "${SHAPES_BETAS[@]}"; do
    shape="${sb%%:*}"
    beta="${sb##*:}"
    for seed in "${SEEDS[@]}"; do
        echo "================================================================="
        echo "🚀 TRAIN: Shape=$shape Beta=$beta Seed=$seed"
        echo "================================================================="
        for variant in "${VARIANTS[@]}"; do
            train "TRAIN $shape/$beta/$variant/seed$seed" \
                --dataset lasa --shape "$shape" --beta_scale "$beta" \
                --seed "$seed" --run_suffix_override "$variant"
        done

        node_variants=()
        for variant in "${VARIANTS[@]}"; do
            node_variants+=("${variant}_seed${seed}")
        done

        echo "================================================================="
        echo "🚀 BENCHMARK: Shape=$shape Beta=$beta Seed=$seed"
        echo "================================================================="
        bench "BENCH-REACT $shape/$beta/seed$seed" \
            --dataset lasa --shape "$shape" --beta_scale "$beta" \
            --suite reactivity --node_variants "${node_variants[@]}"
        bench "BENCH-STD $shape/$beta/seed$seed" \
            --dataset lasa --shape "$shape" --beta_scale "$beta" \
            --node_variants "${node_variants[@]}"
    done
done

# --- Sheet pipeline: refresh goal_success / reactivity_stats for every (shape,beta) with the
# seed-tagged variants, then rebuild the whole "NODE Seed Variance" sheet from what's on disk.
# ALL_SEEDS covers every seed trained so far for Angle/beta=5 (just this pass's two).
ALL_SEEDS=(42 123)
SHAPES_UNIQ=(Angle)
BETAS_UNIQ=(5)

for sb in "${SHAPES_BETAS[@]}"; do
    shape="${sb%%:*}"
    beta="${sb##*:}"
    "$PYTHON" "$CLAUDE_DIR/sheet_tools/goal_success_posthoc.py" "$shape" "$beta" --seeds "${ALL_SEEDS[@]}"
    "$PYTHON" "$CLAUDE_DIR/sheet_tools/reactivity_stats.py" "$shape" "$beta" \
        "$CLAUDE_DIR/reactivity_stats/${shape}_beta${beta}_seeds_reactivity_stats.json" --seeds "${ALL_SEEDS[@]}"
done

"$SHEET_VENV_PYTHON" "$CLAUDE_DIR/sheet_tools/write_seed_variance_sheet.py" \
    "$CLAUDE_DIR/Benchmark Tests.backup_node_seed_sweep.xlsx" \
    --shapes "${SHAPES_UNIQ[@]}" --betas "${BETAS_UNIQ[@]}" --seeds "${ALL_SEEDS[@]}"

if [ ${#FAILED[@]} -eq 0 ]; then
    echo "🎉 ALL NODE SEED SWEEP RUNS COMPLETED!"
else
    echo "================================================================="
    echo "⚠️ Sweep finished with ${#FAILED[@]} failed run(s):"
    for f in "${FAILED[@]}"; do echo "   ❌ $f"; done
    echo "================================================================="
    exit 1
fi
