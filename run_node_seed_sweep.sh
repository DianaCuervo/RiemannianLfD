#!/bin/bash

# NODE seed sweep: for each (shape, beta, seed) in RUNS, trains energy_only and energy_imitation,
# then benchmarks both variants (reactivity + standard suites, NODE only — graph/stochman don't
# depend on seed, so they're skipped here). Train and benchmark only.
RUNS=("N:5:2024" "N:10:2024")
VARIANTS=(energy_only energy_imitation)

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

for run in "${RUNS[@]}"; do
    IFS=: read -r shape beta seed <<< "$run"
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

if [ ${#FAILED[@]} -eq 0 ]; then
    echo "🎉 ALL NODE SEED SWEEP RUNS COMPLETED!"
else
    echo "================================================================="
    echo "⚠️ Sweep finished with ${#FAILED[@]} failed run(s):"
    for f in "${FAILED[@]}"; do echo "   ❌ $f"; done
    echo "================================================================="
    exit 1
fi
