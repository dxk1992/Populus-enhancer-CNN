#!/bin/bash

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${PROJECT_ROOT}"

mkdir -p logs
mkdir -p results/dl_binary_enhancer_like_vs_inactive_leave_one_chr_out


# ============================================================
# Frozen 10-seed manifest
# ============================================================

SEEDS=(
    42
    123
    2026
    664684501
    859609197
    105651906
    977183659
    1487811888
    691137218
    1193477591
)


# ============================================================
# Check whether one model is already complete
# ============================================================

is_complete() {

    outdir="$1"

    required_files=(
        "best_model.pt"
        "training_history.tsv"
        "final_metrics.tsv"
        "valid_predictions.tsv"
        "test_predictions.tsv"
        "data_summary.json"
    )

    for file in "${required_files[@]}"
    do

        if [[ ! -s "${outdir}/${file}" ]]
        then
            return 1
        fi

    done

    return 0
}


# ============================================================
# Submit LOCO × seed jobs
# ============================================================

n_complete=0
n_submitted=0
n_existing_jobs=0


for chr in chr{1..19}
do

    input_dir="input/dl_input_leave_one_chr_out/fold_${chr}"

    # --------------------------------------------------------
    # Input QC
    # --------------------------------------------------------

    for file in \
        train.fa \
        valid.fa \
        test.fa \
        train_labels.tsv \
        valid_labels.tsv \
        test_labels.tsv
    do

        if [[ ! -s "${input_dir}/${file}" ]]
        then
            echo "ERROR: missing input:"
            echo "${input_dir}/${file}"
            exit 1
        fi

    done


    for seed in "${SEEDS[@]}"
    do

        outdir="results/dl_binary_enhancer_like_vs_inactive_leave_one_chr_out/fold_${chr}/seed_${seed}"

        job_name="dl10_${chr}_${seed}"


        # ----------------------------------------------------
        # Skip models that are already complete
        # ----------------------------------------------------

        if is_complete "${outdir}"
        then

            echo "[COMPLETE] ${chr} seed=${seed}"

            n_complete=$((n_complete + 1))

            continue
        fi


        # ----------------------------------------------------
        # Skip jobs already present in LSF
        # ----------------------------------------------------

        if bjobs -noheader -J "${job_name}" 2>/dev/null | grep -q .
        then

            echo "[RUN/PEND] ${chr} seed=${seed}"

            n_existing_jobs=$((n_existing_jobs + 1))

            continue
        fi


        echo "[SUBMIT] ${chr} seed=${seed}"


        mkdir -p "${outdir}"


        # ----------------------------------------------------
        # Exactly the same training setup as original pipeline
        # ----------------------------------------------------

        bsub \
          -J "${job_name}" \
          -q normal \
          -n 4 \
          -R "span[hosts=1]" \
          -o "logs/dl_loco_10seed_${chr}_${seed}.%J.out" \
          -e "logs/dl_loco_10seed_${chr}_${seed}.%J.err" \
          "cd ${PROJECT_ROOT} && \
           ${PYTHON_BIN} scripts/train_binary_enhancer_like_vs_inactive_cnn.py \
             --input_dir ${input_dir} \
             --outdir ${outdir} \
             --epochs 50 \
             --batch_size 64 \
             --lr 0.001 \
             --seed ${seed} \
             --patience 8"


        n_submitted=$((n_submitted + 1))

    done
done


echo
echo "============================================================"
echo "LOCO 10-seed submission summary"
echo "============================================================"
echo "Complete models : ${n_complete}"
echo "Existing jobs   : ${n_existing_jobs}"
echo "Submitted jobs  : ${n_submitted}"
echo "Expected total  : 190"
echo "============================================================"
