#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import argparse
import importlib.util
import subprocess
import shutil
import sys
import os
import json
import re
import shlex

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(
    str(Path.cwd())
)

os.chdir(ROOT)

SCRIPT = ROOT / "scripts/FigS1_04_shuffled_10seed_LOCO.py"

TRAINER = ROOT / (
    "scripts/"
    "train_binary_enhancer_like_vs_inactive_cnn.py"
)

TRUE_INPUT = ROOT / "input/dl_input_leave_one_chr_out"

TRUE_RESULT = ROOT / (
    "results/"
    "dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
)

OUT = ROOT / (
    "results/Supplementary_Figures/"
    "FigS1_CNN/04_shuffled_10seed_LOCO"
)

MODEL_ROOT = OUT / "models"

LOG_DIR = OUT / "logs"

MANIFEST = OUT / "01_job_manifest.tsv"

ENV_FILE = OUT / "02_training_environment.json"

METRIC_FILE = ROOT / (
    "results/Manuscript_Fig2_audit/"
    "Fig2B_all_model_metrics.tsv"
)

SEEDS = [
    42,
    123,
    2026,
    664684501,
    859609197,
    105651906,
    977183659,
    1487811888,
    691137218,
    1193477591
]

CHRS = [f"chr{i}" for i in range(1, 20)]

MAX_CONCURRENT_JOBS = 12

REQUIRED = [
    "best_model.pt",
    "training_history.tsv",
    "final_metrics.tsv",
    "valid_predictions.tsv",
    "test_predictions.tsv",
    "data_summary.json",
    "permutation_audit.tsv"
]

for d in [OUT, MODEL_ROOT, LOG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Utilities
# ============================================================

def check(condition, message):

    if not condition:
        raise RuntimeError(message)


def detect_col(df, candidates):

    lookup = {
        str(c).lower(): c
        for c in df.columns
    }

    for c in candidates:
        if c.lower() in lookup:
            return lookup[c.lower()]

    raise ValueError(
        f"Missing columns: {candidates}\n"
        f"Available: {list(df.columns)}"
    )


def model_path(chrom, model_seed, perm_seed):

    return (
        MODEL_ROOT
        / f"perm_seed_{perm_seed}"
        / f"fold_{chrom}"
        / f"seed_{model_seed}"
    )


def is_complete(path):

    return (
        (path / "COMPLETE.json").is_file()
        and all(
            (path / f).is_file()
            and (path / f).stat().st_size > 0
            for f in REQUIRED
        )
    )


def find_training_python():

    candidates = []

    current = shutil.which("python")

    if current:
        candidates.append(Path(current))

    candidates.append(Path(sys.executable))

    for root in [
        Path.home() / "micromamba/envs",
        Path.home() / "miniconda3/envs",
        Path.home() / "anaconda3/envs",
        Path.home() / ".conda/envs"
    ]:

        if root.is_dir():

            candidates.extend(
                sorted(
                    root.glob("*/bin/python")
                )
            )

    seen = set()

    for p in candidates:

        p = p.absolute()

        if str(p) in seen:
            continue

        seen.add(str(p))

        if not p.is_file():
            continue

        cmd = [
            str(p),
            "-c",
            (
                "import torch, numpy, pandas, "
                "sklearn, matplotlib; "
                "print(torch.__version__)"
            )
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode == 0:

            print(
                "[PASS] CNN Python:",
                p
            )

            print(
                "[PASS] PyTorch:",
                result.stdout.strip()
            )

            return str(p)

    raise RuntimeError(
        "No existing Python environment contains "
        "the original CNN dependencies. "
        "No software was installed."
    )


# ============================================================
# 3. Freeze experiment manifest
# ============================================================

def prepare():

    check(
        TRAINER.is_file(),
        "Original CNN trainer missing"
    )

    true_metrics = pd.read_csv(
        METRIC_FILE,
        sep="\t"
    )

    true_metrics = true_metrics[
        true_metrics["split"] == "test"
    ]

    check(
        len(true_metrics) == 190,
        "Expected 190 formal true-label models"
    )

    expected_pairs = {
        (c, s)
        for c in CHRS
        for s in SEEDS
    }

    observed_pairs = set(
        zip(
            true_metrics["audit_chromosome"],
            true_metrics["audit_seed"]
        )
    )

    check(
        expected_pairs == observed_pairs,
        "Formal chromosome-seed manifest mismatch"
    )

    rows = []

    job_id = 0

    for replicate, model_seed in enumerate(
        SEEDS, 1
    ):

        perm_seed = 1000 + replicate

        for chrom in CHRS:

            job_id += 1

            input_dir = TRUE_INPUT / f"fold_{chrom}"

            for split in ["train", "valid", "test"]:

                for filename in [
                    f"{split}.fa",
                    f"{split}_labels.tsv"
                ]:

                    check(
                        (input_dir / filename).is_file(),
                        f"Missing input: {input_dir / filename}"
                    )

            rows.append({
                "Job_ID": job_id,
                "Replicate": replicate,
                "Chromosome": chrom,
                "Model_seed": model_seed,
                "Permutation_seed": perm_seed
            })

    manifest = pd.DataFrame(rows)

    check(
        len(manifest) == 190,
        "Expected 190 shuffled models"
    )

    manifest.to_csv(
        MANIFEST,
        sep="\t",
        index=False
    )

    training_python = find_training_python()

    ENV_FILE.write_text(
        json.dumps(
            {
                "training_python": training_python,
                "trainer": str(TRAINER),
                "epochs": 50,
                "batch_size": 64,
                "learning_rate": 0.001,
                "patience": 8,
                "permutation_unit": "region",
                "strategy": "global_within_split"
            },
            indent=2
        )
    )

    print("[PASS] 190-job manifest frozen")

    print("[OUTPUT]", MANIFEST)

    return manifest, training_python


# ============================================================
# 4. Submit LSF job array
# ============================================================

def submit():

    manifest, training_python = prepare()

    unfinished = []

    for r in manifest.itertuples(index=False):

        path = model_path(
            r.Chromosome,
            r.Model_seed,
            r.Permutation_seed
        )

        if not is_complete(path):

            unfinished.append(
                int(r.Job_ID)
            )

    print("Complete:", 190 - len(unfinished))
    print("Unfinished:", len(unfinished))

    if not unfinished:
        print("[PASS] All shuffled models already complete")
        return

    # Prevent duplicate active job arrays.

    active = subprocess.run(
        [
            "bjobs",
            "-noheader",
            "-o",
            "job_name:100 stat"
        ],
        capture_output=True,
        text=True
    )

    if active.returncode != 0:

        message = (
            active.stdout
            + active.stderr
        ).lower()

        if "no unfinished job" not in message:

            raise RuntimeError(
                "Cannot safely check active LSF jobs:\n"
                + active.stderr
            )

    if "FigS1_perm10" in active.stdout:

        raise RuntimeError(
            "An existing FigS1_perm10 array is active. "
            "Duplicate submission prevented."
        )

    array_indices = ",".join(
        map(str, unfinished)
    )

    if len(unfinished) == 190:
        array_indices = "1-190"

    job_name = (
        f"FigS1_perm10[{array_indices}]"
        f"%{MAX_CONCURRENT_JOBS}"
    )

    cmd = (
        f"cd {shlex.quote(str(ROOT))} && "
        "export OMP_NUM_THREADS=4 && "
        "export MKL_NUM_THREADS=4 && "
        f"{shlex.quote(training_python)} "
        f"-u {shlex.quote(str(SCRIPT))} "
        '--mode worker --job-id "$LSB_JOBINDEX"'
    )

    submission = [
        "bsub",
        "-J", job_name,
        "-q", "normal",
        "-n", "4",
        "-R", "span[hosts=1]",
        "-o", str(LOG_DIR / "%J.%I.out"),
        "-e", str(LOG_DIR / "%J.%I.err"),
        cmd
    ]

    subprocess.run(
        submission,
        check=True
    )

    print("[PASS] LSF submission completed")


# ============================================================
# 5. Import the original CNN training script
# ============================================================

def import_trainer():

    sys.path.insert(
        0,
        str(TRAINER.parent)
    )

    spec = importlib.util.spec_from_file_location(
        "original_binary_cnn_trainer",
        TRAINER
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    check(
        hasattr(module, "load_split"),
        "Original load_split unavailable"
    )

    check(
        hasattr(module, "main"),
        "Original main function unavailable"
    )

    return module


# ============================================================
# 6. Train one matched shuffled-label model
# ============================================================

def worker(job_id):

    manifest = pd.read_csv(
        MANIFEST,
        sep="\t"
    )

    z = manifest[
        manifest["Job_ID"] == job_id
    ]

    check(
        len(z) == 1,
        f"Invalid job ID: {job_id}"
    )

    r = z.iloc[0]

    chrom = str(r["Chromosome"])

    model_seed = int(r["Model_seed"])

    perm_seed = int(r["Permutation_seed"])

    chrom_number = int(
        chrom.replace("chr", "")
    )

    input_dir = TRUE_INPUT / f"fold_{chrom}"

    output_dir = model_path(
        chrom,
        model_seed,
        perm_seed
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if is_complete(output_dir):

        print(
            "[SKIP] Completed:",
            output_dir
        )

        return

    marker = output_dir / "COMPLETE.json"

    if marker.exists():
        marker.unlink()

    print("=" * 70)
    print("SHUFFLED CNN TRAINING")
    print("Chromosome:", chrom)
    print("Model seed:", model_seed)
    print("Permutation seed:", perm_seed)
    print("=" * 70)

    trainer = import_trainer()

    original_load_split = trainer.load_split

    audits = []

    split_regions = {}

    # --------------------------------------------------------
    # Intercept labels AFTER the original CNN loader.
    # DNA sequences, window IDs and model code remain unchanged.
    # --------------------------------------------------------

    def permuted_load_split(*args, **kwargs):

        ids, X, y, info = original_load_split(
            *args, **kwargs
        )

        if len(args) >= 2:

            label_path = Path(args[1])

        else:

            raise RuntimeError(
                "Original load_split signature changed"
            )

        split = label_path.name.replace(
            "_labels.tsv", ""
        )

        check(
            split in ["train", "valid", "test"],
            f"Unexpected split: {split}"
        )

        check(
            info.get("label_source") == "binary_label",
            f"Unexpected original label source: {info}"
        )

        arr = np.asarray(y)

        original_shape = arr.shape

        true_y = arr.reshape(-1).astype(int)

        ids = np.asarray(ids).astype(str)

        check(
            len(ids) == len(true_y),
            "Window-label dimension mismatch"
        )

        check(
            np.isin(true_y, [0, 1]).all(),
            "Non-binary effective labels"
        )

        check(
            len(np.unique(ids)) == len(ids),
            "Duplicate window IDs"
        )

        label_df = pd.read_csv(
            label_path,
            sep="\t",
            dtype=str,
            keep_default_na=False
        )

        id_col = info.get(
            "id_col", "window_id"
        )

        check(
            id_col in label_df.columns,
            "Missing original ID column"
        )

        if "region_id" in label_df.columns:

            check(
                not label_df[id_col].duplicated().any(),
                "Duplicate source IDs"
            )

            region_map = label_df.set_index(
                id_col
            )["region_id"]

            regions = pd.Series(ids).map(
                region_map
            )

            check(
                regions.notna().all()
                and regions.ne("").all(),
                "Missing region identifiers"
            )

        else:

            regions = pd.Series(ids).str.replace(
                r"__w\d+$",
                "",
                regex=True
            )

        dat = pd.DataFrame({
            "Region_ID": regions.to_numpy(),
            "Label": true_y
        })

        # Require identical binary labels within a region.

        consistency = dat.groupby(
            "Region_ID"
        )["Label"].nunique()

        check(
            (consistency == 1).all(),
            f"Inconsistent original region labels: {split}"
        )

        region_y = dat.groupby(
            "Region_ID",
            sort=True
        )["Label"].first()

        split_regions[split] = set(
            region_y.index
        )

        if split == "test":

            new_y = true_y.copy()

            perm_region_y = region_y.copy()

        else:

            split_code = {
                "train": 1,
                "valid": 2
            }[split]

            rng = np.random.default_rng(
                np.random.SeedSequence([
                    perm_seed,
                    chrom_number,
                    split_code
                ])
            )

            perm_region_y = pd.Series(
                rng.permutation(
                    region_y.to_numpy()
                ),
                index=region_y.index
            )

            # Every window from the same genomic region
            # receives the same permuted binary label.

            new_y = dat["Region_ID"].map(
                perm_region_y
            ).to_numpy(dtype=int)

            check(
                int(perm_region_y.sum())
                == int(region_y.sum()),
                "Region-level class counts changed"
            )

            check(
                np.any(new_y != true_y),
                "No labels changed"
            )

        if split == "test":

            check(
                np.array_equal(new_y, true_y),
                "Test labels must remain unchanged"
            )

        # Audit the actual arrays supplied to the CNN.

        if (
            np.std(true_y) > 0
            and np.std(new_y) > 0
        ):

            corr = float(
                np.corrcoef(
                    true_y,
                    new_y
                )[0, 1]
            )

        else:

            corr = np.nan

        audit = {
            "Chromosome": chrom,
            "Model_seed": model_seed,
            "Permutation_seed": perm_seed,
            "Split": split,
            "N_windows": len(true_y),
            "N_regions": len(region_y),
            "Original_positive_windows": int(
                true_y.sum()
            ),
            "Permuted_positive_windows": int(
                new_y.sum()
            ),
            "Original_positive_regions": int(
                region_y.sum()
            ),
            "Permuted_positive_regions": int(
                perm_region_y.sum()
            ),
            "Window_flip_fraction": float(
                np.mean(true_y != new_y)
            ),
            "Region_flip_fraction": float(
                np.mean(
                    region_y.to_numpy()
                    != perm_region_y.to_numpy()
                )
            ),
            "Window_label_correlation": corr
        }

        audits.append(audit)

        print(
            "[LABEL AUDIT]",
            json.dumps(audit)
        )

        # Preserve the data type and shape expected
        # by the original training pipeline.

        new_array = new_y.reshape(
            original_shape
        )

        if isinstance(y, np.ndarray):

            new_labels = new_array.astype(
                y.dtype
            )

        else:

            import torch

            if isinstance(y, torch.Tensor):

                new_labels = torch.as_tensor(
                    new_array,
                    dtype=y.dtype,
                    device=y.device
                )

            else:

                raise TypeError(
                    f"Unsupported label type: {type(y)}"
                )

        new_info = dict(info)

        new_info.update({
            "positive": int(new_y.sum()),
            "negative": int(
                len(new_y) - new_y.sum()
            ),
            "label_permutation": (
                "none"
                if split == "test"
                else "global_region_level"
            ),
            "permutation_seed": perm_seed
        })

        # Verify that no genomic region occurs in
        # more than one split of the same fold.

        for a, b in [
            ("train", "valid"),
            ("train", "test"),
            ("valid", "test")
        ]:

            if a in split_regions and b in split_regions:

                check(
                    not (
                        split_regions[a]
                        & split_regions[b]
                    ),
                    f"Region leakage between {a} and {b}"
                )

        return ids, X, new_labels, new_info

    trainer.load_split = permuted_load_split

    sys.argv = [
        str(TRAINER),
        "--input_dir", str(input_dir),
        "--outdir", str(output_dir),
        "--epochs", "50",
        "--batch_size", "64",
        "--lr", "0.001",
        "--seed", str(model_seed),
        "--patience", "8"
    ]

    trainer.main()

    audit_df = pd.DataFrame(audits)

    check(
        len(audit_df) == 3,
        "Expected train/valid/test audit records"
    )

    check(
        set(audit_df["Split"])
        == {"train", "valid", "test"},
        "Incomplete split audit"
    )

    audit_df.to_csv(
        output_dir / "permutation_audit.tsv",
        sep="\t",
        index=False
    )

    check(
        all(
            (output_dir / f).is_file()
            and (output_dir / f).stat().st_size > 0
            for f in REQUIRED
        ),
        "Incomplete training output"
    )

    marker.write_text(
        json.dumps({
            "Chromosome": chrom,
            "Model_seed": model_seed,
            "Permutation_seed": perm_seed,
            "Status": "complete"
        }, indent=2)
    )

    print("[PASS] Model completed:", output_dir)


# ============================================================
# 7. Test prediction reader
# ============================================================

def read_predictions(path):

    df = pd.read_csv(
        path,
        sep="\t"
    )

    id_col = detect_col(
        df,
        [
            "window_id",
            "seq_id",
            "sequence_id",
            "id",
            "name"
        ]
    )

    label_col = detect_col(
        df,
        [
            "true_label",
            "label",
            "binary_label",
            "y_true",
            "target"
        ]
    )

    score_col = detect_col(
        df,
        [
            "pred_prob_enhancer_like",
            "model_score",
            "pred_score",
            "pred_prob",
            "y_prob",
            "prob",
            "probability",
            "score",
            "predicted_score",
            "prediction"
        ]
    )

    out = pd.DataFrame({
        "Window_ID": df[id_col].astype(str),
        "Label": pd.to_numeric(
            df[label_col]
        ),
        "Score": pd.to_numeric(
            df[score_col]
        )
    })

    check(
        not out["Window_ID"].duplicated().any(),
        f"Duplicate prediction IDs: {path}"
    )

    check(
        out["Label"].isin([0, 1]).all(),
        f"Invalid labels: {path}"
    )

    check(
        np.isfinite(out["Score"]).all(),
        f"Invalid scores: {path}"
    )

    return out


# ============================================================
# 8. Collect all 190 models
# ============================================================

def collect():

    manifest = pd.read_csv(
        MANIFEST,
        sep="\t"
    )

    manifest["Complete"] = [
        is_complete(
            model_path(
                r.Chromosome,
                r.Model_seed,
                r.Permutation_seed
            )
        )
        for r in manifest.itertuples(index=False)
    ]

    manifest.to_csv(
        OUT / "03_completion_status.tsv",
        sep="\t",
        index=False
    )

    print(
        manifest.groupby(
            "Replicate"
        )["Complete"].agg(
            ["sum", "count"]
        ).to_string()
    )

    check(
        manifest["Complete"].all(),
        f"Only {manifest['Complete'].sum()}/190 "
        "shuffled models completed"
    )

    formal = pd.read_csv(
        METRIC_FILE,
        sep="\t"
    )

    formal = formal[
        formal["split"] == "test"
    ]

    rows = []
    audits = []

    for r in manifest.itertuples(index=False):

        chrom = r.Chromosome

        model_seed = int(r.Model_seed)

        perm_seed = int(r.Permutation_seed)

        true_dir = (
            TRUE_RESULT
            / f"fold_{chrom}"
            / f"seed_{model_seed}"
        )

        perm_dir = model_path(
            chrom,
            model_seed,
            perm_seed
        )

        tr = read_predictions(
            true_dir / "test_predictions.tsv"
        )

        pe = read_predictions(
            perm_dir / "test_predictions.tsv"
        )

        check(
            set(tr["Window_ID"])
            == set(pe["Window_ID"]),
            "True/shuffled test window mismatch"
        )

        z = tr.merge(
            pe,
            on="Window_ID",
            suffixes=("_true", "_perm"),
            validate="one_to_one"
        )

        check(
            np.array_equal(
                z["Label_true"],
                z["Label_perm"]
            ),
            "True/shuffled test label mismatch"
        )

        y = z["Label_true"].to_numpy()

        auroc_true = roc_auc_score(
            y,
            z["Score_true"]
        )

        ap_true = average_precision_score(
            y,
            z["Score_true"]
        )

        expected = formal[
            (
                formal["audit_chromosome"]
                == chrom
            )
            & (
                formal["audit_seed"]
                == model_seed
            )
        ]

        check(
            len(expected) == 1,
            "Missing formal true-model metrics"
        )

        expected = expected.iloc[0]

        check(
            abs(
                auroc_true - expected["AUROC"]
            ) < 1e-5,
            "Formal AUROC not reproduced"
        )

        check(
            abs(
                ap_true - expected["AUPRC"]
            ) < 1e-5,
            "Formal AUPRC not reproduced"
        )

        audit = pd.read_csv(
            perm_dir / "permutation_audit.tsv",
            sep="\t"
        )

        test_audit = audit[
            audit["Split"] == "test"
        ]

        check(
            len(test_audit) == 1,
            "Missing test-label audit"
        )

        check(
            test_audit[
                "Window_flip_fraction"
            ].iloc[0] == 0,
            "Test labels changed"
        )

        audits.append(audit)

        for group, score in [
            ("True labels", z["Score_true"]),
            ("Shuffled labels", z["Score_perm"])
        ]:

            rows.append({
                "Replicate": int(r.Replicate),
                "Chromosome": chrom,
                "Model_seed": model_seed,
                "Permutation_seed": (
                    perm_seed
                    if group == "Shuffled labels"
                    else np.nan
                ),
                "Label_type": group,
                "N_test": len(y),
                "N_positive": int(y.sum()),
                "Prevalence": float(y.mean()),
                "AUROC": roc_auc_score(
                    y, score
                ),
                "AUPRC": average_precision_score(
                    y, score
                )
            })

    perf = pd.DataFrame(rows)

    check(
        len(perf) == 380,
        "Expected 380 paired fold-level evaluations"
    )

    counts = perf.groupby(
        ["Replicate", "Label_type"]
    )["Chromosome"].nunique()

    check(
        (counts == 19).all(),
        "Incomplete replicate"
    )

    perf.to_csv(
        OUT / "04_fold_level_performance.tsv",
        sep="\t",
        index=False
    )

    full_audit = pd.concat(
        audits,
        ignore_index=True
    )

    full_audit.to_csv(
        OUT / "05_all_permutation_audit.tsv",
        sep="\t",
        index=False
    )

    # One point represents one complete 19-fold LOCO run.

    replicate = perf.groupby(
        [
            "Replicate",
            "Model_seed",
            "Label_type"
        ],
        sort=False
    ).agg(
        N_chromosomes=(
            "Chromosome", "nunique"
        ),
        AUROC=("AUROC", "mean"),
        AUPRC=("AUPRC", "mean"),
        Prevalence=("Prevalence", "mean")
    ).reset_index()

    check(
        len(replicate) == 20,
        "Expected ten true and ten shuffled points"
    )

    replicate.to_csv(
        OUT / "06_replicate_level_performance.tsv",
        sep="\t",
        index=False
    )

    summary = replicate.groupby(
        "Label_type"
    ).agg(
        N_replicates=("Replicate", "nunique"),
        AUROC_mean=("AUROC", "mean"),
        AUROC_sd=("AUROC", "std"),
        AUROC_min=("AUROC", "min"),
        AUROC_max=("AUROC", "max"),
        AUPRC_mean=("AUPRC", "mean"),
        AUPRC_sd=("AUPRC", "std"),
        Mean_prevalence=("Prevalence", "mean")
    ).reset_index()

    summary.to_csv(
        OUT / "07_final_performance_summary.tsv",
        sep="\t",
        index=False
    )

    print("\n===== REPLICATE-LEVEL PERFORMANCE =====")

    print(
        replicate.round(6).to_string(
            index=False
        )
    )

    print("\n===== FINAL SUMMARY =====")

    print(
        summary.round(6).to_string(
            index=False
        )
    )

    print("\n===== LABEL AUDIT SUMMARY =====")

    print(
        full_audit.groupby("Split")[
            [
                "Window_flip_fraction",
                "Region_flip_fraction",
                "Window_label_correlation"
            ]
        ].mean().to_string()
    )

    print("\n[PASS] All 190 shuffled models verified")
    print("[PASS] All original test labels preserved")
    print("[PASS] Formal AUROC/AUPRC reproduced")
    print("[PASS] Fig. S1C source table completed")

    print("\n[OUTPUT]", OUT)


# ============================================================
# 9. Entry point
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "prepare",
            "submit",
            "worker",
            "collect"
        ],
        required=True
    )

    parser.add_argument(
        "--job-id",
        type=int
    )

    args = parser.parse_args()

    if args.mode == "prepare":
        prepare()

    elif args.mode == "submit":
        submit()

    elif args.mode == "worker":

        if args.job_id is None:

            raise ValueError(
                "--job-id is required"
            )

        worker(args.job_id)

    elif args.mode == "collect":
        collect()
