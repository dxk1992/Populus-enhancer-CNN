#!/usr/bin/env python3

# ============================================================
# CNN_LOCO_10seed_validation_convergence.py
#
# Purpose
# -------
# Determine the empirically sufficient deep-ensemble size M
# using VALIDATION predictions only.
#
# 19 LOCO folds x 10 independent random seeds.
#
# For every non-empty seed subset:
#
#   1. Average prediction probabilities within each fold.
#   2. Compute fold-specific:
#        AUROC
#        AUPRC
#        Brier score
#        NLL / log loss
#        ECE
#
#   3. Compare subset ensemble predictions against the
#      full 10-seed ensemble within the same fold:
#        Spearman correlation
#        Mean absolute prediction difference
#        Top-10% Jaccard
#
#   4. Summarize the 19 LOCO folds.
#
# All 2^10 - 1 = 1023 non-empty subsets are enumerated.
#
# IMPORTANT
# ---------
# TEST predictions are NEVER read by this script.
#
# Calibration is NOT performed here.
#
# The aim is ensemble-size convergence only.
# ============================================================


from pathlib import Path
from itertools import combinations
import math

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# 1. Configuration
# ============================================================

ROOT = Path(
    "results/"
    "dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
)

OUTPUT_DIR = Path(
    "results/"
    "deep_learning_sequence_grammar/"
    "CNN_10seed_validation_convergence"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# Frozen seed manifest
# ------------------------------------------------------------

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
    1193477591,
]


FOLDS = [
    f"fold_chr{i}"
    for i in range(1, 20)
]


N_ECE_BINS = 10

TOP_FRACTION = 0.10

EPS = 1e-7


# ============================================================
# 2. Output files
# ============================================================

PER_FOLD_FILE = (
    OUTPUT_DIR
    / "ensemble_subset_per_fold_metrics.tsv"
)

SUBSET_SUMMARY_FILE = (
    OUTPUT_DIR
    / "ensemble_subset_summary.tsv"
)

BY_M_FILE = (
    OUTPUT_DIR
    / "ensemble_size_summary.tsv"
)

MARGINAL_FILE = (
    OUTPUT_DIR
    / "ensemble_marginal_gain.tsv"
)

MARGINAL_BY_M_FILE = (
    OUTPUT_DIR
    / "ensemble_marginal_gain_summary.tsv"
)


PERFORMANCE_PDF = (
    OUTPUT_DIR
    / "ensemble_size_performance.pdf"
)

PROBABILITY_QUALITY_PDF = (
    OUTPUT_DIR
    / "ensemble_size_probability_quality.pdf"
)

CALIBRATION_PDF = (
    OUTPUT_DIR
    / "ensemble_size_ECE.pdf"
)

STABILITY_SPEARMAN_PDF = (
    OUTPUT_DIR
    / "ensemble_size_stability_spearman.pdf"
)

STABILITY_MAE_PDF = (
    OUTPUT_DIR
    / "ensemble_size_stability_MAE.pdf"
)

STABILITY_JACCARD_PDF = (
    OUTPUT_DIR
    / "ensemble_size_stability_top10_Jaccard.pdf"
)


# ============================================================
# 3. Helper functions
# ============================================================

def expected_calibration_error(
    y,
    p,
    n_bins=10,
):

    y = np.asarray(
        y,
        dtype=float,
    )

    p = np.asarray(
        p,
        dtype=float,
    )

    edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    bin_ids = np.digitize(
        p,
        edges[1:-1],
        right=False,
    )

    n_total = len(y)

    ece = 0.0

    for bin_index in range(n_bins):

        mask = (
            bin_ids == bin_index
        )

        n = int(
            mask.sum()
        )

        if n == 0:
            continue

        mean_predicted = float(
            p[mask].mean()
        )

        observed_fraction = float(
            y[mask].mean()
        )

        ece += (
            n / n_total
        ) * abs(
            mean_predicted
            -
            observed_fraction
        )

    return float(
        ece
    )


def safe_auroc(
    y,
    p,
):

    if len(
        np.unique(
            y
        )
    ) < 2:

        return np.nan

    return float(
        roc_auc_score(
            y,
            p,
        )
    )


def safe_auprc(
    y,
    p,
):

    if len(
        np.unique(
            y
        )
    ) < 2:

        return np.nan

    return float(
        average_precision_score(
            y,
            p,
        )
    )


def rankdata_average(
    x,
):

    return pd.Series(
        x
    ).rank(
        method="average"
    ).to_numpy(
        dtype=float
    )


def spearman_correlation(
    x,
    y,
):

    x_rank = rankdata_average(
        x
    )

    y_rank = rankdata_average(
        y
    )

    if (
        np.std(
            x_rank
        ) == 0
        or
        np.std(
            y_rank
        ) == 0
    ):

        return np.nan

    return float(
        np.corrcoef(
            x_rank,
            y_rank,
        )[0, 1]
    )


def top_fraction_set(
    ids,
    scores,
    fraction=0.10,
):

    ids = np.asarray(
        ids,
        dtype=str,
    )

    scores = np.asarray(
        scores,
        dtype=float,
    )

    n = len(
        scores
    )

    k = max(
        1,
        int(
            math.ceil(
                n * fraction
            )
        )
    )

    order = np.argsort(
        -scores,
        kind="mergesort",
    )

    selected = ids[
        order[:k]
    ]

    return set(
        selected.tolist()
    )


def jaccard(
    a,
    b,
):

    union = (
        a
        |
        b
    )

    if len(
        union
    ) == 0:

        return np.nan

    intersection = (
        a
        &
        b
    )

    return float(
        len(
            intersection
        )
        /
        len(
            union
        )
    )


def quantile_or_nan(
    values,
    q,
):

    values = pd.Series(
        values,
        dtype=float,
    ).dropna()

    if len(
        values
    ) == 0:

        return np.nan

    return float(
        values.quantile(
            q
        )
    )


# ============================================================
# 4. Load validation predictions
# ============================================================

print()

print(
    "=" * 82
)

print(
    "CNN LOCO 10-SEED VALIDATION CONVERGENCE"
)

print(
    "=" * 82
)

print(
    "Reading validation predictions..."
)


fold_data = {}


for fold in FOLDS:

    merged = None

    expected_n = None

    for seed in SEEDS:

        prediction_file = (
            ROOT
            / fold
            / f"seed_{seed}"
            / "valid_predictions.tsv"
        )

        if not prediction_file.exists():

            raise RuntimeError(
                "Missing validation prediction file:\n"
                f"{prediction_file}"
            )


        current = pd.read_csv(
            prediction_file,
            sep="\t",
        )


        required_columns = {
            "seq_id",
            "true_label",
            "pred_prob_enhancer_like",
        }


        missing_columns = (
            required_columns
            -
            set(
                current.columns
            )
        )


        if missing_columns:

            raise RuntimeError(
                f"{prediction_file}\n"
                "Missing columns: "
                +
                ", ".join(
                    sorted(
                        missing_columns
                    )
                )
            )


        current = current[
            [
                "seq_id",
                "true_label",
                "pred_prob_enhancer_like",
            ]
        ].copy()


        current[
            "seq_id"
        ] = current[
            "seq_id"
        ].astype(
            str
        )


        current[
            "true_label"
        ] = pd.to_numeric(
            current[
                "true_label"
            ],
            errors="raise",
        ).astype(
            int
        )


        current[
            "pred_prob_enhancer_like"
        ] = pd.to_numeric(
            current[
                "pred_prob_enhancer_like"
            ],
            errors="raise",
        )


        if current[
            "seq_id"
        ].duplicated().any():

            raise RuntimeError(
                "Duplicated seq_id in:\n"
                f"{prediction_file}"
            )


        if expected_n is None:

            expected_n = len(
                current
            )


        elif len(
            current
        ) != expected_n:

            raise RuntimeError(
                f"{fold}: validation row count "
                "differs across seeds."
            )


        current = current.rename(
            columns={
                "pred_prob_enhancer_like":
                    f"prob_seed_{seed}"
            }
        )


        if merged is None:

            merged = current


        else:

            merged = merged.merge(
                current,
                on=[
                    "seq_id",
                    "true_label",
                ],
                how="inner",
                validate="one_to_one",
            )


    if len(
        merged
    ) != expected_n:

        raise RuntimeError(
            f"{fold}: cross-seed validation "
            "signature mismatch."
        )


    seed_columns = [
        f"prob_seed_{seed}"
        for seed in SEEDS
    ]


    probability_matrix = merged[
        seed_columns
    ].to_numpy(
        dtype=float
    )


    full10_probability = np.mean(
        probability_matrix,
        axis=1,
    )


    fold_data[
        fold
    ] = {
        "seq_id":
            merged[
                "seq_id"
            ].to_numpy(
                dtype=str
            ),

        "y":
            merged[
                "true_label"
            ].to_numpy(
                dtype=int
            ),

        "prob_matrix":
            probability_matrix,

        "full10_probability":
            full10_probability,
    }


    print(
        f"{fold:12s} "
        f"n={len(merged):6d} "
        f"positive={int(merged['true_label'].sum()):6d}"
    )


# ============================================================
# 5. Enumerate every non-empty seed subset
# ============================================================

seed_to_index = {
    seed: index
    for index, seed
    in enumerate(
        SEEDS
    )
}


all_subsets = []


for M in range(
    1,
    len(
        SEEDS
    ) + 1,
):

    for subset in combinations(
        SEEDS,
        M,
    ):

        all_subsets.append(
            subset
        )


expected_subset_count = (
    2 ** len(
        SEEDS
    )
    -
    1
)


if len(
    all_subsets
) != expected_subset_count:

    raise RuntimeError(
        "Subset enumeration failed."
    )


print()

print(
    f"Total non-empty seed subsets: "
    f"{len(all_subsets)}"
)


# ============================================================
# 6. Evaluate every subset in every fold
# ============================================================

per_fold_rows = []

subset_summary_rows = []


for subset_number, subset in enumerate(
    all_subsets,
    start=1,
):

    M = len(
        subset
    )


    column_indices = [
        seed_to_index[
            seed
        ]
        for seed in subset
    ]


    subset_id = ",".join(
        str(
            seed
        )
        for seed in subset
    )


    fold_rows_current_subset = []


    for fold in FOLDS:

        current = fold_data[
            fold
        ]


        ids = current[
            "seq_id"
        ]


        y = current[
            "y"
        ]


        probability_matrix = current[
            "prob_matrix"
        ]


        p = np.mean(
            probability_matrix[
                :,
                column_indices
            ],
            axis=1,
        )


        p = np.clip(
            p,
            EPS,
            1.0 - EPS,
        )


        full10_p = np.clip(
            current[
                "full10_probability"
            ],
            EPS,
            1.0 - EPS,
        )


        auroc = safe_auroc(
            y,
            p,
        )


        auprc = safe_auprc(
            y,
            p,
        )


        brier = float(
            brier_score_loss(
                y,
                p,
            )
        )


        nll = float(
            log_loss(
                y,
                p,
                labels=[
                    0,
                    1,
                ],
            )
        )


        ece = (
            expected_calibration_error(
                y,
                p,
                n_bins=N_ECE_BINS,
            )
        )


        spearman_to_full10 = (
            spearman_correlation(
                p,
                full10_p,
            )
        )


        mae_to_full10 = float(
            np.mean(
                np.abs(
                    p
                    -
                    full10_p
                )
            )
        )


        subset_top = (
            top_fraction_set(
                ids,
                p,
                fraction=TOP_FRACTION,
            )
        )


        full10_top = (
            top_fraction_set(
                ids,
                full10_p,
                fraction=TOP_FRACTION,
            )
        )


        top10_jaccard = (
            jaccard(
                subset_top,
                full10_top,
            )
        )


        row = {
            "subset_id":
                subset_id,

            "M":
                M,

            "fold":
                fold,

            "heldout_chr":
                fold.replace(
                    "fold_",
                    ""
                ),

            "n":
                len(
                    y
                ),

            "positive_prevalence":
                float(
                    y.mean()
                ),

            "AUROC":
                auroc,

            "AUPRC":
                auprc,

            "Brier_score":
                brier,

            "NLL":
                nll,

            "ECE_10bin":
                ece,

            "Spearman_to_full10":
                spearman_to_full10,

            "MAE_to_full10":
                mae_to_full10,

            "top10_Jaccard_to_full10":
                top10_jaccard,
        }


        per_fold_rows.append(
            row
        )


        fold_rows_current_subset.append(
            row
        )


    fold_df = pd.DataFrame(
        fold_rows_current_subset
    )


    summary_row = {
        "subset_id":
            subset_id,

        "M":
            M,

        "n_folds":
            len(
                fold_df
            ),
    }


    metrics_to_summarize = [
        "AUROC",
        "AUPRC",
        "Brier_score",
        "NLL",
        "ECE_10bin",
        "Spearman_to_full10",
        "MAE_to_full10",
        "top10_Jaccard_to_full10",
    ]


    for metric in metrics_to_summarize:

        values = fold_df[
            metric
        ].dropna()


        summary_row[
            f"median_{metric}"
        ] = float(
            values.median()
        )


        summary_row[
            f"mean_{metric}"
        ] = float(
            values.mean()
        )


    subset_summary_rows.append(
        summary_row
    )


    if (
        subset_number % 100
        == 0
        or
        subset_number
        == len(
            all_subsets
        )
    ):

        print(
            f"Processed "
            f"{subset_number}/"
            f"{len(all_subsets)} subsets"
        )


# ============================================================
# 7. Save detailed tables
# ============================================================

per_fold_df = pd.DataFrame(
    per_fold_rows
)


subset_summary_df = pd.DataFrame(
    subset_summary_rows
)


per_fold_df.to_csv(
    PER_FOLD_FILE,
    sep="\t",
    index=False,
)


subset_summary_df.to_csv(
    SUBSET_SUMMARY_FILE,
    sep="\t",
    index=False,
)


# ============================================================
# 8. Summarize across all seed subsets for each M
# ============================================================

by_M_rows = []


summary_metrics = [
    "median_AUROC",
    "median_AUPRC",
    "median_Brier_score",
    "median_NLL",
    "median_ECE_10bin",
    "median_Spearman_to_full10",
    "median_MAE_to_full10",
    "median_top10_Jaccard_to_full10",
]


for M in range(
    1,
    len(
        SEEDS
    ) + 1,
):

    current = subset_summary_df[
        subset_summary_df[
            "M"
        ] == M
    ]


    row = {
        "M":
            M,

        "n_seed_subsets":
            len(
                current
            ),
    }


    for metric in summary_metrics:

        values = current[
            metric
        ]


        row[
            f"{metric}_median"
        ] = quantile_or_nan(
            values,
            0.50,
        )


        row[
            f"{metric}_q05"
        ] = quantile_or_nan(
            values,
            0.05,
        )


        row[
            f"{metric}_q25"
        ] = quantile_or_nan(
            values,
            0.25,
        )


        row[
            f"{metric}_q75"
        ] = quantile_or_nan(
            values,
            0.75,
        )


        row[
            f"{metric}_q95"
        ] = quantile_or_nan(
            values,
            0.95,
        )


    by_M_rows.append(
        row
    )


by_M_df = pd.DataFrame(
    by_M_rows
)


by_M_df.to_csv(
    BY_M_FILE,
    sep="\t",
    index=False,
)


# ============================================================
# 9. Nested marginal gains M -> M+1
#
# For every subset S, add each seed not already present.
# Compare the aggregated 19-fold summary metrics.
# ============================================================

summary_lookup = {}


for _, row in subset_summary_df.iterrows():

    subset_tuple = tuple(
        int(
            x
        )
        for x in str(
            row[
                "subset_id"
            ]
        ).split(
            ","
        )
    )


    summary_lookup[
        frozenset(
            subset_tuple
        )
    ] = row


marginal_rows = []


for subset_key, row_before in summary_lookup.items():

    M = len(
        subset_key
    )


    if M >= len(
        SEEDS
    ):

        continue


    remaining = [
        seed
        for seed in SEEDS
        if seed not in subset_key
    ]


    for added_seed in remaining:

        expanded_key = frozenset(
            set(
                subset_key
            )
            |
            {
                added_seed
            }
        )


        row_after = summary_lookup[
            expanded_key
        ]


        marginal_rows.append(
            {
                "M_before":
                    M,

                "M_after":
                    M + 1,

                "subset_before":
                    ",".join(
                        str(
                            seed
                        )
                        for seed
                        in sorted(
                            subset_key
                        )
                    ),

                "added_seed":
                    added_seed,

                "delta_AUROC":
                    (
                        row_after[
                            "median_AUROC"
                        ]
                        -
                        row_before[
                            "median_AUROC"
                        ]
                    ),

                "delta_AUPRC":
                    (
                        row_after[
                            "median_AUPRC"
                        ]
                        -
                        row_before[
                            "median_AUPRC"
                        ]
                    ),

                "delta_Brier":
                    (
                        row_after[
                            "median_Brier_score"
                        ]
                        -
                        row_before[
                            "median_Brier_score"
                        ]
                    ),

                "delta_NLL":
                    (
                        row_after[
                            "median_NLL"
                        ]
                        -
                        row_before[
                            "median_NLL"
                        ]
                    ),

                "delta_ECE":
                    (
                        row_after[
                            "median_ECE_10bin"
                        ]
                        -
                        row_before[
                            "median_ECE_10bin"
                        ]
                    ),

                "delta_Spearman_to_full10":
                    (
                        row_after[
                            "median_Spearman_to_full10"
                        ]
                        -
                        row_before[
                            "median_Spearman_to_full10"
                        ]
                    ),

                "delta_MAE_to_full10":
                    (
                        row_after[
                            "median_MAE_to_full10"
                        ]
                        -
                        row_before[
                            "median_MAE_to_full10"
                        ]
                    ),

                "delta_top10_Jaccard_to_full10":
                    (
                        row_after[
                            "median_top10_Jaccard_to_full10"
                        ]
                        -
                        row_before[
                            "median_top10_Jaccard_to_full10"
                        ]
                    ),
            }
        )


marginal_df = pd.DataFrame(
    marginal_rows
)


marginal_df.to_csv(
    MARGINAL_FILE,
    sep="\t",
    index=False,
)


marginal_by_M_rows = []


for M in range(
    1,
    len(
        SEEDS
    ),
):

    current = marginal_df[
        marginal_df[
            "M_before"
        ] == M
    ]


    row = {
        "M_before":
            M,

        "M_after":
            M + 1,

        "n_transitions":
            len(
                current
            ),
    }


    marginal_metrics = [
        "delta_AUROC",
        "delta_AUPRC",
        "delta_Brier",
        "delta_NLL",
        "delta_ECE",
        "delta_Spearman_to_full10",
        "delta_MAE_to_full10",
        "delta_top10_Jaccard_to_full10",
    ]


    for metric in marginal_metrics:

        values = current[
            metric
        ]


        row[
            f"{metric}_median"
        ] = quantile_or_nan(
            values,
            0.50,
        )


        row[
            f"{metric}_q05"
        ] = quantile_or_nan(
            values,
            0.05,
        )


        row[
            f"{metric}_q95"
        ] = quantile_or_nan(
            values,
            0.95,
        )


    marginal_by_M_rows.append(
        row
    )


marginal_by_M_df = pd.DataFrame(
    marginal_by_M_rows
)


marginal_by_M_df.to_csv(
    MARGINAL_BY_M_FILE,
    sep="\t",
    index=False,
)


# ============================================================
# 10. Plot helpers
# ============================================================

def plot_metric(
    df,
    metric_prefix,
    ylabel,
    title,
    outfile,
):

    x = df[
        "M"
    ].to_numpy(
        dtype=float
    )


    median = df[
        f"{metric_prefix}_median"
    ].to_numpy(
        dtype=float
    )


    q05 = df[
        f"{metric_prefix}_q05"
    ].to_numpy(
        dtype=float
    )


    q95 = df[
        f"{metric_prefix}_q95"
    ].to_numpy(
        dtype=float
    )


    fig, ax = plt.subplots(
        figsize=(
            6.0,
            4.5,
        )
    )


    ax.fill_between(
        x,
        q05,
        q95,
        alpha=0.2,
    )


    ax.plot(
        x,
        median,
        marker="o",
        linewidth=1.5,
    )


    ax.set_xticks(
        range(
            1,
            11
        )
    )


    ax.set_xlabel(
        "Ensemble size (M)"
    )


    ax.set_ylabel(
        ylabel
    )


    ax.set_title(
        title
    )


    fig.tight_layout()


    fig.savefig(
        outfile
    )


    plt.close(
        fig
    )


# ============================================================
# 11. Performance plots
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        6.2,
        4.6,
    )
)


x = by_M_df[
    "M"
].to_numpy(
    dtype=float
)


for metric_name, label in [
    (
        "median_AUROC",
        "AUROC",
    ),
    (
        "median_AUPRC",
        "AUPRC",
    ),
]:

    median = by_M_df[
        f"{metric_name}_median"
    ].to_numpy(
        dtype=float
    )


    q05 = by_M_df[
        f"{metric_name}_q05"
    ].to_numpy(
        dtype=float
    )


    q95 = by_M_df[
        f"{metric_name}_q95"
    ].to_numpy(
        dtype=float
    )


    ax.fill_between(
        x,
        q05,
        q95,
        alpha=0.15,
    )


    ax.plot(
        x,
        median,
        marker="o",
        linewidth=1.5,
        label=label,
    )


ax.set_xticks(
    range(
        1,
        11
    )
)


ax.set_xlabel(
    "Ensemble size (M)"
)


ax.set_ylabel(
    "Fold-median performance"
)


ax.set_title(
    "Validation discrimination versus ensemble size"
)


ax.legend(
    frameon=False
)


fig.tight_layout()


fig.savefig(
    PERFORMANCE_PDF
)


plt.close(
    fig
)


# ============================================================
# 12. Probability quality
# ============================================================

fig, ax = plt.subplots(
    figsize=(
        6.2,
        4.6,
    )
)


for metric_name, label in [
    (
        "median_Brier_score",
        "Brier",
    ),
    (
        "median_NLL",
        "NLL",
    ),
]:

    median = by_M_df[
        f"{metric_name}_median"
    ].to_numpy(
        dtype=float
    )


    q05 = by_M_df[
        f"{metric_name}_q05"
    ].to_numpy(
        dtype=float
    )


    q95 = by_M_df[
        f"{metric_name}_q95"
    ].to_numpy(
        dtype=float
    )


    ax.fill_between(
        x,
        q05,
        q95,
        alpha=0.15,
    )


    ax.plot(
        x,
        median,
        marker="o",
        linewidth=1.5,
        label=label,
    )


ax.set_xticks(
    range(
        1,
        11
    )
)


ax.set_xlabel(
    "Ensemble size (M)"
)


ax.set_ylabel(
    "Fold-median score"
)


ax.set_title(
    "Validation probability quality"
)


ax.legend(
    frameon=False
)


fig.tight_layout()


fig.savefig(
    PROBABILITY_QUALITY_PDF
)


plt.close(
    fig
)


# ============================================================
# 13. ECE
# ============================================================

plot_metric(
    by_M_df,
    "median_ECE_10bin",
    "Fold-median ECE",
    "Validation calibration versus ensemble size",
    CALIBRATION_PDF,
)


# ============================================================
# 14. Stability
# ============================================================

plot_metric(
    by_M_df,
    "median_Spearman_to_full10",
    "Spearman correlation to M=10",
    "Prediction-ranking convergence",
    STABILITY_SPEARMAN_PDF,
)


plot_metric(
    by_M_df,
    "median_MAE_to_full10",
    "Mean absolute difference to M=10",
    "Prediction-value convergence",
    STABILITY_MAE_PDF,
)


plot_metric(
    by_M_df,
    "median_top10_Jaccard_to_full10",
    "Top-10% Jaccard to M=10",
    "High-score-set convergence",
    STABILITY_JACCARD_PDF,
)


# ============================================================
# 15. Console summary
# ============================================================

print()

print(
    "=" * 82
)

print(
    "ENSEMBLE SIZE SUMMARY"
)

print(
    "=" * 82
)


display_columns = [
    "M",
    "n_seed_subsets",
    "median_AUROC_median",
    "median_AUPRC_median",
    "median_Brier_score_median",
    "median_NLL_median",
    "median_ECE_10bin_median",
    "median_Spearman_to_full10_median",
    "median_MAE_to_full10_median",
    "median_top10_Jaccard_to_full10_median",
]


print(
    by_M_df[
        display_columns
    ].to_string(
        index=False
    )
)


print()

print(
    "=" * 82
)

print(
    "MARGINAL GAIN SUMMARY"
)

print(
    "=" * 82
)


marginal_display_columns = [
    "M_before",
    "M_after",
    "n_transitions",
    "delta_AUROC_median",
    "delta_AUPRC_median",
    "delta_Brier_median",
    "delta_NLL_median",
    "delta_ECE_median",
    "delta_Spearman_to_full10_median",
    "delta_MAE_to_full10_median",
    "delta_top10_Jaccard_to_full10_median",
]


print(
    marginal_by_M_df[
        marginal_display_columns
    ].to_string(
        index=False
    )
)


print()

print(
    "=" * 82
)

print(
    "CNN LOCO VALIDATION CONVERGENCE COMPLETED"
)

print(
    "=" * 82
)


print(
    "\nPer-fold subset metrics:\n"
    f"{PER_FOLD_FILE}"
)


print(
    "\nSubset summaries:\n"
    f"{SUBSET_SUMMARY_FILE}"
)


print(
    "\nEnsemble-size summary:\n"
    f"{BY_M_FILE}"
)


print(
    "\nMarginal gains:\n"
    f"{MARGINAL_FILE}"
)


print(
    "\nMarginal-gain summary:\n"
    f"{MARGINAL_BY_M_FILE}"
)


print(
    "\nPerformance plot:\n"
    f"{PERFORMANCE_PDF}"
)


print(
    "\nProbability-quality plot:\n"
    f"{PROBABILITY_QUALITY_PDF}"
)


print(
    "\nECE plot:\n"
    f"{CALIBRATION_PDF}"
)


print(
    "\nStability Spearman plot:\n"
    f"{STABILITY_SPEARMAN_PDF}"
)


print(
    "\nStability MAE plot:\n"
    f"{STABILITY_MAE_PDF}"
)


print(
    "\nStability Jaccard plot:\n"
    f"{STABILITY_JACCARD_PDF}"
)
