#!/usr/bin/env python3

from pathlib import Path
from itertools import combinations
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


ROOT = Path(
    "results/dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
)

OUT = Path(
    "results/deep_learning_sequence_grammar/"
    "CNN_10seed_harmonization_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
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


FOLDS = [
    f"fold_chr{i}"
    for i in range(1, 20)
]


TOP_FRAC = 0.10


def percentile_rank(x):

    x = pd.Series(
        np.asarray(
            x,
            dtype=float
        )
    )

    n = len(
        x
    )

    ranks = x.rank(
        method="average",
        ascending=True
    ).to_numpy(
        dtype=float
    )

    return (
        ranks - 0.5
    ) / n


def spearman(
    x,
    y
):

    rx = pd.Series(
        x
    ).rank(
        method="average"
    ).to_numpy(
        dtype=float
    )

    ry = pd.Series(
        y
    ).rank(
        method="average"
    ).to_numpy(
        dtype=float
    )

    if (
        np.std(
            rx
        ) == 0
        or
        np.std(
            ry
        ) == 0
    ):

        return np.nan

    return float(
        np.corrcoef(
            rx,
            ry
        )[0, 1]
    )


def top_ids(
    ids,
    scores,
    fraction=TOP_FRAC
):

    d = pd.DataFrame(
        {
            "seq_id":
                np.asarray(
                    ids,
                    dtype=str
                ),

            "score":
                np.asarray(
                    scores,
                    dtype=float
                )
        }
    )

    k = max(
        1,
        int(
            math.ceil(
                len(
                    d
                )
                *
                fraction
            )
        )
    )

    d = d.sort_values(
        [
            "score",
            "seq_id"
        ],
        ascending=[
            False,
            True
        ],
        kind="mergesort"
    )

    return set(
        d.head(
            k
        )[
            "seq_id"
        ]
    )


def jaccard(
    a,
    b
):

    union = (
        a | b
    )

    if len(
        union
    ) == 0:

        return np.nan

    return float(
        len(
            a & b
        )
        /
        len(
            union
        )
    )


def safe_auroc(
    y,
    score
):

    y = np.asarray(
        y,
        dtype=int
    )

    score = np.asarray(
        score,
        dtype=float
    )

    if len(
        np.unique(
            y
        )
    ) != 2:

        return np.nan

    return float(
        roc_auc_score(
            y,
            score
        )
    )


def safe_auprc(
    y,
    score
):

    y = np.asarray(
        y,
        dtype=int
    )

    score = np.asarray(
        score,
        dtype=float
    )

    if len(
        np.unique(
            y
        )
    ) != 2:

        return np.nan

    return float(
        average_precision_score(
            y,
            score
        )
    )


print(
    "=" * 78
)

print(
    "CNN LOCO 10-SEED HARMONIZATION AUDIT"
)

print(
    "=" * 78
)


fold_tables = {}


# ============================================================
# 1. Read 19 chromosome-held-out test sets
# ============================================================

for fold in FOLDS:

    merged = None

    expected_n = None


    for seed in SEEDS:

        prediction_file = (
            ROOT
            /
            fold
            /
            f"seed_{seed}"
            /
            "test_predictions.tsv"
        )


        if not prediction_file.exists():

            raise FileNotFoundError(
                prediction_file
            )


        d = pd.read_csv(
            prediction_file,
            sep="\t"
        )


        required = {
            "seq_id",
            "true_label",
            "pred_prob_enhancer_like"
        }


        missing = (
            required
            -
            set(
                d.columns
            )
        )


        if missing:

            raise RuntimeError(
                f"{prediction_file}: "
                f"missing columns {sorted(missing)}"
            )


        d = d[
            [
                "seq_id",
                "true_label",
                "pred_prob_enhancer_like"
            ]
        ].copy()


        d[
            "seq_id"
        ] = d[
            "seq_id"
        ].astype(
            str
        )


        d[
            "true_label"
        ] = pd.to_numeric(
            d[
                "true_label"
            ],
            errors="raise"
        ).astype(
            int
        )


        d[
            "pred_prob_enhancer_like"
        ] = pd.to_numeric(
            d[
                "pred_prob_enhancer_like"
            ],
            errors="raise"
        )


        if d[
            "seq_id"
        ].duplicated().any():

            raise RuntimeError(
                f"{prediction_file}: duplicated seq_id"
            )


        if expected_n is None:

            expected_n = len(
                d
            )

        elif len(
            d
        ) != expected_n:

            raise RuntimeError(
                f"{fold}: row count differs across seeds"
            )


        d = d.rename(
            columns={
                "pred_prob_enhancer_like":
                    f"prob_seed_{seed}"
            }
        )


        if merged is None:

            merged = d

        else:

            merged = merged.merge(
                d,
                on=[
                    "seq_id",
                    "true_label"
                ],
                how="inner",
                validate="one_to_one"
            )


    if len(
        merged
    ) != expected_n:

        raise RuntimeError(
            f"{fold}: cross-seed signature mismatch"
        )


    prob_cols = [
        f"prob_seed_{seed}"
        for seed in SEEDS
    ]


    probability_matrix = merged[
        prob_cols
    ].to_numpy(
        dtype=float
    )


    # ========================================================
    # Raw 10-seed ensemble quantities
    # ========================================================

    merged[
        "cnn_ensemble_prob"
    ] = probability_matrix.mean(
        axis=1
    )


    merged[
        "cnn_ensemble_median_prob"
    ] = np.median(
        probability_matrix,
        axis=1
    )


    merged[
        "cnn_seed_sd"
    ] = probability_matrix.std(
        axis=1,
        ddof=0
    )


    merged[
        "cnn_seed_range"
    ] = (
        probability_matrix.max(
            axis=1
        )
        -
        probability_matrix.min(
            axis=1
        )
    )


    # ========================================================
    # Strategy A:
    # average probabilities first -> rank within chromosome
    # ========================================================

    merged[
        "cnn_chr_percentile"
    ] = percentile_rank(
        merged[
            "cnn_ensemble_prob"
        ].to_numpy()
    )


    # ========================================================
    # Strategy B:
    # rank each seed -> average seed percentiles
    # ========================================================

    seed_percentile_cols = []


    for seed in SEEDS:

        percentile_col = (
            f"percentile_seed_{seed}"
        )


        merged[
            percentile_col
        ] = percentile_rank(
            merged[
                f"prob_seed_{seed}"
            ].to_numpy()
        )


        seed_percentile_cols.append(
            percentile_col
        )


    percentile_matrix = merged[
        seed_percentile_cols
    ].to_numpy(
        dtype=float
    )


    merged[
        "cnn_seed_percentile_mean"
    ] = percentile_matrix.mean(
        axis=1
    )


    merged[
        "cnn_seed_percentile_sd"
    ] = percentile_matrix.std(
        axis=1,
        ddof=0
    )


    merged[
        "cnn_seed_percentile_range"
    ] = (
        percentile_matrix.max(
            axis=1
        )
        -
        percentile_matrix.min(
            axis=1
        )
    )


    merged[
        "fold"
    ] = fold


    merged[
        "heldout_chr"
    ] = fold.replace(
        "fold_",
        ""
    )


    fold_tables[
        fold
    ] = merged


    print(
        f"{fold:12s} "
        f"n={len(merged):5d} "
        f"raw_mean="
        f"{merged['cnn_ensemble_prob'].mean():.4f} "
        f"raw_median="
        f"{merged['cnn_ensemble_prob'].median():.4f} "
        f"AUROC="
        f"{safe_auroc(merged['true_label'], merged['cnn_ensemble_prob']):.4f}"
    )


# ============================================================
# 2. Genome-wide held-out master table
# ============================================================

master = pd.concat(
    [
        fold_tables[
            fold
        ]
        for fold in FOLDS
    ],
    ignore_index=True
)


master.to_csv(
    OUT
    /
    "CNN_LOCO_10seed_harmonized_master.tsv",
    sep="\t",
    index=False
)


# ============================================================
# 3. Fold-level harmonization summary
# ============================================================

fold_rows = []

pair_rows = []


for fold in FOLDS:

    d = fold_tables[
        fold
    ]


    top_strategy_A = top_ids(
        d[
            "seq_id"
        ],
        d[
            "cnn_chr_percentile"
        ]
    )


    top_strategy_B = top_ids(
        d[
            "seq_id"
        ],
        d[
            "cnn_seed_percentile_mean"
        ]
    )


    fold_rows.append(
        {
            "fold":
                fold,

            "heldout_chr":
                fold.replace(
                    "fold_",
                    ""
                ),

            "n":
                len(
                    d
                ),

            "positive_prevalence":
                d[
                    "true_label"
                ].mean(),

            "raw_mean":
                d[
                    "cnn_ensemble_prob"
                ].mean(),

            "raw_median":
                d[
                    "cnn_ensemble_prob"
                ].median(),

            "raw_q05":
                d[
                    "cnn_ensemble_prob"
                ].quantile(
                    0.05
                ),

            "raw_q95":
                d[
                    "cnn_ensemble_prob"
                ].quantile(
                    0.95
                ),

            "percentile_mean":
                d[
                    "cnn_chr_percentile"
                ].mean(),

            "percentile_median":
                d[
                    "cnn_chr_percentile"
                ].median(),

            "AUROC_raw":
                safe_auroc(
                    d[
                        "true_label"
                    ],
                    d[
                        "cnn_ensemble_prob"
                    ]
                ),

            "AUPRC_raw":
                safe_auprc(
                    d[
                        "true_label"
                    ],
                    d[
                        "cnn_ensemble_prob"
                    ]
                ),

            "AUROC_percentile":
                safe_auroc(
                    d[
                        "true_label"
                    ],
                    d[
                        "cnn_chr_percentile"
                    ]
                ),

            "AUPRC_percentile":
                safe_auprc(
                    d[
                        "true_label"
                    ],
                    d[
                        "cnn_chr_percentile"
                    ]
                ),

            "Spearman_raw_vs_chr_percentile":
                spearman(
                    d[
                        "cnn_ensemble_prob"
                    ],
                    d[
                        "cnn_chr_percentile"
                    ]
                ),

            "Spearman_chr_percentile_vs_seed_rank_mean":
                spearman(
                    d[
                        "cnn_chr_percentile"
                    ],
                    d[
                        "cnn_seed_percentile_mean"
                    ]
                ),

            "MAE_chr_percentile_vs_seed_rank_mean":
                np.mean(
                    np.abs(
                        d[
                            "cnn_chr_percentile"
                        ]
                        -
                        d[
                            "cnn_seed_percentile_mean"
                        ]
                    )
                ),

            "top10_Jaccard_chr_percentile_vs_seed_rank_mean":
                jaccard(
                    top_strategy_A,
                    top_strategy_B
                ),

            "mean_raw_seed_sd":
                d[
                    "cnn_seed_sd"
                ].mean(),

            "median_raw_seed_sd":
                d[
                    "cnn_seed_sd"
                ].median(),

            "mean_seed_percentile_sd":
                d[
                    "cnn_seed_percentile_sd"
                ].mean(),

            "median_seed_percentile_sd":
                d[
                    "cnn_seed_percentile_sd"
                ].median()
        }
    )


    # ========================================================
    # 45 pairwise seed comparisons per chromosome
    # ========================================================

    for seed_a, seed_b in combinations(
        SEEDS,
        2
    ):

        col_a = (
            f"percentile_seed_{seed_a}"
        )

        col_b = (
            f"percentile_seed_{seed_b}"
        )


        pair_rows.append(
            {
                "fold":
                    fold,

                "heldout_chr":
                    fold.replace(
                        "fold_",
                        ""
                    ),

                "seed_a":
                    seed_a,

                "seed_b":
                    seed_b,

                "Spearman_seed_percentiles":
                    spearman(
                        d[
                            col_a
                        ],
                        d[
                            col_b
                        ]
                    ),

                "top10_Jaccard_seed_percentiles":
                    jaccard(
                        top_ids(
                            d[
                                "seq_id"
                            ],
                            d[
                                col_a
                            ]
                        ),

                        top_ids(
                            d[
                                "seq_id"
                            ],
                            d[
                                col_b
                            ]
                        )
                    )
            }
        )


fold_summary = pd.DataFrame(
    fold_rows
)


pairwise = pd.DataFrame(
    pair_rows
)


fold_summary.to_csv(
    OUT
    /
    "harmonization_fold_summary.tsv",
    sep="\t",
    index=False
)


pairwise.to_csv(
    OUT
    /
    "pairwise_seed_rank_stability.tsv",
    sep="\t",
    index=False
)


# ============================================================
# 4. Seed ranking stability by chromosome
# ============================================================

stability_rows = []


for fold in FOLDS:

    current = pairwise[
        pairwise[
            "fold"
        ] == fold
    ]


    stability_rows.append(
        {
            "fold":
                fold,

            "heldout_chr":
                fold.replace(
                    "fold_",
                    ""
                ),

            "n_seed_pairs":
                len(
                    current
                ),

            "pairwise_Spearman_median":
                current[
                    "Spearman_seed_percentiles"
                ].median(),

            "pairwise_Spearman_q05":
                current[
                    "Spearman_seed_percentiles"
                ].quantile(
                    0.05
                ),

            "pairwise_Spearman_min":
                current[
                    "Spearman_seed_percentiles"
                ].min(),

            "pairwise_top10_Jaccard_median":
                current[
                    "top10_Jaccard_seed_percentiles"
                ].median(),

            "pairwise_top10_Jaccard_q05":
                current[
                    "top10_Jaccard_seed_percentiles"
                ].quantile(
                    0.05
                ),

            "pairwise_top10_Jaccard_min":
                current[
                    "top10_Jaccard_seed_percentiles"
                ].min()
        }
    )


stability = pd.DataFrame(
    stability_rows
)


stability.to_csv(
    OUT
    /
    "seed_rank_stability_by_fold.tsv",
    sep="\t",
    index=False
)


# ============================================================
# 5. Seed uncertainty across CNN-score deciles
# ============================================================

decile_rows = []


for fold in FOLDS:

    d = fold_tables[
        fold
    ].copy()


    decile = np.floor(
        d[
            "cnn_chr_percentile"
        ].to_numpy()
        *
        10
    ).astype(
        int
    )


    d[
        "percentile_decile"
    ] = (
        np.clip(
            decile,
            0,
            9
        )
        +
        1
    )


    for percentile_decile in range(
        1,
        11
    ):

        current = d[
            d[
                "percentile_decile"
            ]
            ==
            percentile_decile
        ]


        if len(
            current
        ) == 0:

            continue


        decile_rows.append(
            {
                "fold":
                    fold,

                "heldout_chr":
                    fold.replace(
                        "fold_",
                        ""
                    ),

                "percentile_decile":
                    percentile_decile,

                "n":
                    len(
                        current
                    ),

                "mean_ensemble_prob":
                    current[
                        "cnn_ensemble_prob"
                    ].mean(),

                "mean_raw_seed_sd":
                    current[
                        "cnn_seed_sd"
                    ].mean(),

                "median_raw_seed_sd":
                    current[
                        "cnn_seed_sd"
                    ].median(),

                "mean_seed_percentile_sd":
                    current[
                        "cnn_seed_percentile_sd"
                    ].mean(),

                "median_seed_percentile_sd":
                    current[
                        "cnn_seed_percentile_sd"
                    ].median()
            }
        )


deciles = pd.DataFrame(
    decile_rows
)


deciles.to_csv(
    OUT
    /
    "uncertainty_by_chr_percentile_decile.tsv",
    sep="\t",
    index=False
)


# ============================================================
# 6. Global diagnostics
# ============================================================

global_diag = pd.DataFrame(
    [
        {
            "score":
                "cnn_ensemble_prob",

            "pooled_AUROC":
                safe_auroc(
                    master[
                        "true_label"
                    ],
                    master[
                        "cnn_ensemble_prob"
                    ]
                ),

            "pooled_AUPRC":
                safe_auprc(
                    master[
                        "true_label"
                    ],
                    master[
                        "cnn_ensemble_prob"
                    ]
                ),

            "interpretation":
                (
                    "Raw held-out ensemble probability; "
                    "use for model-performance diagnostics."
                )
        },

        {
            "score":
                "cnn_chr_percentile",

            "pooled_AUROC":
                safe_auroc(
                    master[
                        "true_label"
                    ],
                    master[
                        "cnn_chr_percentile"
                    ]
                ),

            "pooled_AUPRC":
                safe_auprc(
                    master[
                        "true_label"
                    ],
                    master[
                        "cnn_chr_percentile"
                    ]
                ),

            "interpretation":
                (
                    "Within-chromosome rank score; "
                    "not a probability. "
                    "Pooled metrics are diagnostic only."
                )
        },

        {
            "score":
                "cnn_seed_percentile_mean",

            "pooled_AUROC":
                safe_auroc(
                    master[
                        "true_label"
                    ],
                    master[
                        "cnn_seed_percentile_mean"
                    ]
                ),

            "pooled_AUPRC":
                safe_auprc(
                    master[
                        "true_label"
                    ],
                    master[
                        "cnn_seed_percentile_mean"
                    ]
                ),

            "interpretation":
                (
                    "Mean seed-wise rank score; "
                    "not a probability. "
                    "Diagnostic alternative."
                )
        }
    ]
)


global_diag.to_csv(
    OUT
    /
    "global_harmonization_diagnostics.tsv",
    sep="\t",
    index=False
)


# ============================================================
# 7. Console report
# ============================================================

print()

print(
    "=" * 78
)

print(
    "GLOBAL DIAGNOSTICS"
)

print(
    "=" * 78
)


print(
    global_diag[
        [
            "score",
            "pooled_AUROC",
            "pooled_AUPRC"
        ]
    ].to_string(
        index=False
    )
)


print()

print(
    "=" * 78
)

print(
    "HARMONIZATION BY CHROMOSOME"
)

print(
    "=" * 78
)


print(
    fold_summary[
        [
            "heldout_chr",
            "raw_mean",
            "raw_median",
            "percentile_mean",
            "percentile_median",
            "Spearman_chr_percentile_vs_seed_rank_mean",
            "MAE_chr_percentile_vs_seed_rank_mean",
            "top10_Jaccard_chr_percentile_vs_seed_rank_mean"
        ]
    ].to_string(
        index=False
    )
)


print()

print(
    "=" * 78
)

print(
    "SEED RANKING STABILITY BY CHROMOSOME"
)

print(
    "=" * 78
)


print(
    stability[
        [
            "heldout_chr",
            "pairwise_Spearman_median",
            "pairwise_Spearman_q05",
            "pairwise_Spearman_min",
            "pairwise_top10_Jaccard_median",
            "pairwise_top10_Jaccard_q05",
            "pairwise_top10_Jaccard_min"
        ]
    ].to_string(
        index=False
    )
)


print()

print(
    "=" * 78
)

print(
    "OVERALL SUMMARY"
)

print(
    "=" * 78
)


print(
    f"Raw fold mean probability: "
    f"median={fold_summary['raw_mean'].median():.4f}, "
    f"min={fold_summary['raw_mean'].min():.4f}, "
    f"max={fold_summary['raw_mean'].max():.4f}"
)


print(
    f"Percentile fold mean range: "
    f"{fold_summary['percentile_mean'].min():.4f} "
    f"to "
    f"{fold_summary['percentile_mean'].max():.4f}"
)


print(
    f"Percentile-vs-seed-rank-mean Spearman: "
    f"median="
    f"{fold_summary['Spearman_chr_percentile_vs_seed_rank_mean'].median():.4f}, "
    f"min="
    f"{fold_summary['Spearman_chr_percentile_vs_seed_rank_mean'].min():.4f}"
)


print(
    f"Percentile-vs-seed-rank-mean top10 Jaccard: "
    f"median="
    f"{fold_summary['top10_Jaccard_chr_percentile_vs_seed_rank_mean'].median():.4f}, "
    f"min="
    f"{fold_summary['top10_Jaccard_chr_percentile_vs_seed_rank_mean'].min():.4f}"
)


print(
    f"Pairwise seed Spearman: "
    f"chromosome-median median="
    f"{stability['pairwise_Spearman_median'].median():.4f}, "
    f"min="
    f"{stability['pairwise_Spearman_median'].min():.4f}"
)


print(
    f"Pairwise seed top10 Jaccard: "
    f"chromosome-median median="
    f"{stability['pairwise_top10_Jaccard_median'].median():.4f}, "
    f"min="
    f"{stability['pairwise_top10_Jaccard_median'].min():.4f}"
)


print()

print(
    "Outputs:"
)


for filename in [
    "CNN_LOCO_10seed_harmonized_master.tsv",
    "harmonization_fold_summary.tsv",
    "seed_rank_stability_by_fold.tsv",
    "pairwise_seed_rank_stability.tsv",
    "uncertainty_by_chr_percentile_decile.tsv",
    "global_harmonization_diagnostics.tsv"
]:

    print(
        OUT
        /
        filename
    )


print()

print(
    "PASS: harmonization audit completed."
)
