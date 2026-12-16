#!/usr/bin/env python3

from pathlib import Path
import math

import numpy as np
import pandas as pd


INPUT_FILE = Path(
    "results/deep_learning_sequence_grammar/"
    "CNN_10seed_harmonization_audit/"
    "CNN_LOCO_10seed_harmonized_master.tsv"
)

OUTDIR = Path(
    "results/deep_learning_sequence_grammar/"
    "CNN_10seed_final_consensus_score"
)

OUTDIR.mkdir(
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


TOP_FRACTION = 0.10


def percentile_rank(values):

    s = pd.Series(
        np.asarray(
            values,
            dtype=float
        )
    )

    n = len(
        s
    )

    ranks = s.rank(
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
    fraction=TOP_FRACTION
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


print(
    "=" * 80
)

print(
    "CNN LOCO 10-SEED FINAL CONSENSUS-RANK AUDIT"
)

print(
    "=" * 80
)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        INPUT_FILE
    )


df = pd.read_csv(
    INPUT_FILE,
    sep="\t"
)


required_columns = {
    "seq_id",
    "true_label",
    "fold",
    "heldout_chr",
    "cnn_ensemble_prob",
    "cnn_seed_sd",
    "cnn_seed_range",
    "cnn_chr_percentile",
    "cnn_seed_percentile_mean",
    "cnn_seed_percentile_sd",
    "cnn_seed_percentile_range"
}


for seed in SEEDS:

    required_columns.add(
        f"percentile_seed_{seed}"
    )


missing = (
    required_columns
    -
    set(
        df.columns
    )
)


if missing:

    raise RuntimeError(
        "Missing required columns:\n"
        +
        "\n".join(
            sorted(
                missing
            )
        )
    )


if df[
    "seq_id"
].duplicated().any():

    duplicated = df.loc[
        df[
            "seq_id"
        ].duplicated(),
        "seq_id"
    ].head(
        10
    ).tolist()


    raise RuntimeError(
        "Duplicated seq_id across genome-wide held-out table. "
        "Examples: "
        +
        ", ".join(
            duplicated
        )
    )


# ============================================================
# Final 10-seed consensus score
#
# seed-specific chromosome percentile
# -> average 10 seed percentiles
# -> chromosome percentile of consensus
# ============================================================

df[
    "cnn_consensus_rank_mean"
] = df[
    "cnn_seed_percentile_mean"
].astype(
    float
)


df[
    "cnn_consensus_percentile"
] = np.nan


for heldout_chr, index in df.groupby(
    "heldout_chr",
    sort=False
).groups.items():

    idx = list(
        index
    )


    df.loc[
        idx,
        "cnn_consensus_percentile"
    ] = percentile_rank(
        df.loc[
            idx,
            "cnn_consensus_rank_mean"
        ].to_numpy(
            dtype=float
        )
    )


# ============================================================
# Leave-one-seed-out:
#
# remove one of the 10 seeds
# -> build 9-seed consensus rank
# -> compare with full 10-seed consensus
# ============================================================

loo_rows = []


for heldout_chr, current in df.groupby(
    "heldout_chr",
    sort=False
):

    current = current.copy()


    ids = current[
        "seq_id"
    ].to_numpy(
        dtype=str
    )


    full_score = current[
        "cnn_consensus_percentile"
    ].to_numpy(
        dtype=float
    )


    full_top = top_ids(
        ids,
        full_score,
        fraction=TOP_FRACTION
    )


    for omitted_seed in SEEDS:

        kept_columns = [
            f"percentile_seed_{seed}"
            for seed in SEEDS
            if seed != omitted_seed
        ]


        loo_rank_mean = current[
            kept_columns
        ].mean(
            axis=1
        ).to_numpy(
            dtype=float
        )


        loo_percentile = percentile_rank(
            loo_rank_mean
        )


        loo_top = top_ids(
            ids,
            loo_percentile,
            fraction=TOP_FRACTION
        )


        loo_rows.append(
            {
                "heldout_chr":
                    heldout_chr,

                "omitted_seed":
                    omitted_seed,

                "n":
                    len(
                        current
                    ),

                "Spearman_full10_vs_LOO9":
                    spearman(
                        full_score,
                        loo_percentile
                    ),

                "MAE_full10_vs_LOO9":
                    float(
                        np.mean(
                            np.abs(
                                full_score
                                -
                                loo_percentile
                            )
                        )
                    ),

                "top10_Jaccard_full10_vs_LOO9":
                    jaccard(
                        full_top,
                        loo_top
                    )
            }
        )


loo_df = pd.DataFrame(
    loo_rows
)


# ============================================================
# Chromosome-level summary
# ============================================================

summary_rows = []


for heldout_chr, current in loo_df.groupby(
    "heldout_chr",
    sort=False
):

    summary_rows.append(
        {
            "heldout_chr":
                heldout_chr,

            "n_omitted_seed_tests":
                len(
                    current
                ),

            "Spearman_median":
                current[
                    "Spearman_full10_vs_LOO9"
                ].median(),

            "Spearman_min":
                current[
                    "Spearman_full10_vs_LOO9"
                ].min(),

            "MAE_median":
                current[
                    "MAE_full10_vs_LOO9"
                ].median(),

            "MAE_max":
                current[
                    "MAE_full10_vs_LOO9"
                ].max(),

            "top10_Jaccard_median":
                current[
                    "top10_Jaccard_full10_vs_LOO9"
                ].median(),

            "top10_Jaccard_min":
                current[
                    "top10_Jaccard_full10_vs_LOO9"
                ].min()
        }
    )


summary_df = pd.DataFrame(
    summary_rows
)


# ============================================================
# Final compact window-level master
# ============================================================

final_columns = [
    "seq_id",
    "true_label",
    "fold",
    "heldout_chr",
    "cnn_ensemble_prob",
    "cnn_seed_sd",
    "cnn_seed_range",
    "cnn_chr_percentile",
    "cnn_seed_percentile_mean",
    "cnn_consensus_rank_mean",
    "cnn_consensus_percentile",
    "cnn_seed_percentile_sd",
    "cnn_seed_percentile_range"
]


final_df = df[
    final_columns
].copy()


final_file = (
    OUTDIR
    /
    "CNN_LOCO_10seed_final_window_scores.tsv"
)


loo_file = (
    OUTDIR
    /
    "LOO9_consensus_stability.tsv"
)


summary_file = (
    OUTDIR
    /
    "LOO9_consensus_stability_by_chr.tsv"
)


final_df.to_csv(
    final_file,
    sep="\t",
    index=False
)


loo_df.to_csv(
    loo_file,
    sep="\t",
    index=False
)


summary_df.to_csv(
    summary_file,
    sep="\t",
    index=False
)


# ============================================================
# Console report
# ============================================================

print()

print(
    "=" * 80
)

print(
    "LEAVE-ONE-SEED-OUT CONSENSUS STABILITY BY CHROMOSOME"
)

print(
    "=" * 80
)


print(
    summary_df[
        [
            "heldout_chr",
            "Spearman_median",
            "Spearman_min",
            "MAE_median",
            "MAE_max",
            "top10_Jaccard_median",
            "top10_Jaccard_min"
        ]
    ].to_string(
        index=False
    )
)


print()

print(
    "=" * 80
)

print(
    "OVERALL"
)

print(
    "=" * 80
)


print(
    "Spearman: "
    f"chromosome-median median="
    f"{summary_df['Spearman_median'].median():.4f}, "
    f"worst chromosome min="
    f"{summary_df['Spearman_min'].min():.4f}"
)


print(
    "MAE: "
    f"chromosome-median median="
    f"{summary_df['MAE_median'].median():.4f}, "
    f"worst chromosome max="
    f"{summary_df['MAE_max'].max():.4f}"
)


print(
    "Top10 Jaccard: "
    f"chromosome-median median="
    f"{summary_df['top10_Jaccard_median'].median():.4f}, "
    f"worst chromosome min="
    f"{summary_df['top10_Jaccard_min'].min():.4f}"
)


print()

print(
    "Final window scores:"
)

print(
    final_file
)


print()

print(
    "LOO9 detailed audit:"
)

print(
    loo_file
)


print()

print(
    "LOO9 chromosome summary:"
)

print(
    summary_file
)


print()

print(
    "PASS: final consensus-rank audit completed."
)
