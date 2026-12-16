#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os
import re
import math
import argparse

import numpy as np
import pandas as pd


# ============================================================
# Formal 10 CNN seeds
# ============================================================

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


# ============================================================
# Helper functions
# ============================================================

def parse_window_number(seq_id):

    m = re.search(
        r"__w([0-9]+)$",
        str(seq_id),
    )

    if m is None:

        raise ValueError(
            f"Cannot parse window number from: {seq_id}"
        )

    return int(
        m.group(1)
    )


def interval_overlap_bp(
    chr1,
    start1,
    end1,
    chr2,
    start2,
    end2,
):

    if str(chr1) != str(chr2):

        return 0

    return max(
        0,
        min(
            int(end1),
            int(end2),
        )
        -
        max(
            int(start1),
            int(start2),
        ),
    )


def interval_overlap_fraction_min(
    chr1,
    start1,
    end1,
    chr2,
    start2,
    end2,
):

    overlap = interval_overlap_bp(
        chr1,
        start1,
        end1,
        chr2,
        start2,
        end2,
    )

    len1 = int(end1) - int(start1)
    len2 = int(end2) - int(start2)

    denom = min(
        len1,
        len2,
    )

    if denom <= 0:

        return np.nan

    return float(
        overlap
        /
        denom
    )


def interval_jaccard(
    chr1,
    start1,
    end1,
    chr2,
    start2,
    end2,
):

    if str(chr1) != str(chr2):

        return 0.0

    overlap = interval_overlap_bp(
        chr1,
        start1,
        end1,
        chr2,
        start2,
        end2,
    )

    union = (
        max(
            int(end1),
            int(end2),
        )
        -
        min(
            int(start1),
            int(start2),
        )
    )

    if union <= 0:

        return np.nan

    return float(
        overlap
        /
        union
    )


def center_position(
    start,
    end,
):

    return (
        float(start)
        +
        float(end)
    ) / 2.0


def normalized_entropy(
    values,
):

    """
    Normalized Shannon entropy of seed-specific top1 window choices.

    0:
        all 10 seeds choose the same window

    1:
        seed choices are maximally dispersed across the
        observed distinct windows

    This is descriptive only and is NOT used to impose
    any arbitrary stability threshold.
    """

    values = list(
        values
    )

    if len(
        values
    ) == 0:

        return np.nan

    counts = pd.Series(
        values
    ).value_counts()

    k = len(
        counts
    )

    if k <= 1:

        return 0.0

    p = (
        counts.to_numpy(
            dtype=float
        )
        /
        counts.sum()
    )

    entropy = -np.sum(
        p
        *
        np.log(
            p
        )
    )

    max_entropy = math.log(
        k
    )

    if max_entropy <= 0:

        return 0.0

    return float(
        entropy
        /
        max_entropy
    )


def safe_quantile(
    x,
    q,
):

    x = pd.to_numeric(
        pd.Series(
            x
        ),
        errors="coerce",
    ).dropna()

    if len(
        x
    ) == 0:

        return np.nan

    return float(
        x.quantile(
            q
        )
    )


# ============================================================
# Argument parser
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser()


    # This is the exact input used by the formal finalizer.
    # It already contains:
    #
    #   region_id
    #   cnn_consensus_percentile
    #   cnn_ensemble_prob
    #   cnn_seed_percentile_sd
    #   cnn_seed_sd
    #
    parser.add_argument(
        "--formal_all_enhancer_windows",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "00_input_audit/"
            "Fig2_enhancer_like_all_10seed_scored_windows.tsv"
        ),
    )


    # Exact formal top1 output.
    parser.add_argument(
        "--formal_top1",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "01_representative_windows/"
            "Fig2_enhancer_like_consensus_top1_windows.tsv"
        ),
    )


    # Contains the 10 individual seed percentiles / probabilities.
    parser.add_argument(
        "--harmonized_master",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "CNN_10seed_harmonization_audit/"
            "CNN_LOCO_10seed_harmonized_master.tsv"
        ),
    )


    # Real coordinate table.
    parser.add_argument(
        "--all_windows",
        default=(
            "input/"
            "dl_input/"
            "all_windows.tsv"
        ),
    )


    parser.add_argument(
        "--outdir",
        default=(
            "results/"
            "deep_learning_sequence_grammar/"
            "Fig2_10seed_consensus_interpretation/"
            "06_window_selection_robustness"
        ),
    )


    return parser.parse_args()


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()


    os.makedirs(
        args.outdir,
        exist_ok=True,
    )


    print()
    print("=" * 88)
    print("FIG2 REPRESENTATIVE-WINDOW ROBUSTNESS AUDIT")
    print("=" * 88)


    # ========================================================
    # 1. Read exact formal all-enhancer-window table
    # ========================================================

    print()
    print(
        "Reading formal enhancer-like window table:"
    )

    print(
        args.formal_all_enhancer_windows
    )


    formal_all = pd.read_csv(
        args.formal_all_enhancer_windows,
        sep="\t",
    )


    required_formal = [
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
        "cnn_seed_percentile_range",
        "region_id",
    ]


    missing = [
        c
        for c in required_formal
        if c not in formal_all.columns
    ]


    if missing:

        raise ValueError(
            "Missing columns in formal all-window table:\n"
            +
            "\n".join(
                missing
            )
        )


    if not (
        formal_all[
            "true_label"
        ]
        ==
        1
    ).all():

        raise ValueError(
            "Formal all-window table contains "
            "non-enhancer-like rows."
        )


    if formal_all[
        "seq_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicated seq_id in formal all-window table."
        )


    if "window_number" not in formal_all.columns:

        formal_all[
            "window_number"
        ] = formal_all[
            "seq_id"
        ].map(
            parse_window_number
        )


    print(
        "Enhancer-like windows:",
        len(
            formal_all
        ),
    )

    print(
        "Enhancer-like regions:",
        formal_all[
            "region_id"
        ].nunique(),
    )


    if formal_all[
        "region_id"
    ].nunique() != EXPECTED_POSITIVE_REGIONS:

        raise ValueError(
            "Expected the full set of enhancer-like regions."
        )


    # ========================================================
    # 2. Reproduce exact formal consensus top1
    #
    # Exact hierarchy from the formal finalizer:
    #
    # 1. cnn_consensus_percentile      descending
    # 2. cnn_ensemble_prob             descending
    # 3. cnn_seed_percentile_sd        ascending
    # 4. cnn_seed_sd                   ascending
    # 5. window_number                 ascending
    # ========================================================

    sorted_formal = (
        formal_all.sort_values(
            [
                "region_id",
                "cnn_consensus_percentile",
                "cnn_ensemble_prob",
                "cnn_seed_percentile_sd",
                "cnn_seed_sd",
                "window_number",
            ],
            ascending=[
                True,
                False,
                False,
                True,
                True,
                True,
            ],
            kind="mergesort",
        )
        .reset_index(
            drop=True
        )
    )


    recomputed_top1 = (
        sorted_formal.drop_duplicates(
            subset=[
                "region_id"
            ],
            keep="first",
        )
        .copy()
    )


    recomputed_top1 = recomputed_top1[
        [
            "region_id",
            "seq_id",
        ]
    ].rename(
        columns={
            "seq_id":
                "recomputed_formal_top1_seq_id",
        }
    )


    # ========================================================
    # 3. Read exact stored formal top1
    # ========================================================

    print()
    print(
        "Reading stored formal top1 table:"
    )

    print(
        args.formal_top1
    )


    formal_top1 = pd.read_csv(
        args.formal_top1,
        sep="\t",
    )


    if (
        "region_id"
        not in formal_top1.columns
        or
        "seq_id"
        not in formal_top1.columns
    ):

        raise ValueError(
            "formal_top1 must contain region_id and seq_id."
        )


    if len(
        formal_top1
    ) != EXPECTED_POSITIVE_REGIONS:

        raise ValueError(
            f"Expected the full set of top1 windows; "
            f"found {len(formal_top1)}"
        )


    if formal_top1[
        "region_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicated region_id in formal top1."
        )


    stored_top1 = formal_top1[
        [
            "region_id",
            "seq_id",
        ]
    ].rename(
        columns={
            "seq_id":
                "stored_formal_top1_seq_id",
        }
    )


    formal_match = recomputed_top1.merge(
        stored_top1,
        on="region_id",
        how="outer",
        validate="one_to_one",
    )


    formal_match[
        "top1_exact_match"
    ] = (
        formal_match[
            "recomputed_formal_top1_seq_id"
        ]
        ==
        formal_match[
            "stored_formal_top1_seq_id"
        ]
    )


    n_exact_match = int(
        formal_match[
            "top1_exact_match"
        ].sum()
    )


    print()
    print(
        "Formal top1 reproduction:",
        f"{n_exact_match}/{EXPECTED_POSITIVE_REGIONS}",
    )


    formal_match_out = os.path.join(
        args.outdir,
        "Fig2_formal_top1_exact_reproduction.tsv",
    )


    formal_match.to_csv(
        formal_match_out,
        sep="\t",
        index=False,
    )


    if n_exact_match != EXPECTED_POSITIVE_REGIONS:

        mismatch = formal_match.loc[
            ~formal_match[
                "top1_exact_match"
            ]
        ]


        mismatch_out = os.path.join(
            args.outdir,
            "Fig2_formal_top1_reproduction_MISMATCH.tsv",
        )


        mismatch.to_csv(
            mismatch_out,
            sep="\t",
            index=False,
        )


        raise RuntimeError(
            "Formal top1 reproduction FAILED. "
            f"{EXPECTED_POSITIVE_REGIONS - n_exact_match} regions differ. "
            f"See {mismatch_out}"
        )


    print(
        "PASS: formal top1 reproduced exactly."
    )


    # ========================================================
    # 4. Read 10-seed harmonized predictions
    # ========================================================

    print()
    print(
        "Reading harmonized 10-seed predictions:"
    )

    print(
        args.harmonized_master
    )


    harmonized = pd.read_csv(
        args.harmonized_master,
        sep="\t",
    )


    required_harmonized = [
        "seq_id",
        "true_label",
        "cnn_ensemble_prob",
        "cnn_seed_sd",
        "cnn_seed_percentile_sd",
        "fold",
        "heldout_chr",
    ]


    for seed in SEEDS:

        required_harmonized.extend(
            [
                f"prob_seed_{seed}",
                f"percentile_seed_{seed}",
            ]
        )


    missing = [
        c
        for c in required_harmonized
        if c not in harmonized.columns
    ]


    if missing:

        raise ValueError(
            "Missing columns in harmonized master:\n"
            +
            "\n".join(
                missing
            )
        )


    if harmonized[
        "seq_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicated seq_id in harmonized master."
        )


    harmonized_keep = [
        "seq_id",
    ]


    for seed in SEEDS:

        harmonized_keep.extend(
            [
                f"prob_seed_{seed}",
                f"percentile_seed_{seed}",
            ]
        )


    formal_all = formal_all.merge(
        harmonized[
            harmonized_keep
        ],
        on="seq_id",
        how="left",
        validate="one_to_one",
    )


    seed_cols = [
        f"percentile_seed_{seed}"
        for seed in SEEDS
    ]


    if formal_all[
        seed_cols
    ].isna().any().any():

        bad = formal_all.loc[
            formal_all[
                seed_cols
            ].isna().any(
                axis=1
            ),
            [
                "region_id",
                "seq_id",
            ],
        ]


        raise ValueError(
            "Some formal enhancer-like windows lack "
            "seed-specific percentile values.\n"
            +
            bad.head(
                20
            ).to_string(
                index=False
            )
        )


    # ========================================================
    # 5. Read exact coordinates
    # ========================================================

    print()
    print(
        "Reading window coordinates:"
    )

    print(
        args.all_windows
    )


    coords = pd.read_csv(
        args.all_windows,
        sep="\t",
    )


    required_coords = [
        "region_id",
        "chr",
        "window_id",
        "window_start",
        "window_end",
        "window_size",
    ]


    missing = [
        c
        for c in required_coords
        if c not in coords.columns
    ]


    if missing:

        raise ValueError(
            "Missing columns in all_windows.tsv:\n"
            +
            "\n".join(
                missing
            )
        )


    if coords[
        "window_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicated window_id in all_windows.tsv."
        )


    coord_keep = coords[
        [
            "window_id",
            "region_id",
            "chr",
            "window_start",
            "window_end",
            "window_size",
        ]
    ].copy()


    coord_keep = coord_keep.rename(
        columns={
            "window_id":
                "seq_id",

            "region_id":
                "coord_region_id",

            "chr":
                "coord_chr",
        }
    )


    formal_all = formal_all.merge(
        coord_keep,
        on="seq_id",
        how="left",
        validate="one_to_one",
    )


    if formal_all[
        [
            "coord_region_id",
            "coord_chr",
            "window_start",
            "window_end",
        ]
    ].isna().any().any():

        bad = formal_all.loc[
            formal_all[
                [
                    "coord_region_id",
                    "coord_chr",
                    "window_start",
                    "window_end",
                ]
            ].isna().any(
                axis=1
            ),
            [
                "region_id",
                "seq_id",
            ],
        ]


        raise ValueError(
            "Missing coordinates for formal enhancer-like windows.\n"
            +
            bad.head(
                20
            ).to_string(
                index=False
            )
        )


    region_mismatch = (
        formal_all[
            "region_id"
        ].astype(
            str
        )
        !=
        formal_all[
            "coord_region_id"
        ].astype(
            str
        )
    )


    if region_mismatch.any():

        bad = formal_all.loc[
            region_mismatch,
            [
                "seq_id",
                "region_id",
                "coord_region_id",
            ],
        ]


        raise ValueError(
            "region_id mismatch between formal table "
            "and all_windows.tsv.\n"
            +
            bad.head(
                20
            ).to_string(
                index=False
            )
        )


    formal_all[
        "window_start"
    ] = pd.to_numeric(
        formal_all[
            "window_start"
        ],
        errors="raise",
    ).astype(
        int
    )


    formal_all[
        "window_end"
    ] = pd.to_numeric(
        formal_all[
            "window_end"
        ],
        errors="raise",
    ).astype(
        int
    )


    # ========================================================
    # 6. Region-level robustness
    # ========================================================

    region_rows = []

    seed_rows = []


    grouped = formal_all.groupby(
        "region_id",
        sort=True,
    )


    for region_index, (
        region_id,
        g,
    ) in enumerate(
        grouped,
        start=1,
    ):

        g = g.copy()


        # ====================================================
        # Formal consensus ranking
        # ====================================================

        consensus_sorted = (
            g.sort_values(
                [
                    "cnn_consensus_percentile",
                    "cnn_ensemble_prob",
                    "cnn_seed_percentile_sd",
                    "cnn_seed_sd",
                    "window_number",
                ],
                ascending=[
                    False,
                    False,
                    True,
                    True,
                    True,
                ],
                kind="mergesort",
            )
            .reset_index(
                drop=True
            )
        )


        top1 = consensus_sorted.iloc[
            0
        ]


        n_windows = len(
            consensus_sorted
        )


        if n_windows >= 2:

            top2 = consensus_sorted.iloc[
                1
            ]

        else:

            top2 = None


        top1_id = str(
            top1[
                "seq_id"
            ]
        )


        top1_score = float(
            top1[
                "cnn_consensus_percentile"
            ]
        )


        # ====================================================
        # Top1 vs Top2
        # ====================================================

        if top2 is not None:

            top2_id = str(
                top2[
                    "seq_id"
                ]
            )

            top2_score = float(
                top2[
                    "cnn_consensus_percentile"
                ]
            )

            top1_minus_top2 = (
                top1_score
                -
                top2_score
            )


            top1_top2_overlap_bp = (
                interval_overlap_bp(
                    top1[
                        "coord_chr"
                    ],
                    top1[
                        "window_start"
                    ],
                    top1[
                        "window_end"
                    ],
                    top2[
                        "coord_chr"
                    ],
                    top2[
                        "window_start"
                    ],
                    top2[
                        "window_end"
                    ],
                )
            )


            top1_top2_overlap_fraction = (
                interval_overlap_fraction_min(
                    top1[
                        "coord_chr"
                    ],
                    top1[
                        "window_start"
                    ],
                    top1[
                        "window_end"
                    ],
                    top2[
                        "coord_chr"
                    ],
                    top2[
                        "window_start"
                    ],
                    top2[
                        "window_end"
                    ],
                )
            )


            top1_top2_jaccard = (
                interval_jaccard(
                    top1[
                        "coord_chr"
                    ],
                    top1[
                        "window_start"
                    ],
                    top1[
                        "window_end"
                    ],
                    top2[
                        "coord_chr"
                    ],
                    top2[
                        "window_start"
                    ],
                    top2[
                        "window_end"
                    ],
                )
            )


            top1_top2_center_distance = abs(
                center_position(
                    top1[
                        "window_start"
                    ],
                    top1[
                        "window_end"
                    ],
                )
                -
                center_position(
                    top2[
                        "window_start"
                    ],
                    top2[
                        "window_end"
                    ],
                )
            )


        else:

            top2_id = np.nan

            top2_score = np.nan

            top1_minus_top2 = np.nan

            top1_top2_overlap_bp = np.nan

            top1_top2_overlap_fraction = np.nan

            top1_top2_jaccard = np.nan

            top1_top2_center_distance = np.nan


        # ====================================================
        # Within-region consensus score heterogeneity
        # ====================================================

        region_scores = pd.to_numeric(
            g[
                "cnn_consensus_percentile"
            ],
            errors="raise",
        )


        region_median = float(
            region_scores.median()
        )


        region_mean = float(
            region_scores.mean()
        )


        region_sd = float(
            region_scores.std(
                ddof=0
            )
        )


        region_range = float(
            region_scores.max()
            -
            region_scores.min()
        )


        top1_minus_median = float(
            top1_score
            -
            region_median
        )


        # ====================================================
        # Seed-specific top1 selection
        #
        # Primary:
        #   seed percentile
        #
        # Exact ties:
        #   raw probability of same seed
        #   formal consensus percentile
        #   ensemble probability
        #   seed-percentile SD
        #   seed probability SD
        #   deterministic window number
        #
        # The tie hierarchy affects only exact seed-specific
        # percentile ties.
        # ====================================================

        seed_selected_ids = []

        seed_exact_match_flags = []

        seed_overlap_fractions = []

        seed_jaccards = []

        seed_center_distances = []


        for seed in SEEDS:

            percentile_col = (
                f"percentile_seed_{seed}"
            )

            prob_col = (
                f"prob_seed_{seed}"
            )


            seed_sorted = (
                g.sort_values(
                    [
                        percentile_col,
                        prob_col,
                        "cnn_consensus_percentile",
                        "cnn_ensemble_prob",
                        "cnn_seed_percentile_sd",
                        "cnn_seed_sd",
                        "window_number",
                    ],
                    ascending=[
                        False,
                        False,
                        False,
                        False,
                        True,
                        True,
                        True,
                    ],
                    kind="mergesort",
                )
                .reset_index(
                    drop=True
                )
            )


            seed_top = seed_sorted.iloc[
                0
            ]


            seed_top_id = str(
                seed_top[
                    "seq_id"
                ]
            )


            exact_match = int(
                seed_top_id
                ==
                top1_id
            )


            overlap_bp = interval_overlap_bp(
                top1[
                    "coord_chr"
                ],
                top1[
                    "window_start"
                ],
                top1[
                    "window_end"
                ],
                seed_top[
                    "coord_chr"
                ],
                seed_top[
                    "window_start"
                ],
                seed_top[
                    "window_end"
                ],
            )


            overlap_fraction = (
                interval_overlap_fraction_min(
                    top1[
                        "coord_chr"
                    ],
                    top1[
                        "window_start"
                    ],
                    top1[
                        "window_end"
                    ],
                    seed_top[
                        "coord_chr"
                    ],
                    seed_top[
                        "window_start"
                    ],
                    seed_top[
                        "window_end"
                    ],
                )
            )


            jaccard = interval_jaccard(
                top1[
                    "coord_chr"
                ],
                top1[
                    "window_start"
                ],
                top1[
                    "window_end"
                ],
                seed_top[
                    "coord_chr"
                ],
                seed_top[
                    "window_start"
                ],
                seed_top[
                    "window_end"
                ],
            )


            center_distance = abs(
                center_position(
                    top1[
                        "window_start"
                    ],
                    top1[
                        "window_end"
                    ],
                )
                -
                center_position(
                    seed_top[
                        "window_start"
                    ],
                    seed_top[
                        "window_end"
                    ],
                )
            )


            seed_selected_ids.append(
                seed_top_id
            )

            seed_exact_match_flags.append(
                exact_match
            )

            seed_overlap_fractions.append(
                overlap_fraction
            )

            seed_jaccards.append(
                jaccard
            )

            seed_center_distances.append(
                center_distance
            )


            seed_rows.append(
                {
                    "region_id":
                        region_id,

                    "seed":
                        seed,

                    "n_windows_in_region":
                        n_windows,

                    "consensus_top1_seq_id":
                        top1_id,

                    "seed_top1_seq_id":
                        seed_top_id,

                    "seed_top1_percentile":
                        float(
                            seed_top[
                                percentile_col
                            ]
                        ),

                    "seed_top1_probability":
                        float(
                            seed_top[
                                prob_col
                            ]
                        ),

                    "exactly_matches_consensus_top1":
                        exact_match,

                    "overlap_bp_with_consensus_top1":
                        overlap_bp,

                    "overlap_fraction_with_consensus_top1":
                        overlap_fraction,

                    "jaccard_with_consensus_top1":
                        jaccard,

                    "center_distance_bp_from_consensus_top1":
                        center_distance,

                    "seed_top1_chr":
                        str(
                            seed_top[
                                "coord_chr"
                            ]
                        ),

                    "seed_top1_start":
                        int(
                            seed_top[
                                "window_start"
                            ]
                        ),

                    "seed_top1_end":
                        int(
                            seed_top[
                                "window_end"
                            ]
                        ),
                }
            )


        # ====================================================
        # Seed-choice stability metrics
        # ====================================================

        exact_support_n = int(
            sum(
                seed_exact_match_flags
            )
        )


        exact_support_fraction = float(
            exact_support_n
            /
            len(
                SEEDS
            )
        )


        n_unique_seed_top1_windows = len(
            set(
                seed_selected_ids
            )
        )


        seed_choice_counts = (
            pd.Series(
                seed_selected_ids
            )
            .value_counts()
        )


        majority_window_id = str(
            seed_choice_counts.index[
                0
            ]
        )


        majority_support_n = int(
            seed_choice_counts.iloc[
                0
            ]
        )


        majority_support_fraction = float(
            majority_support_n
            /
            len(
                SEEDS
            )
        )


        choice_entropy = normalized_entropy(
            seed_selected_ids
        )


        # ====================================================
        # Region output
        # ====================================================

        region_rows.append(
            {
                "region_id":
                    region_id,

                "n_windows":
                    n_windows,

                # --------------------------------------------
                # Formal consensus top1
                # --------------------------------------------

                "consensus_top1_seq_id":
                    top1_id,

                "top1_consensus_percentile":
                    top1_score,

                "top1_chr":
                    str(
                        top1[
                            "coord_chr"
                        ]
                    ),

                "top1_start":
                    int(
                        top1[
                            "window_start"
                        ]
                    ),

                "top1_end":
                    int(
                        top1[
                            "window_end"
                        ]
                    ),

                # --------------------------------------------
                # Top2
                # --------------------------------------------

                "consensus_top2_seq_id":
                    top2_id,

                "top2_consensus_percentile":
                    top2_score,

                "top1_minus_top2":
                    top1_minus_top2,

                "top1_top2_overlap_bp":
                    top1_top2_overlap_bp,

                "top1_top2_overlap_fraction":
                    top1_top2_overlap_fraction,

                "top1_top2_jaccard":
                    top1_top2_jaccard,

                "top1_top2_center_distance_bp":
                    top1_top2_center_distance,

                # --------------------------------------------
                # Within-region heterogeneity
                # --------------------------------------------

                "region_mean_consensus_percentile":
                    region_mean,

                "region_median_consensus_percentile":
                    region_median,

                "top1_minus_region_median":
                    top1_minus_median,

                "within_region_consensus_sd":
                    region_sd,

                "within_region_consensus_range":
                    region_range,

                # --------------------------------------------
                # Exact seed agreement
                # --------------------------------------------

                "consensus_top1_exact_seed_support_n":
                    exact_support_n,

                "consensus_top1_exact_seed_support_fraction":
                    exact_support_fraction,

                # --------------------------------------------
                # Spatial seed agreement
                #
                # These metrics are important because two seeds
                # can choose different named windows while still
                # pointing to the same overlapping sequence
                # neighborhood.
                # --------------------------------------------

                "median_seed_top1_overlap_fraction_with_consensus":
                    float(
                        np.median(
                            seed_overlap_fractions
                        )
                    ),

                "minimum_seed_top1_overlap_fraction_with_consensus":
                    float(
                        np.min(
                            seed_overlap_fractions
                        )
                    ),

                "median_seed_top1_jaccard_with_consensus":
                    float(
                        np.median(
                            seed_jaccards
                        )
                    ),

                "median_seed_top1_center_distance_bp":
                    float(
                        np.median(
                            seed_center_distances
                        )
                    ),

                "maximum_seed_top1_center_distance_bp":
                    float(
                        np.max(
                            seed_center_distances
                        )
                    ),

                # --------------------------------------------
                # Dispersion of seed choices
                # --------------------------------------------

                "n_unique_seed_specific_top1_windows":
                    n_unique_seed_top1_windows,

                "seed_choice_normalized_entropy":
                    choice_entropy,

                "seed_majority_top1_seq_id":
                    majority_window_id,

                "seed_majority_support_n":
                    majority_support_n,

                "seed_majority_support_fraction":
                    majority_support_fraction,

                "consensus_top1_equals_seed_majority":
                    int(
                        top1_id
                        ==
                        majority_window_id
                    ),
            }
        )


        if (
            region_index % 500
            ==
            0
        ):

            print(
                f"Processed "
                f"{region_index}/{EXPECTED_POSITIVE_REGIONS} regions"
            )


    # ========================================================
    # 7. Assemble outputs
    # ========================================================

    region_df = pd.DataFrame(
        region_rows
    )


    seed_df = pd.DataFrame(
        seed_rows
    )


    if len(
        region_df
    ) != EXPECTED_POSITIVE_REGIONS:

        raise RuntimeError(
            f"Expected the full set of region rows; "
            f"found {len(region_df)}"
        )


    if len(
        seed_df
    ) != (
        EXPECTED_POSITIVE_REGIONS
        *
        10
    ):

        raise RuntimeError(
            "Unexpected number of "
            "region x seed rows; "
            f"found {len(seed_df)}"
        )


    # ========================================================
    # 8. Summary
    #
    # IMPORTANT:
    # No arbitrary stable / unstable cutoff is imposed here.
    #
    # We report continuous distributions and several
    # interpretable reference proportions.
    # ========================================================

    multi = region_df.loc[
        region_df[
            "n_windows"
        ]
        >=
        2
    ].copy()


    summary_rows = []


    def add(
        metric,
        value,
    ):

        summary_rows.append(
            {
                "metric":
                    metric,

                "value":
                    value,
            }
        )


    add(
        "n_regions",
        len(
            region_df
        ),
    )


    add(
        "n_multiwindow_regions",
        len(
            multi
        ),
    )


    add(
        "n_single_window_regions",
        int(
            (
                region_df[
                    "n_windows"
                ]
                ==
                1
            ).sum()
        ),
    )


    add(
        "median_windows_per_region",
        float(
            region_df[
                "n_windows"
            ].median()
        ),
    )


    # ========================================================
    # Top1 - Top2 score separation
    # ========================================================

    for label, q in [
        (
            "q10",
            0.10,
        ),
        (
            "q25",
            0.25,
        ),
        (
            "median",
            0.50,
        ),
        (
            "q75",
            0.75,
        ),
        (
            "q90",
            0.90,
        ),
    ]:

        add(
            f"{label}_top1_minus_top2",
            safe_quantile(
                multi[
                    "top1_minus_top2"
                ],
                q,
            ),
        )


    # ========================================================
    # Top1 relative to all region windows
    # ========================================================

    add(
        "median_top1_minus_region_median",
        safe_quantile(
            region_df[
                "top1_minus_region_median"
            ],
            0.50,
        ),
    )


    add(
        "median_within_region_consensus_sd",
        safe_quantile(
            region_df[
                "within_region_consensus_sd"
            ],
            0.50,
        ),
    )


    add(
        "median_within_region_consensus_range",
        safe_quantile(
            region_df[
                "within_region_consensus_range"
            ],
            0.50,
        ),
    )


    # ========================================================
    # Top1 / top2 spatial relationship
    # ========================================================

    add(
        "median_top1_top2_overlap_bp",
        safe_quantile(
            multi[
                "top1_top2_overlap_bp"
            ],
            0.50,
        ),
    )


    add(
        "median_top1_top2_overlap_fraction",
        safe_quantile(
            multi[
                "top1_top2_overlap_fraction"
            ],
            0.50,
        ),
    )


    add(
        "median_top1_top2_jaccard",
        safe_quantile(
            multi[
                "top1_top2_jaccard"
            ],
            0.50,
        ),
    )


    add(
        "median_top1_top2_center_distance_bp",
        safe_quantile(
            multi[
                "top1_top2_center_distance_bp"
            ],
            0.50,
        ),
    )


    add(
        "fraction_top1_top2_exact_same_window",
        0.0,
    )


    add(
        "fraction_top1_top2_nonoverlapping",
        float(
            (
                multi[
                    "top1_top2_overlap_bp"
                ]
                ==
                0
            ).mean()
        ),
    )


    # Descriptive reference points, not stability definitions.

    add(
        "fraction_top1_top2_overlap_fraction_ge_0p5",
        float(
            (
                multi[
                    "top1_top2_overlap_fraction"
                ]
                >=
                0.5
            ).mean()
        ),
    )


    add(
        "fraction_top1_top2_overlap_fraction_ge_0p8",
        float(
            (
                multi[
                    "top1_top2_overlap_fraction"
                ]
                >=
                0.8
            ).mean()
        ),
    )


    # ========================================================
    # Exact seed agreement distribution
    # ========================================================

    add(
        "median_consensus_top1_exact_seed_support_n",
        safe_quantile(
            region_df[
                "consensus_top1_exact_seed_support_n"
            ],
            0.50,
        ),
    )


    add(
        "mean_consensus_top1_exact_seed_support_n",
        float(
            region_df[
                "consensus_top1_exact_seed_support_n"
            ].mean()
        ),
    )


    for n_support in range(
        0,
        11,
    ):

        add(
            f"n_regions_exact_seed_support_{n_support}_of_10",
            int(
                (
                    region_df[
                        "consensus_top1_exact_seed_support_n"
                    ]
                    ==
                    n_support
                ).sum()
            ),
        )


    # Again, these are reported reference proportions,
    # not thresholds used to define biological classes.

    add(
        "fraction_consensus_top1_exact_support_10of10",
        float(
            (
                region_df[
                    "consensus_top1_exact_seed_support_n"
                ]
                ==
                10
            ).mean()
        ),
    )


    add(
        "fraction_consensus_top1_exact_support_ge8of10",
        float(
            (
                region_df[
                    "consensus_top1_exact_seed_support_n"
                ]
                >=
                8
            ).mean()
        ),
    )


    add(
        "fraction_consensus_top1_exact_support_ge5of10",
        float(
            (
                region_df[
                    "consensus_top1_exact_seed_support_n"
                ]
                >=
                5
            ).mean()
        ),
    )


    # ========================================================
    # Spatial seed agreement
    # ========================================================

    add(
        "median_region_median_seed_top1_overlap_fraction",
        safe_quantile(
            region_df[
                "median_seed_top1_overlap_fraction_with_consensus"
            ],
            0.50,
        ),
    )


    add(
        "median_region_minimum_seed_top1_overlap_fraction",
        safe_quantile(
            region_df[
                "minimum_seed_top1_overlap_fraction_with_consensus"
            ],
            0.50,
        ),
    )


    add(
        "median_region_median_seed_top1_center_distance_bp",
        safe_quantile(
            region_df[
                "median_seed_top1_center_distance_bp"
            ],
            0.50,
        ),
    )


    add(
        "median_region_maximum_seed_top1_center_distance_bp",
        safe_quantile(
            region_df[
                "maximum_seed_top1_center_distance_bp"
            ],
            0.50,
        ),
    )


    # ========================================================
    # Seed-choice dispersion
    # ========================================================

    add(
        "median_n_unique_seed_specific_top1_windows",
        safe_quantile(
            region_df[
                "n_unique_seed_specific_top1_windows"
            ],
            0.50,
        ),
    )


    add(
        "median_seed_choice_normalized_entropy",
        safe_quantile(
            region_df[
                "seed_choice_normalized_entropy"
            ],
            0.50,
        ),
    )


    add(
        "fraction_consensus_top1_equals_seed_majority",
        float(
            region_df[
                "consensus_top1_equals_seed_majority"
            ].mean()
        ),
    )


    add(
        "median_seed_majority_support_fraction",
        safe_quantile(
            region_df[
                "seed_majority_support_fraction"
            ],
            0.50,
        ),
    )


    # ========================================================
    # Formal reproduction check
    # ========================================================

    add(
        "formal_top1_exact_reproduction_n",
        n_exact_match,
    )


    add(
        "formal_top1_exact_reproduction_fraction",
        float(
            n_exact_match
            /
            EXPECTED_POSITIVE_REGIONS
        ),
    )


    summary_df = pd.DataFrame(
        summary_rows
    )


    # ========================================================
    # 9. Extra distribution tables
    # ========================================================

    exact_support_dist = (
        region_df[
            "consensus_top1_exact_seed_support_n"
        ]
        .value_counts()
        .reindex(
            range(
                0,
                11,
            ),
            fill_value=0,
        )
        .rename_axis(
            "exact_seed_support_n"
        )
        .reset_index(
            name="n_regions"
        )
    )


    exact_support_dist[
        "fraction_regions"
    ] = (
        exact_support_dist[
            "n_regions"
        ]
        /
        len(
            region_df
        )
    )


    n_unique_dist = (
        region_df[
            "n_unique_seed_specific_top1_windows"
        ]
        .value_counts()
        .sort_index()
        .rename_axis(
            "n_unique_seed_specific_top1_windows"
        )
        .reset_index(
            name="n_regions"
        )
    )


    n_unique_dist[
        "fraction_regions"
    ] = (
        n_unique_dist[
            "n_regions"
        ]
        /
        len(
            region_df
        )
    )


    # ========================================================
    # 10. Write outputs
    # ========================================================

    region_out = os.path.join(
        args.outdir,
        "Fig2_window_selection_region_level_robustness.tsv",
    )


    seed_out = os.path.join(
        args.outdir,
        "Fig2_window_selection_seed_specific_top1.tsv",
    )


    summary_out = os.path.join(
        args.outdir,
        "Fig2_window_selection_robustness_summary.tsv",
    )


    exact_support_out = os.path.join(
        args.outdir,
        "Fig2_window_selection_exact_seed_support_distribution.tsv",
    )


    unique_choice_out = os.path.join(
        args.outdir,
        "Fig2_window_selection_unique_seed_top1_distribution.tsv",
    )


    region_df.to_csv(
        region_out,
        sep="\t",
        index=False,
    )


    seed_df.to_csv(
        seed_out,
        sep="\t",
        index=False,
    )


    summary_df.to_csv(
        summary_out,
        sep="\t",
        index=False,
    )


    exact_support_dist.to_csv(
        exact_support_out,
        sep="\t",
        index=False,
    )


    n_unique_dist.to_csv(
        unique_choice_out,
        sep="\t",
        index=False,
    )


    # ========================================================
    # 11. Console report
    # ========================================================

    print()
    print("=" * 88)
    print("FIG2 WINDOW-SELECTION ROBUSTNESS AUDIT COMPLETE")
    print("=" * 88)


    print(
        "Formal top1 reproduction:             "
        f"{n_exact_match}/{EXPECTED_POSITIVE_REGIONS}"
    )


    print(
        "Regions:                              "
        f"{len(region_df)}"
    )


    print(
        "Median windows / region:              "
        f"{region_df['n_windows'].median():.3f}"
    )


    print()
    print(
        "TOP1 vs TOP2"
    )


    print(
        "Median consensus gap:                 "
        f"{multi['top1_minus_top2'].median():.6f}"
    )


    print(
        "Median overlap bp:                    "
        f"{multi['top1_top2_overlap_bp'].median():.1f}"
    )


    print(
        "Median overlap fraction:              "
        f"{multi['top1_top2_overlap_fraction'].median():.6f}"
    )


    print(
        "Median center distance:               "
        f"{multi['top1_top2_center_distance_bp'].median():.1f} bp"
    )


    print(
        "Non-overlapping top1/top2 fraction:   "
        f"{(multi['top1_top2_overlap_bp'] == 0).mean():.4f}"
    )


    print()
    print(
        "10-SEED EXACT WINDOW AGREEMENT"
    )


    print(
        "Median exact support:                 "
        f"{region_df['consensus_top1_exact_seed_support_n'].median():.1f}/10"
    )


    print(
        "10/10 exact support fraction:         "
        f"{(region_df['consensus_top1_exact_seed_support_n'] == 10).mean():.4f}"
    )


    print(
        ">=8/10 exact support fraction:        "
        f"{(region_df['consensus_top1_exact_seed_support_n'] >= 8).mean():.4f}"
    )


    print(
        "Consensus top1 = seed-majority:       "
        f"{region_df['consensus_top1_equals_seed_majority'].mean():.4f}"
    )


    print()
    print(
        "10-SEED SPATIAL AGREEMENT"
    )


    print(
        "Median of region-level median overlap:"
        f" "
        f"{region_df['median_seed_top1_overlap_fraction_with_consensus'].median():.6f}"
    )


    print(
        "Median seed-choice center distance:   "
        f"{region_df['median_seed_top1_center_distance_bp'].median():.1f} bp"
    )


    print()
    print(
        "SEED-CHOICE DISPERSION"
    )


    print(
        "Median unique top1 windows / region:  "
        f"{region_df['n_unique_seed_specific_top1_windows'].median():.1f}"
    )


    print(
        "Median normalized choice entropy:     "
        f"{region_df['seed_choice_normalized_entropy'].median():.6f}"
    )


    print()
    print(
        "Outputs:"
    )


    print(
        "  Region-level:"
    )

    print(
        f"    {region_out}"
    )


    print(
        "  Seed-specific:"
    )

    print(
        f"    {seed_out}"
    )


    print(
        "  Summary:"
    )

    print(
        f"    {summary_out}"
    )


    print(
        "  Exact-support distribution:"
    )

    print(
        f"    {exact_support_out}"
    )


    print(
        "  Unique-choice distribution:"
    )

    print(
        f"    {unique_choice_out}"
    )


    print(
        "  Formal reproduction audit:"
    )

    print(
        f"    {formal_match_out}"
    )


    print("=" * 88)


if __name__ == "__main__":

    main()
