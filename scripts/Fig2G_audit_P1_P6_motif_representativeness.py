#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig2g P1/P6 motif-representativeness audit

Purpose
-------
Select representative real TF-MoDISco instances for the main figure
using two independent properties:

1. Motif representativeness
   - similarity between the real 35-bp seqlet and the aggregate
     TF-MoDISco sequence PWM

2. CNN importance
   - positive DeepSHAP attribution mass within the same real seqlet

Patterns
--------
P6 = pattern_6 = DOF/CDF-like
P1 = pattern_1 = ERF-like

Main-figure eligibility
-----------------------
cnn_consensus_percentile >= 0.90
seed123_probability      >= 0.90

Important
---------
This script does NOT rerun DeepSHAP, TF-MoDISco, Tomtom, or ISM.

It only audits already-frozen formal results.

All executable code is contained inside main() so that the script
cannot silently terminate after merely defining functions.
"""

from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd


# ============================================================
# Constants
# ============================================================

BASE = Path(
    "results/"
    "deep_learning_sequence_grammar/"
    "Fig2_10seed_consensus_interpretation"
)


H5_FILE = (
    BASE
    / "09_canonical_TFMoDISco"
    / "ALL"
    / "ALL_TFMoDISco_results.h5"
)


SHAP_NPZ = (
    BASE
    / "08_canonical_seed123_DeepSHAP"
    / "formal_SHAP"
    / "channel_level_SHAP_seed123_canonical_windows.npz"
)


OUTDIR = (
    BASE
    / "16_Fig2G_P1_P6_motif_representativeness_audit"
)


PATTERNS = {

    "pattern_6": {
        "label": "P6",
        "annotation": "DOF/CDF-like",
        "expected_support": 112,

        # Previous SHAP-only exemplar.
        "previous_window":
            "co_dACR_K27ac_union_001796__w003",
    },

    "pattern_1": {
        "label": "P1",
        "annotation": "ERF-like",
        "expected_support": 441,

        # Previous SHAP-only exemplar.
        "previous_window":
            "co_dACR_K27ac_union_001112__w001",
    },
}


CONSENSUS_MIN = 0.90
SEED123_MIN = 0.90


BASES = np.asarray(
    [
        "A",
        "C",
        "G",
        "T",
    ]
)


BASE_TO_INDEX = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}


COMPLEMENT = str.maketrans(
    "ACGT",
    "TGCA",
)


EPS = 1e-8


# ============================================================
# Utility functions
# ============================================================

def decode_value(x):

    if isinstance(
        x,
        (
            bytes,
            np.bytes_,
        ),
    ):
        return x.decode(
            "utf-8"
        )

    return str(
        x
    )


def reverse_complement(seq):

    return seq.translate(
        COMPLEMENT
    )[::-1]


# ============================================================
# Parse legacy TF-MoDISco serialized seqlet coordinate
#
# Example:
#
# b'example:1795,start:288,end:323,rc:False'
# ============================================================

def parse_seqlet_coordinate(raw):

    text = decode_value(
        raw
    ).strip()


    example_match = re.search(
        r"(?:example_idx|example)"
        r"\s*[:=]\s*(-?\d+)",
        text,
        flags=re.IGNORECASE,
    )


    start_match = re.search(
        r"start\s*[:=]\s*(-?\d+)",
        text,
        flags=re.IGNORECASE,
    )


    end_match = re.search(
        r"end\s*[:=]\s*(-?\d+)",
        text,
        flags=re.IGNORECASE,
    )


    rc_match = re.search(
        r"(?:is_revcomp|revcomp|rc)"
        r"\s*[:=]\s*"
        r"(True|False|true|false|0|1)",
        text,
        flags=re.IGNORECASE,
    )


    if (
        example_match is None
        or
        start_match is None
        or
        end_match is None
    ):
        raise RuntimeError(
            "Could not parse serialized seqlet:\n"
            + text
        )


    example_idx = int(
        example_match.group(
            1
        )
    )


    start = int(
        start_match.group(
            1
        )
    )


    end = int(
        end_match.group(
            1
        )
    )


    if rc_match is None:

        is_revcomp = False

    else:

        rc_value = (
            rc_match.group(
                1
            )
            .lower()
        )

        is_revcomp = (
            rc_value
            in
            [
                "true",
                "1",
            ]
        )


    return {
        "example_idx":
            example_idx,

        "start":
            start,

        "end":
            end,

        "is_revcomp":
            is_revcomp,

        "raw":
            text,
    }


# ============================================================
# Locate positive-metacluster pattern group
# ============================================================

def find_pattern_group(
    h5,
    pattern_name,
):

    candidates = []


    def visitor(
        name,
        obj,
    ):

        if not isinstance(
            obj,
            h5py.Group,
        ):
            return

        if (
            name.split("/")[-1]
            ==
            pattern_name
        ):
            candidates.append(
                name
            )


    h5.visititems(
        visitor
    )


    positive_candidates = [

        x

        for x in candidates

        if "metacluster_0" in x
    ]


    if len(
        positive_candidates
    ) != 1:

        raise RuntimeError(
            f"Could not uniquely locate "
            f"{pattern_name} in positive "
            f"metacluster.\nCandidates:\n"
            +
            "\n".join(
                candidates
            )
        )


    return positive_candidates[
        0
    ]


# ============================================================
# Convert aggregate sequence/fwd matrix to row-normalized PWM
#
# Input:
#     35 x 4 aggregate sequence matrix
#
# Output:
#     35 x 4 probability PWM
# ============================================================

def normalize_pwm(matrix):

    pwm = np.asarray(
        matrix,
        dtype=np.float64,
    ).copy()


    if (
        pwm.ndim != 2
        or
        pwm.shape[1] != 4
    ):
        raise RuntimeError(
            "Expected L x 4 pattern matrix; "
            f"observed {pwm.shape}"
        )


    row_sums = np.sum(
        pwm,
        axis=1,
    )


    bad_rows = (
        ~np.isfinite(
            row_sums
        )
        |
        (
            row_sums <= 0
        )
    )


    if np.any(
        bad_rows
    ):

        pwm[
            bad_rows,
            :
        ] = 0.25


        row_sums = np.sum(
            pwm,
            axis=1,
        )


    pwm = (
        pwm
        /
        row_sums[
            :,
            None
        ]
    )


    return pwm


# ============================================================
# Information content per position
#
# IC = 2 + sum p log2(p)
#
# 0 bits:
#     no preference
#
# 2 bits:
#     perfectly conserved
# ============================================================

def information_content(
    pwm,
):

    return (
        2.0
        +
        np.sum(
            pwm
            *
            np.log2(
                pwm
                +
                EPS
            ),
            axis=1,
        )
    )


# ============================================================
# Consensus sequence
# ============================================================

def pwm_consensus(
    pwm,
):

    idx = np.argmax(
        pwm,
        axis=1,
    )


    return "".join(
        BASES[
            idx
        ]
    )


# ============================================================
# Score one real seqlet against aggregate PWM
# ============================================================

def score_sequence_against_pwm(
    sequence,
    pwm,
):

    sequence = sequence.upper()


    if len(
        sequence
    ) != pwm.shape[0]:

        raise RuntimeError(
            f"Sequence length {len(sequence)} "
            f"does not match PWM width "
            f"{pwm.shape[0]}"
        )


    invalid = [

        base

        for base in sequence

        if base not in BASE_TO_INDEX
    ]


    if invalid:

        raise RuntimeError(
            "Non-ACGT nucleotide found in "
            f"seqlet: {sequence}"
        )


    base_idx = np.asarray(
        [
            BASE_TO_INDEX[
                base
            ]

            for base in sequence
        ],
        dtype=int,
    )


    positions = np.arange(
        len(
            sequence
        )
    )


    observed_probability = pwm[
        positions,
        base_idx,
    ]


    ic = information_content(
        pwm
    )


    total_ic = float(
        np.sum(
            ic
        )
    )


    if (
        not np.isfinite(
            total_ic
        )
        or
        total_ic <= 0
    ):
        raise RuntimeError(
            "Aggregate PWM has no "
            "positive information content."
        )


    consensus_idx = np.argmax(
        pwm,
        axis=1,
    )


    consensus_match = (
        base_idx
        ==
        consensus_idx
    ).astype(
        np.float64
    )


    # --------------------------------------------------------
    # Main motif-similarity metric
    #
    # Information-content-weighted probability assigned by
    # the aggregate PWM to the actual nucleotide.
    #
    # High-IC core positions contribute more than weak flanks.
    # --------------------------------------------------------

    weighted_pwm_probability = float(
        np.sum(
            ic
            *
            observed_probability
        )
        /
        total_ic
    )


    # --------------------------------------------------------
    # Information-content-weighted consensus identity
    # --------------------------------------------------------

    weighted_consensus_identity = float(
        np.sum(
            ic
            *
            consensus_match
        )
        /
        total_ic
    )


    # --------------------------------------------------------
    # Simple raw consensus identity
    # Included for human inspection only.
    # --------------------------------------------------------

    raw_consensus_identity = float(
        np.mean(
            consensus_match
        )
    )


    # --------------------------------------------------------
    # IC-weighted log2 odds versus uniform sequence
    # --------------------------------------------------------

    log2_odds = np.log2(
        (
            observed_probability
            +
            EPS
        )
        /
        0.25
    )


    weighted_log2_odds = float(
        np.sum(
            ic
            *
            log2_odds
        )
        /
        total_ic
    )


    return {

        "ic_weighted_pwm_probability":
            weighted_pwm_probability,

        "ic_weighted_consensus_identity":
            weighted_consensus_identity,

        "raw_consensus_identity":
            raw_consensus_identity,

        "ic_weighted_log2_odds":
            weighted_log2_odds,
    }


# ============================================================
# Pareto-front calculation
#
# Maximize simultaneously:
#
#     motif similarity
#     positive DeepSHAP mass
#
# A candidate is Pareto-optimal if no other candidate is
# at least as good in both dimensions and strictly better
# in at least one.
# ============================================================

def calculate_pareto_flags(
    dataframe,
    x_column,
    y_column,
):

    x = dataframe[
        x_column
    ].to_numpy(
        dtype=np.float64
    )


    y = dataframe[
        y_column
    ].to_numpy(
        dtype=np.float64
    )


    n = len(
        dataframe
    )


    keep = np.ones(
        n,
        dtype=bool,
    )


    for i in range(
        n
    ):

        dominated_by_other = (

            (x >= x[i])

            &

            (y >= y[i])

            &

            (
                (x > x[i])
                |
                (y > y[i])
            )
        )


        dominated_by_other[
            i
        ] = False


        if np.any(
            dominated_by_other
        ):

            keep[
                i
            ] = False


    return keep


# ============================================================
# Process one pattern
# ============================================================

def process_pattern(
    h5,
    pattern_name,
    pattern_info,
    window_ids,
    region_ids,
    sequences,
    consensus_scores,
    ensemble_probs,
    seed123_probs,
    observed_attribution,
):

    label = pattern_info[
        "label"
    ]


    annotation = pattern_info[
        "annotation"
    ]


    expected_support = pattern_info[
        "expected_support"
    ]


    previous_window = pattern_info[
        "previous_window"
    ]


    print()
    print("=" * 96)

    print(
        f"{label} | "
        f"{annotation}"
    )

    print("=" * 96)


    # ========================================================
    # Locate H5 pattern group
    # ========================================================

    pattern_path = find_pattern_group(
        h5,
        pattern_name,
    )


    print(
        "H5 path:"
    )

    print(
        " ",
        pattern_path
    )


    group = h5[
        pattern_path
    ]


    # ========================================================
    # Aggregate pattern PWM
    # ========================================================

    sequence_path = (
        "sequence/fwd"
    )


    if (
        sequence_path
        not in group
    ):
        raise RuntimeError(
            f"{pattern_name}: "
            f"{sequence_path} not found."
        )


    pwm = normalize_pwm(
        group[
            sequence_path
        ][...]
    )


    if (
        pwm.shape
        !=
        (
            35,
            4,
        )
    ):
        raise RuntimeError(
            f"{pattern_name}: expected 35x4 "
            f"PWM, observed {pwm.shape}"
        )


    ic = information_content(
        pwm
    )


    consensus_sequence = pwm_consensus(
        pwm
    )


    print(
        "PWM shape:",
        pwm.shape
    )


    print(
        "Total information content:",
        f"{np.sum(ic):.4f} bits"
    )


    print(
        "Consensus:"
    )

    print(
        " ",
        consensus_sequence
    )


    # ========================================================
    # Save aggregate PWM
    # ========================================================

    pwm_table = pd.DataFrame(
        pwm,
        columns=[
            "A",
            "C",
            "G",
            "T",
        ],
    )


    pwm_table.insert(
        0,
        "position_1based",
        np.arange(
            1,
            36,
        )
    )


    pwm_table[
        "information_content_bits"
    ] = ic


    pwm_table[
        "consensus_base"
    ] = list(
        consensus_sequence
    )


    pwm_table.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "aggregate_PWM.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    # ========================================================
    # Real seqlets and alignments
    # ========================================================

    seqlet_path = (
        "seqlets_and_alnmts/"
        "seqlets"
    )


    alignment_path = (
        "seqlets_and_alnmts/"
        "alnmts"
    )


    if (
        seqlet_path
        not in group
    ):
        raise RuntimeError(
            f"{pattern_name}: "
            "serialized seqlets missing."
        )


    if (
        alignment_path
        not in group
    ):
        raise RuntimeError(
            f"{pattern_name}: "
            "alignment array missing."
        )


    raw_seqlets = np.asarray(
        group[
            seqlet_path
        ][...]
    ).reshape(
        -1
    )


    alignments = np.asarray(
        group[
            alignment_path
        ][...]
    ).reshape(
        -1
    )


    if (
        len(
            raw_seqlets
        )
        !=
        expected_support
    ):
        raise RuntimeError(
            f"{pattern_name}: expected "
            f"{expected_support} seqlets; "
            f"observed {len(raw_seqlets)}"
        )


    if (
        len(
            alignments
        )
        !=
        len(
            raw_seqlets
        )
    ):
        raise RuntimeError(
            f"{pattern_name}: seqlet and "
            "alignment counts differ."
        )


    print(
        "Real seqlets:",
        len(
            raw_seqlets
        )
    )


    print(
        "Alignment-value distribution:"
    )


    unique_alignments, counts = np.unique(
        alignments,
        return_counts=True,
    )


    for value, count in zip(
        unique_alignments,
        counts,
    ):

        print(
            f"  alnmt={value}: "
            f"{count}"
        )


    # ========================================================
    # Audit every real seqlet
    # ========================================================

    rows = []


    for seqlet_index, raw_seqlet in enumerate(
        raw_seqlets,
        start=1,
    ):

        coord = parse_seqlet_coordinate(
            raw_seqlet
        )


        example_idx = int(
            coord[
                "example_idx"
            ]
        )


        start0 = int(
            coord[
                "start"
            ]
        )


        end0 = int(
            coord[
                "end"
            ]
        )


        is_revcomp = bool(
            coord[
                "is_revcomp"
            ]
        )


        if not (
            0
            <=
            example_idx
            <
            len(
                window_ids
            )
        ):
            raise RuntimeError(
                f"{pattern_name}: invalid "
                f"example_idx={example_idx}"
            )


        if not (
            0
            <=
            start0
            <
            end0
            <=
            500
        ):
            raise RuntimeError(
                f"{pattern_name}: invalid "
                f"seqlet interval "
                f"{start0}-{end0}"
            )


        if (
            end0
            -
            start0
            !=
            35
        ):
            raise RuntimeError(
                f"{pattern_name}: expected "
                "35-bp seqlet; observed "
                f"{end0-start0}"
            )


        full_sequence = sequences[
            example_idx
        ]


        raw_sequence = (
            full_sequence[
                start0:end0
            ]
            .upper()
        )


        if len(
            raw_sequence
        ) != 35:

            raise RuntimeError(
                f"{pattern_name}: failed to "
                "extract 35-bp seqlet."
            )


        # ----------------------------------------------------
        # Orient sequence consistently with pattern sequence/fwd
        # ----------------------------------------------------

        if is_revcomp:

            oriented_sequence = (
                reverse_complement(
                    raw_sequence
                )
            )

        else:

            oriented_sequence = (
                raw_sequence
            )


        motif_scores = (
            score_sequence_against_pwm(
                oriented_sequence,
                pwm,
            )
        )


        attr_segment = (
            observed_attribution[
                example_idx,
                start0:end0
            ]
        )


        positive_shap_mass = float(
            np.clip(
                attr_segment,
                0,
                None,
            ).sum()
        )


        negative_shap_mass = float(
            np.clip(
                attr_segment,
                None,
                0,
            ).sum()
        )


        row = {

            "pattern":
                pattern_name,

            "pattern_label":
                label,

            "annotation":
                annotation,

            "pattern_consensus":
                consensus_sequence,

            "seqlet_index":
                seqlet_index,

            "example_idx":
                example_idx,

            "window_id":
                window_ids[
                    example_idx
                ],

            "region_id":
                region_ids[
                    example_idx
                ],

            "seqlet_start_0based":
                start0,

            "seqlet_end_0based_exclusive":
                end0,

            "seqlet_start_1based":
                start0 + 1,

            "seqlet_end_1based_inclusive":
                end0,

            "seqlet_width":
                end0 - start0,

            "is_revcomp":
                int(
                    is_revcomp
                ),

            "alnmt":
                int(
                    alignments[
                        seqlet_index
                        -
                        1
                    ]
                ),

            "raw_seqlet_sequence":
                raw_sequence,

            "TFMoDISco_oriented_sequence":
                oriented_sequence,

            "positive_DeepSHAP_mass":
                positive_shap_mass,

            "negative_DeepSHAP_mass":
                negative_shap_mass,

            "signed_DeepSHAP_sum":
                float(
                    np.sum(
                        attr_segment
                    )
                ),

            "absolute_DeepSHAP_mass":
                float(
                    np.sum(
                        np.abs(
                            attr_segment
                        )
                    )
                ),

            "max_positive_DeepSHAP":
                float(
                    np.max(
                        attr_segment
                    )
                ),

            "cnn_consensus_percentile":
                float(
                    consensus_scores[
                        example_idx
                    ]
                ),

            "ensemble_probability":
                float(
                    ensemble_probs[
                        example_idx
                    ]
                ),

            "seed123_probability":
                float(
                    seed123_probs[
                        example_idx
                    ]
                ),

            "previous_main_figure_exemplar":
                int(
                    window_ids[
                        example_idx
                    ]
                    ==
                    previous_window
                ),

            **motif_scores,

            "raw_seqlet_coordinate":
                coord[
                    "raw"
                ],
        }


        rows.append(
            row
        )


    dataframe = pd.DataFrame(
        rows
    )


    # ========================================================
    # Eligibility
    # ========================================================

    dataframe[
        "main_figure_eligible"
    ] = (

        (
            dataframe[
                "cnn_consensus_percentile"
            ]
            >=
            CONSENSUS_MIN
        )

        &

        (
            dataframe[
                "seed123_probability"
            ]
            >=
            SEED123_MIN
        )
    ).astype(
        int
    )


    eligible = dataframe.loc[
        dataframe[
            "main_figure_eligible"
        ]
        ==
        1
    ].copy()


    if eligible.empty:

        raise RuntimeError(
            f"{pattern_name}: no candidates "
            "meet main-figure eligibility."
        )


    # ========================================================
    # Independent ranks
    # ========================================================

    eligible[
        "DeepSHAP_rank"
    ] = (

        eligible[
            "positive_DeepSHAP_mass"
        ]

        .rank(
            method="min",
            ascending=False,
        )

        .astype(
            int
        )
    )


    eligible[
        "PWM_similarity_rank"
    ] = (

        eligible[
            "ic_weighted_pwm_probability"
        ]

        .rank(
            method="min",
            ascending=False,
        )

        .astype(
            int
        )
    )


    # --------------------------------------------------------
    # Percentiles
    #
    # Larger = better.
    # --------------------------------------------------------

    eligible[
        "DeepSHAP_percentile"
    ] = (

        eligible[
            "positive_DeepSHAP_mass"
        ]

        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
    )


    eligible[
        "PWM_similarity_percentile"
    ] = (

        eligible[
            "ic_weighted_pwm_probability"
        ]

        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
    )


    # ========================================================
    # Pareto front
    # ========================================================

    eligible[
        "Pareto_optimal"
    ] = (

        calculate_pareto_flags(

            eligible,

            x_column=
                "ic_weighted_pwm_probability",

            y_column=
                "positive_DeepSHAP_mass",
        )

        .astype(
            int
        )
    )


    # ========================================================
    # Exploratory balanced score
    #
    # Geometric mean of two percentiles.
    #
    # This is NOT treated as a biological threshold.
    # It is only used to order candidates that are good in
    # both independent dimensions.
    # ========================================================

    eligible[
        "balanced_joint_percentile"
    ] = np.sqrt(

        eligible[
            "DeepSHAP_percentile"
        ]

        *

        eligible[
            "PWM_similarity_percentile"
        ]
    )


    # ========================================================
    # Merge rank columns back into full table
    # ========================================================

    metric_columns = [

        "seqlet_index",

        "DeepSHAP_rank",

        "PWM_similarity_rank",

        "DeepSHAP_percentile",

        "PWM_similarity_percentile",

        "Pareto_optimal",

        "balanced_joint_percentile",
    ]


    dataframe = dataframe.merge(

        eligible[
            metric_columns
        ],

        on="seqlet_index",

        how="left",

        validate="one_to_one",
    )


    # ========================================================
    # Recreate eligible after merge
    # ========================================================

    eligible = dataframe.loc[
        dataframe[
            "main_figure_eligible"
        ]
        ==
        1
    ].copy()


    # ========================================================
    # Pareto table
    # ========================================================

    pareto = eligible.loc[
        eligible[
            "Pareto_optimal"
        ]
        ==
        1
    ].copy()


    pareto = pareto.sort_values(

        [
            "balanced_joint_percentile",
            "ic_weighted_pwm_probability",
            "positive_DeepSHAP_mass",
        ],

        ascending=[
            False,
            False,
            False,
        ],
    )


    # ========================================================
    # Save tables
    # ========================================================

    dataframe.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "all_real_seqlet_motif_similarity.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    eligible.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "eligible_real_seqlet_motif_similarity.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    pareto.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "Pareto_optimal_candidates.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    # --------------------------------------------------------
    # Top 20 by motif similarity
    # --------------------------------------------------------

    top_pwm = eligible.sort_values(

        [
            "ic_weighted_pwm_probability",
            "positive_DeepSHAP_mass",
        ],

        ascending=[
            False,
            False,
        ],
    ).head(
        20
    )


    top_pwm.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "top20_by_PWM_similarity.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    # --------------------------------------------------------
    # Top 20 by DeepSHAP
    # --------------------------------------------------------

    top_shap = eligible.sort_values(

        [
            "positive_DeepSHAP_mass",
            "ic_weighted_pwm_probability",
        ],

        ascending=[
            False,
            False,
        ],
    ).head(
        20
    )


    top_shap.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "top20_by_DeepSHAP.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    # --------------------------------------------------------
    # Top 30 balanced candidates
    # --------------------------------------------------------

    balanced = eligible.sort_values(

        [
            "balanced_joint_percentile",
            "ic_weighted_pwm_probability",
            "positive_DeepSHAP_mass",
        ],

        ascending=[
            False,
            False,
            False,
        ],
    ).head(
        30
    )


    balanced.to_csv(

        OUTDIR
        /
        (
            f"{label}_"
            "top30_balanced_candidates.tsv"
        ),

        sep="\t",

        index=False,

        float_format="%.10g",
    )


    # ========================================================
    # Console summary
    # ========================================================

    print()
    print(
        "Eligible candidates:",
        len(
            eligible
        ),
        "/",
        len(
            dataframe
        )
    )


    print(
        "Pareto-optimal candidates:",
        len(
            pareto
        )
    )


    print()
    print(
        "Previous exemplar:"
    )


    previous = dataframe.loc[
        dataframe[
            "previous_main_figure_exemplar"
        ]
        ==
        1
    ]


    if previous.empty:

        print(
            "  not found"
        )

    else:

        for _, row in previous.iterrows():

            print(
                "  window:",
                row[
                    "window_id"
                ]
            )

            print(
                "  seqlet:",
                f"{int(row['seqlet_start_1based'])}-"
                f"{int(row['seqlet_end_1based_inclusive'])}"
            )

            print(
                "  oriented sequence:",
                row[
                    "TFMoDISco_oriented_sequence"
                ]
            )

            print(
                "  PWM similarity:",
                f"{row['ic_weighted_pwm_probability']:.6f}"
            )

            print(
                "  weighted identity:",
                f"{row['ic_weighted_consensus_identity']:.6f}"
            )

            print(
                "  positive DeepSHAP:",
                f"{row['positive_DeepSHAP_mass']:.6f}"
            )

            print(
                "  consensus:",
                f"{row['cnn_consensus_percentile']:.6f}"
            )

            print(
                "  seed123:",
                f"{row['seed123_probability']:.6f}"
            )


            if pd.notna(
                row[
                    "PWM_similarity_rank"
                ]
            ):

                print(
                    "  PWM rank:",
                    int(
                        row[
                            "PWM_similarity_rank"
                        ]
                    )
                )


            if pd.notna(
                row[
                    "DeepSHAP_rank"
                ]
            ):

                print(
                    "  DeepSHAP rank:",
                    int(
                        row[
                            "DeepSHAP_rank"
                        ]
                    )
                )


    print()
    print(
        "Top Pareto candidates:"
    )


    print(

        pareto[
            [
                "window_id",
                "seqlet_start_1based",
                "seqlet_end_1based_inclusive",
                "is_revcomp",
                "alnmt",
                "TFMoDISco_oriented_sequence",
                "ic_weighted_pwm_probability",
                "ic_weighted_consensus_identity",
                "positive_DeepSHAP_mass",
                "cnn_consensus_percentile",
                "seed123_probability",
                "PWM_similarity_rank",
                "DeepSHAP_rank",
                "balanced_joint_percentile",
            ]
        ]

        .head(
            15
        )

        .to_string(
            index=False
        )
    )


    return (
        dataframe,
        pareto,
    )


# ============================================================
# Main
# ============================================================

def main():

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    print()
    print("=" * 96)

    print(
        "FIG2G P1/P6 MOTIF REPRESENTATIVENESS AUDIT"
    )

    print("=" * 96)


    print()
    print(
        "H5:"
    )

    print(
        H5_FILE
    )


    print()
    print(
        "DeepSHAP NPZ:"
    )

    print(
        SHAP_NPZ
    )


    # ========================================================
    # File guards
    # ========================================================

    if not H5_FILE.exists():

        raise FileNotFoundError(
            H5_FILE
        )


    if not SHAP_NPZ.exists():

        raise FileNotFoundError(
            SHAP_NPZ
        )


    # ========================================================
    # Load formal DeepSHAP NPZ
    # ========================================================

    npz = np.load(
        SHAP_NPZ,
        allow_pickle=False,
    )


    required_npz = [

        "window_ids",

        "region_ids",

        "consensus_percentiles",

        "ensemble_probs",

        "representative_seed_probs",

        "sequences",

        "onehot",

        "shap",
    ]


    missing_npz = [

        key

        for key in required_npz

        if key not in npz.files
    ]


    if missing_npz:

        raise RuntimeError(
            "Missing required NPZ keys:\n"
            +
            "\n".join(
                missing_npz
            )
        )


    window_ids = np.asarray(
        [
            decode_value(
                x
            )

            for x in npz[
                "window_ids"
            ]
        ]
    )


    region_ids = np.asarray(
        [
            decode_value(
                x
            )

            for x in npz[
                "region_ids"
            ]
        ]
    )


    sequences = np.asarray(
        [
            decode_value(
                x
            )

            for x in npz[
                "sequences"
            ]
        ]
    )


    consensus_scores = np.asarray(
        npz[
            "consensus_percentiles"
        ],
        dtype=np.float64,
    )


    ensemble_probs = np.asarray(
        npz[
            "ensemble_probs"
        ],
        dtype=np.float64,
    )


    seed123_probs = np.asarray(
        npz[
            "representative_seed_probs"
        ],
        dtype=np.float64,
    )


    onehot = np.asarray(
        npz[
            "onehot"
        ],
        dtype=np.float64,
    )


    shap = np.asarray(
        npz[
            "shap"
        ],
        dtype=np.float64,
    )


    n_examples = len(
        window_ids
    )


    print()
    print(
        "Canonical examples:",
        n_examples
    )


    print(
        "One-hot shape:",
        onehot.shape
    )


    print(
        "SHAP shape:",
        shap.shape
    )


    if (
        onehot.shape
        !=
        (
            n_examples,
            4,
            500,
        )
    ):

        raise RuntimeError(
            "Unexpected one-hot shape: "
            f"{onehot.shape}"
        )


    if (
        shap.shape
        !=
        onehot.shape
    ):

        raise RuntimeError(
            "SHAP and one-hot arrays "
            "have different shapes."
        )


    if (
        len(
            sequences
        )
        !=
        n_examples
    ):

        raise RuntimeError(
            "Sequence count does not "
            "match example count."
        )


    # ========================================================
    # Actual contribution of observed nucleotide
    # ========================================================

    actual_contribution = (
        shap
        *
        onehot
    )


    observed_attribution = np.sum(
        actual_contribution,
        axis=1,
    )


    print(
        "Observed attribution shape:",
        observed_attribution.shape
    )


    # ========================================================
    # Process both formal patterns
    # ========================================================

    all_tables = []

    all_pareto = []


    with h5py.File(
        H5_FILE,
        "r",
    ) as h5:

        for (
            pattern_name,
            pattern_info,
        ) in PATTERNS.items():

            dataframe, pareto = process_pattern(

                h5=h5,

                pattern_name=
                    pattern_name,

                pattern_info=
                    pattern_info,

                window_ids=
                    window_ids,

                region_ids=
                    region_ids,

                sequences=
                    sequences,

                consensus_scores=
                    consensus_scores,

                ensemble_probs=
                    ensemble_probs,

                seed123_probs=
                    seed123_probs,

                observed_attribution=
                    observed_attribution,
            )


            all_tables.append(
                dataframe
            )


            if not pareto.empty:

                all_pareto.append(
                    pareto
                )


    # ========================================================
    # Combined master table
    # ========================================================

    master = pd.concat(
        all_tables,
        axis=0,
        ignore_index=True,
    )


    master_out = (
        OUTDIR
        /
        "P1_P6_complete_motif_representativeness_audit.tsv"
    )


    master.to_csv(
        master_out,
        sep="\t",
        index=False,
        float_format="%.10g",
    )


    # ========================================================
    # Combined Pareto table + FASTA
    # ========================================================

    if not all_pareto:

        raise RuntimeError(
            "No Pareto candidates were produced."
        )


    combined_pareto = pd.concat(
        all_pareto,
        axis=0,
        ignore_index=True,
    )


    combined_pareto_out = (
        OUTDIR
        /
        "P1_P6_combined_Pareto_optimal_candidates.tsv"
    )


    combined_pareto.to_csv(
        combined_pareto_out,
        sep="\t",
        index=False,
        float_format="%.10g",
    )


    fasta_out = (
        OUTDIR
        /
        "P1_P6_Pareto_optimal_candidates.fa"
    )


    with open(
        fasta_out,
        "w",
        encoding="utf-8",
    ) as handle:

        for _, row in combined_pareto.iterrows():

            header = (
                ">"
                +
                str(
                    row[
                        "pattern_label"
                    ]
                )
                +
                "|"
                +
                str(
                    row[
                        "window_id"
                    ]
                )
                +
                "|seqlet="
                +
                str(
                    int(
                        row[
                            "seqlet_start_1based"
                        ]
                    )
                )
                +
                "-"
                +
                str(
                    int(
                        row[
                            "seqlet_end_1based_inclusive"
                        ]
                    )
                )
                +
                "|PWMrank="
                +
                str(
                    int(
                        row[
                            "PWM_similarity_rank"
                        ]
                    )
                )
                +
                "|SHAPrank="
                +
                str(
                    int(
                        row[
                            "DeepSHAP_rank"
                        ]
                    )
                )
            )


            handle.write(
                header
                +
                "\n"
            )


            handle.write(
                str(
                    row[
                        "TFMoDISco_oriented_sequence"
                    ]
                )
                +
                "\n"
            )


    # ========================================================
    # Final console summary
    # ========================================================

    print()
    print("=" * 96)

    print(
        "MOTIF REPRESENTATIVENESS AUDIT COMPLETE"
    )

    print("=" * 96)


    print()
    print(
        "Master table:"
    )

    print(
        master_out
    )


    print()
    print(
        "Combined Pareto table:"
    )

    print(
        combined_pareto_out
    )


    print()
    print(
        "Pareto FASTA:"
    )

    print(
        fasta_out
    )


    print()
    print(
        "Output directory:"
    )

    print(
        OUTDIR
    )


    print("=" * 96)


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":

    main()
