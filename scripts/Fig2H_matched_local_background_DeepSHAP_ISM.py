#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig.2h matched local background analysis
========================================

Purpose
-------
Construct a matched local background for the 2,659 formal positive
TF-MoDISco seqlets used in Fig.2h.

For every positive 35-bp seqlet:

1. stay within the SAME canonical 500-bp window;
2. enumerate all 35-bp candidate segments;
3. exclude every candidate overlapping ANY of the 2,659 formal
   positive P0-P10 seqlets in that window;
4. preferentially match GC content;
5. use genomic/window position only as a very small tie-breaker;
6. use unique candidate starts within a window whenever possible.

For matched background segments:

- DeepSHAP_sum is extracted directly from the already-computed formal
  seed123 DeepSHAP NPZ;
- saturation ISM is calculated using the correct LOCO seed123 model;
- ISM_sensitivity = mean(abs(mutant_logit - WT_logit)).

IMPORTANT
---------
This is a matched LOCAL BACKGROUND, not a biological negative class.

DeepSHAP differences between TF-MoDISco seqlets and this background
are expected to some degree because seqlets were identified using
attribution information.

The more informative complementary validation is whether positive
seqlets also show greater saturation-ISM sensitivity than their
matched local background.

Outputs
-------
Fig2H_matched_background_2659.tsv
Fig2H_background_matching_summary.tsv
Fig2H_background_LOCO_prediction_audit.tsv
Fig2H_positive_vs_background_paired_tests.tsv
Fig2H_positive_plus_matched_background.tsv
"""

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon


# ============================================================
# Constants
# ============================================================

REPRESENTATIVE_MODEL_SEED = 123

SEQUENCE_LENGTH = 500
SEGMENT_LENGTH = 35

FINAL_POOL_KERNEL = 31

BATCH_SIZE = 4096
MUTATION_BUFFER_TARGET = 8192

MATCH_RANDOM_SEED = 20260915

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


PATTERNS = [
    f"P{i}"
    for i in range(11)
]


PATTERN_ANNOTATION = {
    "P0":  "CAMTA/bHLH-like",
    "P1":  "ERF-like",
    "P2":  "ERF-like",
    "P3":  "DOF/BPC-like",
    "P4":  "Unresolved",
    "P5":  "ERF-like",
    "P6":  "DOF/CDF-like",
    "P7":  "ERF-like/GC-rich",
    "P8":  "ERF-like/GC-rich",
    "P9":  "bZIP-like",
    "P10": "Unresolved",
}


EXPECTED_SUPPORT = {
    "P0": 494,
    "P1": 441,
    "P2": 413,
    "P3": 234,
    "P4": 231,
    "P5": 206,
    "P6": 112,
    "P7": 131,
    "P8": 100,
    "P9": 164,
    "P10": 133,
}


# ============================================================
# Paths
# ============================================================

BASE = Path(
    "results/deep_learning_sequence_grammar/"
    "Fig2_10seed_consensus_interpretation"
)


POSITIVE_FILE = (
    BASE
    / "26_Fig2H_all_seqlets_DeepSHAP_ISM"
    / "Fig2H_all2659_seqlets_DeepSHAP_ISM.tsv"
)


NPZ_FILE = (
    BASE
    / "08_canonical_seed123_DeepSHAP"
    / "formal_SHAP"
    / "channel_level_SHAP_seed123_canonical_windows.npz"
)


MODEL_ROOT = Path(
    "results/"
    "dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
)


OUTDIR = (
    BASE
    / "31_Fig2H_matched_local_background"
)


OUTDIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CNN
#
# Exactly the same fixed-500-bp explanation-model architecture
# used in the formal Fig.2 DeepSHAP / ISM workflow.
# ============================================================

class BinaryCNN(
    nn.Module
):

    def __init__(
        self
    ):

        super().__init__()


        self.conv = nn.Sequential(

            nn.Conv1d(
                4,
                128,
                kernel_size=15,
                padding=7,
            ),

            nn.BatchNorm1d(
                128
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                4
            ),


            nn.Conv1d(
                128,
                128,
                kernel_size=9,
                padding=4,
            ),

            nn.BatchNorm1d(
                128
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                4
            ),


            nn.Conv1d(
                128,
                256,
                kernel_size=7,
                padding=3,
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(),

            nn.MaxPool1d(
                kernel_size=FINAL_POOL_KERNEL
            ),
        )


        self.fc = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.30
            ),

            nn.Linear(
                128,
                1
            ),
        )


    def forward(
        self,
        x
    ):

        x = self.conv(
            x
        )

        x = self.fc(
            x
        )

        return x.squeeze(
            -1
        )


# ============================================================
# Model helpers
# ============================================================

def get_model_file(
    fold
):

    model_file = (
        MODEL_ROOT
        / str(
            fold
        )
        / f"seed_{REPRESENTATIVE_MODEL_SEED}"
        / "best_model.pt"
    )


    if not model_file.exists():

        raise FileNotFoundError(
            model_file
        )


    return model_file


def load_model(
    fold
):

    model_file = get_model_file(
        fold
    )


    model = BinaryCNN()


    state = torch.load(
        model_file,
        map_location=DEVICE,
    )


    if (
        isinstance(
            state,
            dict
        )
        and
        "model_state_dict"
        in state
    ):

        state = state[
            "model_state_dict"
        ]


    elif (
        isinstance(
            state,
            dict
        )
        and
        "state_dict"
        in state
    ):

        state = state[
            "state_dict"
        ]


    new_state = {}


    for key, value in state.items():

        new_key = key


        if new_key.startswith(
            "module."
        ):

            new_key = new_key.replace(
                "module.",
                "",
                1
            )


        if new_key.startswith(
            "model."
        ):

            new_key = new_key.replace(
                "model.",
                "",
                1
            )


        new_state[
            new_key
        ] = value


    model.load_state_dict(
        new_state,
        strict=True
    )


    model.to(
        DEVICE
    )


    model.eval()


    return model, model_file


def predict_logits(
    model,
    x_np,
    batch_size=BATCH_SIZE,
):

    x_np = np.asarray(
        x_np,
        dtype=np.float32
    )


    outputs = []


    with torch.no_grad():

        for start in range(
            0,
            len(
                x_np
            ),
            batch_size
        ):

            end = min(
                start
                +
                batch_size,
                len(
                    x_np
                )
            )


            x = torch.from_numpy(
                x_np[
                    start:end
                ]
            ).to(
                DEVICE
            )


            y = model(
                x
            )


            outputs.append(
                y.detach()
                .cpu()
                .numpy()
                .astype(
                    np.float64
                )
            )


    return np.concatenate(
        outputs
    )


# ============================================================
# General helpers
# ============================================================

def decode_string(
    x
):

    if isinstance(
        x,
        (
            bytes,
            np.bytes_,
        )
    ):

        return x.decode(
            "utf-8"
        )


    return str(
        x
    )


def bh_fdr(
    pvalues
):

    pvalues = np.asarray(
        pvalues,
        dtype=float
    )


    result = np.full(
        len(
            pvalues
        ),
        np.nan,
        dtype=float
    )


    finite = np.isfinite(
        pvalues
    )


    indices = np.where(
        finite
    )[0]


    if len(
        indices
    ) == 0:

        return result


    p = pvalues[
        indices
    ]


    order = np.argsort(
        p
    )


    ranked = p[
        order
    ]


    m = len(
        ranked
    )


    adjusted = (
        ranked
        *
        m
        /
        np.arange(
            1,
            m + 1
        )
    )


    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[
        ::-1
    ]


    adjusted = np.minimum(
        adjusted,
        1.0
    )


    temp = np.empty_like(
        adjusted
    )


    temp[
        order
    ] = adjusted


    result[
        indices
    ] = temp


    return result


def interval_gc_fraction(
    onehot_window,
    start,
    end,
):

    length = (
        end
        -
        start
    )


    if length <= 0:

        raise RuntimeError(
            "Invalid interval length."
        )


    gc_signal = np.sum(
        onehot_window[
            1:3,
            start:end
        ]
    )


    return float(
        gc_signal
        /
        length
    )


def intervals_overlap(
    start1,
    end1,
    start2,
    end2,
):

    return (
        start1
        <
        end2
        and
        start2
        <
        end1
    )


# ============================================================
# Read positive seqlet table
# ============================================================

print()
print(
    "=" * 110
)

print(
    "FIG2H | MATCHED LOCAL BACKGROUND"
)

print(
    "=" * 110
)


if not POSITIVE_FILE.exists():

    raise FileNotFoundError(
        POSITIVE_FILE
    )


positive = pd.read_csv(
    POSITIVE_FILE,
    sep="\t"
)


required_positive_columns = [

    "seqlet_global_id",

    "pattern_label",
    "annotation",

    "example_idx",

    "window_id",
    "region_id",

    "fold",

    "seqlet_start",
    "seqlet_end",
    "seqlet_length",

    "DeepSHAP_sum",

    "ISM_mean_abs_delta_logit",
]


missing = [

    column

    for column
    in required_positive_columns

    if column not in positive.columns
]


if missing:

    raise RuntimeError(
        "Positive seqlet table missing columns:\n"
        +
        "\n".join(
            missing
        )
    )


if len(
    positive
) != 2659:

    raise RuntimeError(
        f"Expected 2659 positive seqlets, "
        f"found {len(positive)}"
    )


positive[
    "example_idx"
] = positive[
    "example_idx"
].astype(
    int
)


positive[
    "seqlet_start"
] = positive[
    "seqlet_start"
].astype(
    int
)


positive[
    "seqlet_end"
] = positive[
    "seqlet_end"
].astype(
    int
)


positive[
    "seqlet_length"
] = positive[
    "seqlet_length"
].astype(
    int
)


positive[
    "fold"
] = positive[
    "fold"
].astype(
    str
)


if not np.all(
    positive[
        "seqlet_length"
    ]
    ==
    SEGMENT_LENGTH
):

    raise RuntimeError(
        "Not all formal seqlets are 35 bp."
    )


observed_support = (
    positive
    .groupby(
        "pattern_label"
    )
    .size()
)


for pattern in PATTERNS:

    observed = int(
        observed_support.get(
            pattern,
            0
        )
    )


    if observed != EXPECTED_SUPPORT[
        pattern
    ]:

        raise RuntimeError(
            f"{pattern}: expected "
            f"{EXPECTED_SUPPORT[pattern]}, "
            f"found {observed}"
        )


print()
print(
    "Positive seqlets:",
    len(
        positive
    )
)


print()
print(
    observed_support
)


# ============================================================
# Read formal DeepSHAP NPZ
# ============================================================

npz = np.load(
    NPZ_FILE,
    allow_pickle=True
)


window_ids = np.array(
    [
        decode_string(
            x
        )

        for x
        in npz[
            "window_ids"
        ]
    ]
)


region_ids = np.array(
    [
        decode_string(
            x
        )

        for x
        in npz[
            "region_ids"
        ]
    ]
)


onehot = np.asarray(
    npz[
        "onehot"
    ],
    dtype=np.float32
)


shap = np.asarray(
    npz[
        "shap"
    ],
    dtype=np.float32
)


stored_seed123_probs = np.asarray(
    npz[
        "stored_seed123_probs"
    ],
    dtype=np.float64
)


if onehot.shape != (
    EXPECTED_POSITIVE_REGIONS,
    4,
    500
):

    raise RuntimeError(
        f"Unexpected onehot shape: "
        f"{onehot.shape}"
    )


if shap.shape != onehot.shape:

    raise RuntimeError(
        "SHAP shape != onehot shape."
    )


# ============================================================
# Audit positive table against NPZ
# ============================================================

for _, row in positive.iterrows():

    example_idx = int(
        row[
            "example_idx"
        ]
    )


    if not (
        0
        <=
        example_idx
        <
        EXPECTED_POSITIVE_REGIONS
    ):

        raise RuntimeError(
            "Invalid example_idx in positive table."
        )


    if str(
        row[
            "window_id"
        ]
    ) != window_ids[
        example_idx
    ]:

        raise RuntimeError(
            "Positive table window_id != NPZ window_id."
        )


    if str(
        row[
            "region_id"
        ]
    ) != region_ids[
        example_idx
    ]:

        raise RuntimeError(
            "Positive table region_id != NPZ region_id."
        )


# ============================================================
# Positive-seqlet GC content
# ============================================================

positive_gc = []


for _, row in positive.iterrows():

    example_idx = int(
        row[
            "example_idx"
        ]
    )


    start = int(
        row[
            "seqlet_start"
        ]
    )


    end = int(
        row[
            "seqlet_end"
        ]
    )


    positive_gc.append(
        interval_gc_fraction(
            onehot[
                example_idx
            ],
            start,
            end,
        )
    )


positive[
    "positive_GC_fraction"
] = positive_gc


# ============================================================
# Match one local background segment to every positive seqlet
# ============================================================

rng = np.random.default_rng(
    MATCH_RANDOM_SEED
)


background_rows = []


unique_window_count = positive[
    "example_idx"
].nunique()


print()
print(
    "=" * 110
)

print(
    "MATCHING LOCAL BACKGROUND SEGMENTS"
)

print(
    "=" * 110
)

print(
    "Unique windows containing formal positive seqlets:",
    unique_window_count
)


window_counter = 0


for example_idx, group in positive.groupby(
    "example_idx",
    sort=True
):

    window_counter += 1


    group = (
        group
        .sort_values(
            "seqlet_global_id"
        )
        .reset_index(
            drop=True
        )
    )


    example_idx = int(
        example_idx
    )


    reference = onehot[
        example_idx
    ]


    # --------------------------------------------------------
    # Mark every base covered by any formal positive P0-P10
    # seqlet in this canonical window.
    # --------------------------------------------------------

    occupied = np.zeros(
        SEQUENCE_LENGTH,
        dtype=bool
    )


    for _, row in group.iterrows():

        start = int(
            row[
                "seqlet_start"
            ]
        )


        end = int(
            row[
                "seqlet_end"
            ]
        )


        occupied[
            start:end
        ] = True


    # --------------------------------------------------------
    # Enumerate every eligible 35-bp local background segment.
    #
    # A candidate is eligible only if it has ZERO overlap with
    # any positive seqlet in this window.
    # --------------------------------------------------------

    candidate_starts = []


    for start in range(
        0,
        SEQUENCE_LENGTH
        -
        SEGMENT_LENGTH
        +
        1
    ):

        end = (
            start
            +
            SEGMENT_LENGTH
        )


        if np.any(
            occupied[
                start:end
            ]
        ):

            continue


        candidate_starts.append(
            start
        )


    candidate_starts = np.asarray(
        candidate_starts,
        dtype=int
    )


    if len(
        candidate_starts
    ) == 0:

        raise RuntimeError(
            f"No eligible 35-bp local background "
            f"segments for example_idx={example_idx}, "
            f"window={window_ids[example_idx]}"
        )


    candidate_gc = np.asarray(
        [
            interval_gc_fraction(
                reference,
                int(
                    start
                ),
                int(
                    start
                )
                +
                SEGMENT_LENGTH,
            )

            for start
            in candidate_starts
        ],
        dtype=float
    )


    positive_gc_window = group[
        "positive_GC_fraction"
    ].to_numpy(
        dtype=float
    )


    positive_centers = (
        group[
            "seqlet_start"
        ].to_numpy(
            dtype=float
        )
        +
        group[
            "seqlet_end"
        ].to_numpy(
            dtype=float
        )
    ) / 2.0


    candidate_centers = (
        candidate_starts.astype(
            float
        )
        +
        SEGMENT_LENGTH / 2.0
    )


    # --------------------------------------------------------
    # Matching cost
    #
    # Primary term:
    #   absolute GC difference.
    #
    # Secondary tiny term:
    #   position distance within same window.
    #
    # This position term is ~1e-4 maximum and therefore only
    # acts as a tie-breaker compared with 35-bp GC increments.
    # --------------------------------------------------------

    gc_cost = np.abs(
        positive_gc_window[
            :,
            None
        ]
        -
        candidate_gc[
            None,
            :
        ]
    )


    position_cost = (
        np.abs(
            positive_centers[
                :,
                None
            ]
            -
            candidate_centers[
                None,
                :
            ]
        )
        /
        SEQUENCE_LENGTH
    )


    tiny_random_jitter = rng.random(
        gc_cost.shape
    ) * 1e-10


    cost = (
        gc_cost
        +
        1e-4
        *
        position_cost
        +
        tiny_random_jitter
    )


    # --------------------------------------------------------
    # Optimal assignment with unique candidate start positions.
    # --------------------------------------------------------

    assigned_rows, assigned_cols = linear_sum_assignment(
        cost
    )


    assignment = {}


    for row_i, col_i in zip(
        assigned_rows,
        assigned_cols
    ):

        assignment[
            int(
                row_i
            )
        ] = (
            int(
                col_i
            ),
            "unique_optimal"
        )


    # --------------------------------------------------------
    # Extremely unlikely fallback:
    #
    # If this window contains more positive seqlets than unique
    # eligible background starts, assign the remaining seqlets
    # their best GC-matched candidate allowing start reuse.
    #
    # Every reuse is explicitly flagged in the audit table.
    # --------------------------------------------------------

    if len(
        assignment
    ) < len(
        group
    ):

        for row_i in range(
            len(
                group
            )
        ):

            if row_i in assignment:

                continue


            col_i = int(
                np.argmin(
                    cost[
                        row_i
                    ]
                )
            )


            assignment[
                row_i
            ] = (
                col_i,
                "fallback_reuse"
            )


    # --------------------------------------------------------
    # Emit matched rows
    # --------------------------------------------------------

    used_background_starts = []


    for row_i in range(
        len(
            group
        )
    ):

        positive_row = group.iloc[
            row_i
        ]


        candidate_col, assignment_mode = assignment[
            row_i
        ]


        background_start = int(
            candidate_starts[
                candidate_col
            ]
        )


        background_end = (
            background_start
            +
            SEGMENT_LENGTH
        )


        background_gc = float(
            candidate_gc[
                candidate_col
            ]
        )


        # Absolute safety check against every formal positive
        # interval in this window.
        for _, other_positive in group.iterrows():

            if intervals_overlap(
                background_start,
                background_end,
                int(
                    other_positive[
                        "seqlet_start"
                    ]
                ),
                int(
                    other_positive[
                        "seqlet_end"
                    ]
                ),
            ):

                raise RuntimeError(
                    "Matched background overlaps a positive seqlet."
                )


        start_reused = int(
            background_start
            in
            used_background_starts
        )


        used_background_starts.append(
            background_start
        )


        background_rows.append(
            {
                "background_global_id":
                    len(
                        background_rows
                    ),

                "matched_seqlet_global_id":
                    int(
                        positive_row[
                            "seqlet_global_id"
                        ]
                    ),

                "matched_pattern_label":
                    str(
                        positive_row[
                            "pattern_label"
                        ]
                    ),

                "matched_annotation":
                    str(
                        positive_row[
                            "annotation"
                        ]
                    ),

                "example_idx":
                    example_idx,

                "window_id":
                    str(
                        positive_row[
                            "window_id"
                        ]
                    ),

                "region_id":
                    str(
                        positive_row[
                            "region_id"
                        ]
                    ),

                "fold":
                    str(
                        positive_row[
                            "fold"
                        ]
                    ),

                "positive_start":
                    int(
                        positive_row[
                            "seqlet_start"
                        ]
                    ),

                "positive_end":
                    int(
                        positive_row[
                            "seqlet_end"
                        ]
                    ),

                "background_start":
                    background_start,

                "background_end":
                    background_end,

                "segment_length":
                    SEGMENT_LENGTH,

                "positive_GC_fraction":
                    float(
                        positive_row[
                            "positive_GC_fraction"
                        ]
                    ),

                "background_GC_fraction":
                    background_gc,

                "abs_GC_difference":
                    abs(
                        background_gc
                        -
                        float(
                            positive_row[
                                "positive_GC_fraction"
                            ]
                        )
                    ),

                "center_distance_bp":
                    abs(
                        (
                            background_start
                            +
                            background_end
                        )
                        /
                        2.0
                        -
                        (
                            int(
                                positive_row[
                                    "seqlet_start"
                                ]
                            )
                            +
                            int(
                                positive_row[
                                    "seqlet_end"
                                ]
                            )
                        )
                        /
                        2.0
                    ),

                "eligible_candidate_n_in_window":
                    len(
                        candidate_starts
                    ),

                "assignment_mode":
                    assignment_mode,

                "background_start_reused":
                    start_reused,
            }
        )


    if (
        window_counter % 250 == 0
        or
        window_counter
        ==
        unique_window_count
    ):

        print(
            f"Matched windows: "
            f"{window_counter}/"
            f"{unique_window_count}"
        )


background = pd.DataFrame(
    background_rows
)


if len(
    background
) != 2659:

    raise RuntimeError(
        f"Expected 2659 matched backgrounds, "
        f"found {len(background)}"
    )


# ============================================================
# Matching audit
# ============================================================

reuse_n = int(
    np.sum(
        background[
            "background_start_reused"
        ]
    )
)


fallback_n = int(
    np.sum(
        background[
            "assignment_mode"
        ]
        ==
        "fallback_reuse"
    )
)


print()
print(
    "Matched background segments:",
    len(
        background
    )
)

print(
    "Fallback reused assignments:",
    fallback_n
)

print(
    "Repeated background starts within window:",
    reuse_n
)

print(
    "Median absolute GC difference:",
    np.median(
        background[
            "abs_GC_difference"
        ]
    )
)

print(
    "Mean absolute GC difference:",
    np.mean(
        background[
            "abs_GC_difference"
        ]
    )
)

print(
    "Max absolute GC difference:",
    np.max(
        background[
            "abs_GC_difference"
        ]
    )
)

print(
    "Exact GC-match fraction:",
    np.mean(
        np.isclose(
            background[
                "abs_GC_difference"
            ],
            0.0,
            atol=1e-12
        )
    )
)


# ============================================================
# Extract DeepSHAP contribution for matched background
# ============================================================

actual_shap = (
    shap
    *
    onehot
)


background_deep_sum = []


for _, row in background.iterrows():

    example_idx = int(
        row[
            "example_idx"
        ]
    )


    start = int(
        row[
            "background_start"
        ]
    )


    end = int(
        row[
            "background_end"
        ]
    )


    local = actual_shap[
        example_idx,
        :,
        start:end
    ]


    background_deep_sum.append(
        float(
            np.sum(
                local
            )
        )
    )


background[
    "DeepSHAP_sum"
] = background_deep_sum


# ============================================================
# Prepare ISM output columns
# ============================================================

for column in [

    "WT_logit",
    "WT_prob",

    "n_ISM_mutations",

    "ISM_mean_delta_logit",
    "ISM_median_delta_logit",

    "ISM_min_delta_logit",
    "ISM_max_delta_logit",

    "ISM_mean_abs_delta_logit",

    "ISM_frac_delta_negative",

    "ISM_effect",

]:

    background[
        column
    ] = np.nan


# ============================================================
# Run matched-background saturation ISM fold-by-fold
# ============================================================

print()
print(
    "=" * 110
)

print(
    "RUNNING MATCHED-BACKGROUND SATURATION ISM"
)

print(
    "=" * 110
)


unique_folds = sorted(
    background[
        "fold"
    ].astype(
        str
    ).unique()
)


prediction_audit_rows = []


for fold_i, fold in enumerate(
    unique_folds,
    start=1
):

    model, model_file = load_model(
        fold
    )


    fold_background_indices = background.index[
        background[
            "fold"
        ].astype(
            str
        )
        ==
        str(
            fold
        )
    ].tolist()


    fold_example_indices = np.array(
        sorted(
            background.loc[
                fold_background_indices,
                "example_idx"
            ]
            .astype(
                int
            )
            .unique()
        ),
        dtype=int
    )


    # --------------------------------------------------------
    # Reproduce WT predictions for all unique matched windows
    # in this fold.
    # --------------------------------------------------------

    wt_logits = predict_logits(
        model,
        onehot[
            fold_example_indices
        ]
    )


    wt_probs = (
        1.0
        /
        (
            1.0
            +
            np.exp(
                -wt_logits
            )
        )
    )


    stored_probs = stored_seed123_probs[
        fold_example_indices
    ]


    abs_diff = np.abs(
        wt_probs
        -
        stored_probs
    )


    prediction_audit_rows.append(
        {
            "fold":
                fold,

            "model_file":
                str(
                    model_file
                ),

            "n_background_segments":
                len(
                    fold_background_indices
                ),

            "n_unique_windows":
                len(
                    fold_example_indices
                ),

            "median_abs_prob_diff":
                float(
                    np.median(
                        abs_diff
                    )
                ),

            "mean_abs_prob_diff":
                float(
                    np.mean(
                        abs_diff
                    )
                ),

            "max_abs_prob_diff":
                float(
                    np.max(
                        abs_diff
                    )
                ),
        }
    )


    print()
    print(
        f"[Fold {fold_i}/{len(unique_folds)}] "
        f"{fold}"
    )

    print(
        "Model:",
        model_file
    )

    print(
        "Background segments:",
        len(
            fold_background_indices
        )
    )

    print(
        "Unique windows:",
        len(
            fold_example_indices
        )
    )

    print(
        "median abs WT prob diff:",
        f"{np.median(abs_diff):.3e}"
    )

    print(
        "max abs WT prob diff:",
        f"{np.max(abs_diff):.3e}"
    )


    if np.max(
        abs_diff
    ) > 1e-4:

        raise RuntimeError(
            f"{fold} failed seed123 prediction reproduction."
        )


    wt_logit_by_example = {
        int(
            example_idx
        ):
        float(
            logit
        )

        for example_idx, logit
        in zip(
            fold_example_indices,
            wt_logits
        )
    }


    wt_prob_by_example = {
        int(
            example_idx
        ):
        float(
            prob
        )

        for example_idx, prob
        in zip(
            fold_example_indices,
            wt_probs
        )
    }


    # --------------------------------------------------------
    # Mutation batching
    # --------------------------------------------------------

    buffer_arrays = []
    buffer_meta = []
    buffer_n = 0


    def process_buffer(
        arrays,
        meta,
    ):

        if len(
            arrays
        ) == 0:

            return


        combined = np.concatenate(
            arrays,
            axis=0
        )


        mutant_logits = predict_logits(
            model,
            combined
        )


        cursor = 0


        for background_index, n_mut in meta:

            values = mutant_logits[
                cursor:
                cursor + n_mut
            ]


            row = background.loc[
                background_index
            ]


            example_idx = int(
                row[
                    "example_idx"
                ]
            )


            wt_logit = wt_logit_by_example[
                example_idx
            ]


            wt_prob = wt_prob_by_example[
                example_idx
            ]


            delta = (
                values
                -
                wt_logit
            )


            background.loc[
                background_index,
                "WT_logit"
            ] = wt_logit


            background.loc[
                background_index,
                "WT_prob"
            ] = wt_prob


            background.loc[
                background_index,
                "n_ISM_mutations"
            ] = len(
                delta
            )


            background.loc[
                background_index,
                "ISM_mean_delta_logit"
            ] = float(
                np.mean(
                    delta
                )
            )


            background.loc[
                background_index,
                "ISM_median_delta_logit"
            ] = float(
                np.median(
                    delta
                )
            )


            background.loc[
                background_index,
                "ISM_min_delta_logit"
            ] = float(
                np.min(
                    delta
                )
            )


            background.loc[
                background_index,
                "ISM_max_delta_logit"
            ] = float(
                np.max(
                    delta
                )
            )


            background.loc[
                background_index,
                "ISM_mean_abs_delta_logit"
            ] = float(
                np.mean(
                    np.abs(
                        delta
                    )
                )
            )


            background.loc[
                background_index,
                "ISM_frac_delta_negative"
            ] = float(
                np.mean(
                    delta
                    <
                    0
                )
            )


            background.loc[
                background_index,
                "ISM_effect"
            ] = -float(
                np.mean(
                    delta
                )
            )


            cursor += n_mut


        if cursor != len(
            mutant_logits
        ):

            raise RuntimeError(
                "Background ISM mutation indexing mismatch."
            )


    processed = 0


    for background_index in fold_background_indices:

        row = background.loc[
            background_index
        ]


        example_idx = int(
            row[
                "example_idx"
            ]
        )


        start = int(
            row[
                "background_start"
            ]
        )


        end = int(
            row[
                "background_end"
            ]
        )


        reference = onehot[
            example_idx
        ]


        n_mut = (
            SEGMENT_LENGTH
            *
            3
        )


        mutants = np.repeat(
            reference[
                None,
                :,
                :
            ],
            n_mut,
            axis=0
        )


        mutation_i = 0


        for position in range(
            start,
            end
        ):

            ref_base = int(
                np.argmax(
                    reference[
                        :,
                        position
                    ]
                )
            )


            for alt_base in range(
                4
            ):

                if alt_base == ref_base:

                    continue


                mutants[
                    mutation_i,
                    ref_base,
                    position
                ] = 0.0


                mutants[
                    mutation_i,
                    alt_base,
                    position
                ] = 1.0


                mutation_i += 1


        if mutation_i != n_mut:

            raise RuntimeError(
                "Unexpected background saturation mutation count."
            )


        buffer_arrays.append(
            mutants
        )


        buffer_meta.append(
            (
                background_index,
                n_mut
            )
        )


        buffer_n += n_mut


        if buffer_n >= MUTATION_BUFFER_TARGET:

            process_buffer(
                buffer_arrays,
                buffer_meta,
            )


            buffer_arrays = []
            buffer_meta = []
            buffer_n = 0


        processed += 1


        if (
            processed % 100 == 0
            or
            processed
            ==
            len(
                fold_background_indices
            )
        ):

            print(
                f"  {processed}/"
                f"{len(fold_background_indices)} "
                f"background segments"
            )


    process_buffer(
        buffer_arrays,
        buffer_meta,
    )


    del model


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# Validate completed ISM
# ============================================================

if background[
    "ISM_mean_abs_delta_logit"
].isna().any():

    raise RuntimeError(
        "Missing ISM sensitivity values in background table."
    )


if not np.all(
    background[
        "n_ISM_mutations"
    ]
    ==
    SEGMENT_LENGTH
    *
    3
):

    raise RuntimeError(
        "Unexpected number of mutations for some background segments."
    )


background[
    "ISM_sensitivity"
] = background[
    "ISM_mean_abs_delta_logit"
]


positive[
    "ISM_sensitivity"
] = positive[
    "ISM_mean_abs_delta_logit"
]


# ============================================================
# Save matched-background table
# ============================================================

BACKGROUND_OUT = (
    OUTDIR
    / "Fig2H_matched_background_2659.tsv"
)


background.to_csv(
    BACKGROUND_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Prediction audit
# ============================================================

prediction_audit = pd.DataFrame(
    prediction_audit_rows
)


PRED_AUDIT_OUT = (
    OUTDIR
    / "Fig2H_background_LOCO_prediction_audit.tsv"
)


prediction_audit.to_csv(
    PRED_AUDIT_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Matching summary
# ============================================================

matching_summary_rows = []


for scope in [
    "ALL",
    *PATTERNS,
]:

    if scope == "ALL":

        sub = background.copy()

    else:

        sub = background.loc[
            background[
                "matched_pattern_label"
            ]
            ==
            scope
        ].copy()


    matching_summary_rows.append(
        {
            "scope":
                scope,

            "n":
                len(
                    sub
                ),

            "median_positive_GC":
                float(
                    np.median(
                        sub[
                            "positive_GC_fraction"
                        ]
                    )
                ),

            "median_background_GC":
                float(
                    np.median(
                        sub[
                            "background_GC_fraction"
                        ]
                    )
                ),

            "median_abs_GC_difference":
                float(
                    np.median(
                        sub[
                            "abs_GC_difference"
                        ]
                    )
                ),

            "mean_abs_GC_difference":
                float(
                    np.mean(
                        sub[
                            "abs_GC_difference"
                        ]
                    )
                ),

            "max_abs_GC_difference":
                float(
                    np.max(
                        sub[
                            "abs_GC_difference"
                        ]
                    )
                ),

            "exact_GC_match_fraction":
                float(
                    np.mean(
                        np.isclose(
                            sub[
                                "abs_GC_difference"
                            ],
                            0.0,
                            atol=1e-12
                        )
                    )
                ),

            "median_center_distance_bp":
                float(
                    np.median(
                        sub[
                            "center_distance_bp"
                        ]
                    )
                ),

            "fallback_reuse_n":
                int(
                    np.sum(
                        sub[
                            "assignment_mode"
                        ]
                        ==
                        "fallback_reuse"
                    )
                ),

            "reused_start_n":
                int(
                    np.sum(
                        sub[
                            "background_start_reused"
                        ]
                    )
                ),
        }
    )


matching_summary = pd.DataFrame(
    matching_summary_rows
)


MATCH_SUMMARY_OUT = (
    OUTDIR
    / "Fig2H_background_matching_summary.tsv"
)


matching_summary.to_csv(
    MATCH_SUMMARY_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Pair positive and matched background
# ============================================================

pair_columns = [

    "matched_seqlet_global_id",

    "DeepSHAP_sum",

    "ISM_sensitivity",

    "positive_GC_fraction",

    "background_GC_fraction",

    "abs_GC_difference",
]


paired = positive.merge(

    background[
        pair_columns
    ],

    left_on="seqlet_global_id",

    right_on="matched_seqlet_global_id",

    how="left",

    suffixes=(
        "_positive",
        "_background"
    ),

    validate="one_to_one",
)


if len(
    paired
) != 2659:

    raise RuntimeError(
        "Positive/background pairing failed."
    )


# ============================================================
# Paired statistical comparisons
# ============================================================

paired_test_rows = []


for metric in [

    "DeepSHAP_sum",
    "ISM_sensitivity",

]:

    for scope in [

        "ALL",
        *PATTERNS,

    ]:

        if scope == "ALL":

            sub = paired.copy()

        else:

            sub = paired.loc[
                paired[
                    "pattern_label"
                ]
                ==
                scope
            ].copy()


        x = sub[
            f"{metric}_positive"
        ].to_numpy(
            dtype=float
        )


        y = sub[
            f"{metric}_background"
        ].to_numpy(
            dtype=float
        )


        delta = (
            x
            -
            y
        )


        # Two-sided paired Wilcoxon:
        # do not force a direction for significance.
        result = wilcoxon(
            x,
            y,
            alternative="two-sided",
            zero_method="wilcox",
        )


        paired_test_rows.append(
            {
                "metric":
                    metric,

                "scope":
                    scope,

                "n_pairs":
                    len(
                        sub
                    ),

                "positive_median":
                    float(
                        np.median(
                            x
                        )
                    ),

                "background_median":
                    float(
                        np.median(
                            y
                        )
                    ),

                "median_paired_difference":
                    float(
                        np.median(
                            delta
                        )
                    ),

                "mean_paired_difference":
                    float(
                        np.mean(
                            delta
                        )
                    ),

                "fraction_positive_gt_background":
                    float(
                        np.mean(
                            delta
                            >
                            0
                        )
                    ),

                "Wilcoxon_statistic":
                    float(
                        result.statistic
                    ),

                "P":
                    float(
                        result.pvalue
                    ),
            }
        )


paired_tests = pd.DataFrame(
    paired_test_rows
)


paired_tests[
    "BH_FDR_11_patterns"
] = np.nan


for metric in [

    "DeepSHAP_sum",
    "ISM_sensitivity",

]:

    mask = (
        (
            paired_tests[
                "metric"
            ]
            ==
            metric
        )
        &
        (
            paired_tests[
                "scope"
            ]
            !=
            "ALL"
        )
    )


    paired_tests.loc[
        mask,
        "BH_FDR_11_patterns"
    ] = bh_fdr(
        paired_tests.loc[
            mask,
            "P"
        ].to_numpy(
            dtype=float
        )
    )


PAIRED_TEST_OUT = (
    OUTDIR
    / "Fig2H_positive_vs_background_paired_tests.tsv"
)


paired_tests.to_csv(
    PAIRED_TEST_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Combined plotting table
#
# One pooled matched-background group plus P0-P10.
# ============================================================

positive_plot = positive[
    [
        "seqlet_global_id",
        "pattern_label",
        "annotation",
        "example_idx",
        "window_id",
        "region_id",
        "DeepSHAP_sum",
        "ISM_sensitivity",
    ]
].copy()


positive_plot[
    "source"
] = "Positive_seqlet"


positive_plot[
    "plot_group"
] = positive_plot[
    "pattern_label"
]


background_plot = background[
    [
        "matched_seqlet_global_id",
        "matched_pattern_label",
        "matched_annotation",
        "example_idx",
        "window_id",
        "region_id",
        "DeepSHAP_sum",
        "ISM_sensitivity",
    ]
].copy()


background_plot = background_plot.rename(
    columns={
        "matched_seqlet_global_id":
            "seqlet_global_id",

        "matched_pattern_label":
            "pattern_label",

        "matched_annotation":
            "annotation",
    }
)


background_plot[
    "source"
] = "Matched_background"


background_plot[
    "plot_group"
] = "Background"


combined_plot = pd.concat(
    [
        positive_plot,
        background_plot,
    ],
    axis=0,
    ignore_index=True,
)


COMBINED_OUT = (
    OUTDIR
    / "Fig2H_positive_plus_matched_background.tsv"
)


combined_plot.to_csv(
    COMBINED_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Console summary
# ============================================================

print()
print(
    "=" * 110
)

print(
    "MATCHING SUMMARY"
)

print(
    "=" * 110
)

print(
    matching_summary.to_string(
        index=False
    )
)


print()
print(
    "=" * 110
)

print(
    "POSITIVE VS MATCHED BACKGROUND"
)

print(
    "=" * 110
)

print(
    paired_tests.to_string(
        index=False
    )
)


print()
print(
    "Outputs:"
)

print(
    BACKGROUND_OUT
)

print(
    MATCH_SUMMARY_OUT
)

print(
    PRED_AUDIT_OUT
)

print(
    PAIRED_TEST_OUT
)

print(
    COMBINED_OUT
)

print()
print(
    "DONE."
)
