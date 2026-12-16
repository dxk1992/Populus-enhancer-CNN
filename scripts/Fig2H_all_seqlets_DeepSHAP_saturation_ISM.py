#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig.2h formal all-seqlet analysis
================================

For all 2,659 positive TF-MoDISco seqlets assigned to P0-P10:

1. calculate seqlet-level DeepSHAP contribution;
2. perform saturation ISM within every seqlet;
3. compare DeepSHAP and ISM distributions across the 11 patterns.

IMPORTANT
---------
CNN inference is LOCO-aware.

Each canonical window is evaluated using:

    results/
    dl_binary_enhancer_like_vs_inactive_leave_one_chr_out/
    <fold>/
    seed_123/
    best_model.pt

where <fold> is taken directly from the formal canonical-window table.

No SE-like CNN checkpoints are used.

Outputs
-------
Fig2H_all2659_seqlets_DeepSHAP_ISM.tsv
Fig2H_pattern_level_DeepSHAP_ISM_summary.tsv
Fig2H_pattern_region_collapsed_DeepSHAP_ISM.tsv
Fig2H_Kruskal_Wallis_tests.tsv
Fig2H_pairwise_MannWhitney_BH.tsv
Fig2H_DeepSHAP_vs_ISM_Spearman.tsv
Fig2H_main_plotting_table.tsv
Fig2H_seed123_LOCO_prediction_audit.tsv
"""

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from scipy.stats import (
    kruskal,
    mannwhitneyu,
    spearmanr,
)


# ============================================================
# Constants
# ============================================================

REPRESENTATIVE_MODEL_SEED = 123
SEQUENCE_LENGTH = 500
FINAL_POOL_KERNEL = 31

BATCH_SIZE = 4096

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


CANONICAL_FILE = (
    BASE
    / "07_canonical_windows"
    / "Fig2_canonical_windows_10seed_scored.tsv"
)


NPZ_FILE = (
    BASE
    / "08_canonical_seed123_DeepSHAP"
    / "formal_SHAP"
    / "channel_level_SHAP_seed123_canonical_windows.npz"
)


H5_FILE = (
    BASE
    / "09_canonical_TFMoDISco"
    / "ALL"
    / "ALL_TFMoDISco_results.h5"
)


MODEL_ROOT = Path(
    "results/"
    "dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
)


OUTDIR = (
    BASE
    / "26_Fig2H_all_seqlets_DeepSHAP_ISM"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CNN
#
# Exactly the formal Fig.2 explanation-model architecture.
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
# Model loading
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
# TF-MoDISco seqlet parsing
# ============================================================

def parse_seqlet(
    raw
):

    text = decode_string(
        raw
    )


    def extract_int(
        names
    ):

        for name in names:

            match = re.search(
                rf"{name}\s*[:=]\s*(-?\d+)",
                text,
                flags=re.I
            )


            if match is not None:

                return int(
                    match.group(
                        1
                    )
                )


        return None


    example_idx = extract_int(
        [
            "example_idx",
            "example",
        ]
    )


    start = extract_int(
        [
            "start",
        ]
    )


    end = extract_int(
        [
            "end",
        ]
    )


    rc_match = re.search(
        r"rc\s*[:=]\s*(true|false|1|0)",
        text,
        flags=re.I
    )


    rc = False


    if rc_match is not None:

        rc = (
            rc_match.group(
                1
            ).lower()
            in
            (
                "true",
                "1",
            )
        )


    if (
        example_idx is None
        or
        start is None
        or
        end is None
    ):

        raise RuntimeError(
            "Could not parse seqlet:\n"
            +
            text
        )


    return {
        "example_idx":
            example_idx,

        "start":
            start,

        "end":
            end,

        "rc":
            rc,

        "raw":
            text,
    }


def find_pattern_group(
    h5,
    pattern_index
):

    target = (
        f"pattern_{pattern_index}"
    )


    hits = []


    def visitor(
        name,
        obj
    ):

        if not isinstance(
            obj,
            h5py.Group
        ):

            return


        if name.split(
            "/"
        )[-1] != target:

            return


        if "metacluster_0" not in name:

            return


        if (
            "seqlets_and_alnmts"
            in obj
        ):

            hits.append(
                name
            )


    h5.visititems(
        visitor
    )


    if len(
        hits
    ) != 1:

        raise RuntimeError(
            f"Could not uniquely find {target}:\n"
            +
            "\n".join(
                hits
            )
        )


    return hits[
        0
    ]


# ============================================================
# Read canonical table
# ============================================================

print()
print(
    "=" * 110
)
print(
    "FIG2H | ALL POSITIVE TF-MoDISCO SEQLETS"
)
print(
    "=" * 110
)


canonical = pd.read_csv(
    CANONICAL_FILE,
    sep="\t"
)


required = [
    "seq_id",
    "region_id",
    "fold",
    "prob_seed_123",
]


for column in required:

    if column not in canonical.columns:

        raise RuntimeError(
            f"Canonical table missing: {column}"
        )


canonical[
    "seq_id"
] = canonical[
    "seq_id"
].astype(
    str
)


canonical[
    "region_id"
] = canonical[
    "region_id"
].astype(
    str
)


canonical[
    "fold"
] = canonical[
    "fold"
].astype(
    str
)


canonical = canonical.set_index(
    "seq_id",
    drop=False
)


print(
    "Canonical windows:",
    len(
        canonical
    )
)


# ============================================================
# Read DeepSHAP NPZ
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
# NPZ index -> canonical fold
# ============================================================

index_fold = []
index_stored_prob_from_table = []


for window_id in window_ids:

    if window_id not in canonical.index:

        raise RuntimeError(
            f"NPZ window not found in canonical table: "
            f"{window_id}"
        )


    row = canonical.loc[
        window_id
    ]


    index_fold.append(
        str(
            row[
                "fold"
            ]
        )
    )


    index_stored_prob_from_table.append(
        float(
            row[
                "prob_seed_123"
            ]
        )
    )


index_fold = np.asarray(
    index_fold,
    dtype=object
)


index_stored_prob_from_table = np.asarray(
    index_stored_prob_from_table,
    dtype=float
)


table_vs_npz = np.abs(
    index_stored_prob_from_table
    -
    stored_seed123_probs
)


print()
print(
    "Canonical table vs NPZ stored seed123 probability:"
)

print(
    "median abs diff =",
    np.median(
        table_vs_npz
    )
)

print(
    "max abs diff =",
    np.max(
        table_vs_npz
    )
)


if np.max(
    table_vs_npz
) > 1e-6:

    raise RuntimeError(
        "Canonical table prob_seed_123 does not match NPZ."
    )


# ============================================================
# Read all positive seqlets
# ============================================================

seqlet_rows = []


with h5py.File(
    H5_FILE,
    "r"
) as h5:

    for pattern_index in range(
        11
    ):

        pattern = (
            f"P{pattern_index}"
        )


        group_path = find_pattern_group(
            h5,
            pattern_index
        )


        raw_seqlets = np.asarray(
            h5[
                group_path
            ][
                "seqlets_and_alnmts/seqlets"
            ][
                ...
            ]
        ).reshape(
            -1
        )


        if len(
            raw_seqlets
        ) != EXPECTED_SUPPORT[
            pattern
        ]:

            raise RuntimeError(
                f"{pattern}: expected "
                f"{EXPECTED_SUPPORT[pattern]}, "
                f"found {len(raw_seqlets)}"
            )


        for local_i, raw in enumerate(
            raw_seqlets
        ):

            parsed = parse_seqlet(
                raw
            )


            example_idx = parsed[
                "example_idx"
            ]


            start = parsed[
                "start"
            ]


            end = parsed[
                "end"
            ]


            if not (
                0
                <=
                example_idx
                <
                EXPECTED_POSITIVE_REGIONS
            ):

                raise RuntimeError(
                    "Invalid example_idx."
                )


            if not (
                0
                <=
                start
                <
                end
                <=
                500
            ):

                raise RuntimeError(
                    f"Invalid seqlet interval: "
                    f"{start}-{end}"
                )


            seqlet_rows.append(
                {
                    "seqlet_global_id":
                        len(
                            seqlet_rows
                        ),

                    "pattern_label":
                        pattern,

                    "annotation":
                        PATTERN_ANNOTATION[
                            pattern
                        ],

                    "pattern_seqlet_index":
                        local_i,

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

                    "fold":
                        index_fold[
                            example_idx
                        ],

                    "seqlet_start":
                        start,

                    "seqlet_end":
                        end,

                    "seqlet_length":
                        end
                        -
                        start,

                    "rc":
                        int(
                            parsed[
                                "rc"
                            ]
                        ),

                    "raw_seqlet":
                        parsed[
                            "raw"
                        ],
                }
            )


seqlets = pd.DataFrame(
    seqlet_rows
)


print()
print(
    "Total positive seqlets:",
    len(
        seqlets
    )
)


if len(
    seqlets
) != 2659:

    raise RuntimeError(
        "Expected 2659 positive seqlets."
    )


print()
print(
    seqlets.groupby(
        "pattern_label"
    ).size()
)


# ============================================================
# DeepSHAP metrics
# ============================================================

actual_shap = (
    shap
    *
    onehot
)


deep_sum = []
deep_mean = []
deep_positive_sum = []
deep_abs_sum = []


for _, row in seqlets.iterrows():

    i = int(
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


    local = actual_shap[
        i,
        :,
        start:end
    ]


    total = float(
        np.sum(
            local
        )
    )


    deep_sum.append(
        total
    )


    deep_mean.append(
        total
        /
        (
            end
            -
            start
        )
    )


    deep_positive_sum.append(
        float(
            np.sum(
                np.clip(
                    local,
                    0,
                    None
                )
            )
        )
    )


    deep_abs_sum.append(
        float(
            np.sum(
                np.abs(
                    local
                )
            )
        )
    )


seqlets[
    "DeepSHAP_sum"
] = deep_sum


seqlets[
    "DeepSHAP_mean_per_bp"
] = deep_mean


seqlets[
    "DeepSHAP_positive_sum"
] = deep_positive_sum


seqlets[
    "DeepSHAP_abs_sum"
] = deep_abs_sum


# ============================================================
# LOCO seed123 validation
# ============================================================

print()
print(
    "=" * 110
)
print(
    "VALIDATING ALL LOCO SEED123 MODELS"
)
print(
    "=" * 110
)


unique_folds = sorted(
    np.unique(
        index_fold
    )
)


fold_models = {}
prediction_audit_rows = []


direct_logits_all = np.full(
    EXPECTED_POSITIVE_REGIONS,
    np.nan,
    dtype=float
)


direct_probs_all = np.full(
    EXPECTED_POSITIVE_REGIONS,
    np.nan,
    dtype=float
)


for fold_i, fold in enumerate(
    unique_folds,
    start=1
):

    indices = np.where(
        index_fold
        ==
        fold
    )[0]


    model, model_file = load_model(
        fold
    )


    logits = predict_logits(
        model,
        onehot[
            indices
        ]
    )


    probs = (
        1.0
        /
        (
            1.0
            +
            np.exp(
                -logits
            )
        )
    )


    stored = stored_seed123_probs[
        indices
    ]


    abs_diff = np.abs(
        probs
        -
        stored
    )


    direct_logits_all[
        indices
    ] = logits


    direct_probs_all[
        indices
    ] = probs


    print()
    print(
        f"[{fold_i}/{len(unique_folds)}] "
        f"{fold}"
    )


    print(
        "Model:",
        model_file
    )


    print(
        "n windows:",
        len(
            indices
        )
    )


    print(
        "median abs prob diff:",
        f"{np.median(abs_diff):.3e}"
    )


    print(
        "max abs prob diff:",
        f"{np.max(abs_diff):.3e}"
    )


    prediction_audit_rows.append(
        {
            "fold":
                fold,

            "model_file":
                str(
                    model_file
                ),

            "n_windows":
                len(
                    indices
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


    if np.max(
        abs_diff
    ) > 1e-4:

        raise RuntimeError(
            f"{fold} failed seed123 reproduction."
        )


    fold_models[
        fold
    ] = model


prediction_audit = pd.DataFrame(
    prediction_audit_rows
)


PRED_AUDIT_OUT = (
    OUTDIR
    / "Fig2H_seed123_LOCO_prediction_audit.tsv"
)


prediction_audit.to_csv(
    PRED_AUDIT_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


global_abs_diff = np.abs(
    direct_probs_all
    -
    stored_seed123_probs
)


print()
print(
    "GLOBAL CANONICAL-WINDOW REPRODUCTION"
)


print(
    "median abs probability difference:",
    f"{np.median(global_abs_diff):.3e}"
)


print(
    "max abs probability difference:",
    f"{np.max(global_abs_diff):.3e}"
)


# ============================================================
# Saturation ISM
#
# Fold-by-fold so every mutant uses the correct LOCO CNN.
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

    seqlets[
        column
    ] = np.nan


print()
print(
    "=" * 110
)
print(
    "RUNNING ALL-SEQLET SATURATION ISM"
)
print(
    "=" * 110
)


for fold_i, fold in enumerate(
    unique_folds,
    start=1
):

    model = fold_models[
        fold
    ]


    fold_seqlet_indices = seqlets.index[
        seqlets[
            "fold"
        ]
        ==
        fold
    ].tolist()


    print()
    print(
        f"[Fold {fold_i}/{len(unique_folds)}] "
        f"{fold}: "
        f"{len(fold_seqlet_indices)} seqlets"
    )


    mutant_blocks = []
    metadata = []

    current_mutations = 0


    def flush():

        nonlocal_placeholder = None


    # Python nested function without nonlocal mutation hassle:
    # perform flushing inline through helper closure container.
    buffer_arrays = []
    buffer_meta = []
    buffer_n = 0


    def process_buffer(
        arrays,
        meta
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


        for seqlet_index, n_mut in meta:

            values = mutant_logits[
                cursor:
                cursor + n_mut
            ]


            row = seqlets.loc[
                seqlet_index
            ]


            example_idx = int(
                row[
                    "example_idx"
                ]
            )


            wt_logit = float(
                direct_logits_all[
                    example_idx
                ]
            )


            wt_prob = float(
                direct_probs_all[
                    example_idx
                ]
            )


            delta = (
                values
                -
                wt_logit
            )


            seqlets.loc[
                seqlet_index,
                "WT_logit"
            ] = wt_logit


            seqlets.loc[
                seqlet_index,
                "WT_prob"
            ] = wt_prob


            seqlets.loc[
                seqlet_index,
                "n_ISM_mutations"
            ] = len(
                delta
            )


            seqlets.loc[
                seqlet_index,
                "ISM_mean_delta_logit"
            ] = float(
                np.mean(
                    delta
                )
            )


            seqlets.loc[
                seqlet_index,
                "ISM_median_delta_logit"
            ] = float(
                np.median(
                    delta
                )
            )


            seqlets.loc[
                seqlet_index,
                "ISM_min_delta_logit"
            ] = float(
                np.min(
                    delta
                )
            )


            seqlets.loc[
                seqlet_index,
                "ISM_max_delta_logit"
            ] = float(
                np.max(
                    delta
                )
            )


            seqlets.loc[
                seqlet_index,
                "ISM_mean_abs_delta_logit"
            ] = float(
                np.mean(
                    np.abs(
                        delta
                    )
                )
            )


            seqlets.loc[
                seqlet_index,
                "ISM_frac_delta_negative"
            ] = float(
                np.mean(
                    delta
                    <
                    0
                )
            )


            seqlets.loc[
                seqlet_index,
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
                "ISM mutation indexing mismatch."
            )


    processed = 0


    for seqlet_index in fold_seqlet_indices:

        row = seqlets.loc[
            seqlet_index
        ]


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


        reference = onehot[
            example_idx
        ]


        length = (
            end
            -
            start
        )


        n_mut = (
            length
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
                "Unexpected saturation mutation count."
            )


        buffer_arrays.append(
            mutants
        )


        buffer_meta.append(
            (
                seqlet_index,
                n_mut
            )
        )


        buffer_n += n_mut


        if buffer_n >= 8192:

            process_buffer(
                buffer_arrays,
                buffer_meta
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
                fold_seqlet_indices
            )
        ):

            print(
                f"  {processed}/"
                f"{len(fold_seqlet_indices)} seqlets"
            )


    process_buffer(
        buffer_arrays,
        buffer_meta
    )


    # Free model after fold to reduce RAM.
    del fold_models[
        fold
    ]

    del model


    if torch.cuda.is_available():

        torch.cuda.empty_cache()


# ============================================================
# Complete audit
# ============================================================

SEQLET_OUT = (
    OUTDIR
    / "Fig2H_all2659_seqlets_DeepSHAP_ISM.tsv"
)


seqlets.to_csv(
    SEQLET_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Distribution helper
# ============================================================

def summarize_distribution(
    values,
    prefix
):

    values = np.asarray(
        values,
        dtype=float
    )


    values = values[
        np.isfinite(
            values
        )
    ]


    return {

        f"{prefix}_n":
            len(
                values
            ),

        f"{prefix}_mean":
            float(
                np.mean(
                    values
                )
            ),

        f"{prefix}_median":
            float(
                np.median(
                    values
                )
            ),

        f"{prefix}_Q1":
            float(
                np.quantile(
                    values,
                    0.25
                )
            ),

        f"{prefix}_Q3":
            float(
                np.quantile(
                    values,
                    0.75
                )
            ),

        f"{prefix}_P2p5":
            float(
                np.quantile(
                    values,
                    0.025
                )
            ),

        f"{prefix}_P97p5":
            float(
                np.quantile(
                    values,
                    0.975
                )
            ),
    }


# ============================================================
# Pattern-level summary
# ============================================================

summary_rows = []


for pattern in PATTERNS:

    sub = seqlets.loc[
        seqlets[
            "pattern_label"
        ]
        ==
        pattern
    ]


    row = {

        "pattern_label":
            pattern,

        "annotation":
            PATTERN_ANNOTATION[
                pattern
            ],

        "seqlet_n":
            len(
                sub
            ),

        "window_n":
            sub[
                "window_id"
            ].nunique(),

        "region_n":
            sub[
                "region_id"
            ].nunique(),

        "median_seqlet_length":
            float(
                np.median(
                    sub[
                        "seqlet_length"
                    ]
                )
            ),
    }


    row.update(
        summarize_distribution(
            sub[
                "DeepSHAP_sum"
            ],
            "DeepSHAP_sum"
        )
    )


    row.update(
        summarize_distribution(
            sub[
                "DeepSHAP_mean_per_bp"
            ],
            "DeepSHAP_mean_per_bp"
        )
    )


    row.update(
        summarize_distribution(
            sub[
                "ISM_effect"
            ],
            "ISM_effect"
        )
    )


    row.update(
        summarize_distribution(
            sub[
                "ISM_frac_delta_negative"
            ],
            "ISM_frac_negative"
        )
    )


    summary_rows.append(
        row
    )


pattern_summary = pd.DataFrame(
    summary_rows
)


SUMMARY_OUT = (
    OUTDIR
    / "Fig2H_pattern_level_DeepSHAP_ISM_summary.tsv"
)


pattern_summary.to_csv(
    SUMMARY_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Region-collapsed sensitivity
# ============================================================

region_collapsed = (
    seqlets
    .groupby(
        [
            "pattern_label",
            "annotation",
            "region_id",
        ],
        as_index=False
    )
    .agg(

        n_seqlets=(
            "seqlet_global_id",
            "size"
        ),

        DeepSHAP_sum=(
            "DeepSHAP_sum",
            "median"
        ),

        DeepSHAP_mean_per_bp=(
            "DeepSHAP_mean_per_bp",
            "median"
        ),

        ISM_effect=(
            "ISM_effect",
            "median"
        ),

        ISM_frac_delta_negative=(
            "ISM_frac_delta_negative",
            "median"
        ),
    )
)


REGION_COLLAPSED_OUT = (
    OUTDIR
    / "Fig2H_pattern_region_collapsed_DeepSHAP_ISM.tsv"
)


region_collapsed.to_csv(
    REGION_COLLAPSED_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Kruskal-Wallis
# ============================================================

kw_rows = []


for level_name, table in [

    (
        "seqlet_level",
        seqlets
    ),

    (
        "region_collapsed",
        region_collapsed
    ),

]:

    for metric in [

        "DeepSHAP_sum",
        "DeepSHAP_mean_per_bp",
        "ISM_effect",

    ]:

        groups = [

            table.loc[
                table[
                    "pattern_label"
                ]
                ==
                pattern,
                metric
            ]
            .dropna()
            .to_numpy(
                dtype=float
            )

            for pattern
            in PATTERNS
        ]


        statistic, pvalue = kruskal(
            *groups
        )


        kw_rows.append(
            {
                "analysis_level":
                    level_name,

                "metric":
                    metric,

                "Kruskal_Wallis_H":
                    statistic,

                "P":
                    pvalue,
            }
        )


kw_table = pd.DataFrame(
    kw_rows
)


KW_OUT = (
    OUTDIR
    / "Fig2H_Kruskal_Wallis_tests.tsv"
)


kw_table.to_csv(
    KW_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Pairwise Mann-Whitney
# ============================================================

pairwise_rows = []


for level_name, table in [

    (
        "seqlet_level",
        seqlets
    ),

    (
        "region_collapsed",
        region_collapsed
    ),

]:

    for metric in [

        "DeepSHAP_sum",
        "DeepSHAP_mean_per_bp",
        "ISM_effect",

    ]:

        local_rows = []


        for i in range(
            len(
                PATTERNS
            )
        ):

            for j in range(
                i + 1,
                len(
                    PATTERNS
                )
            ):

                p1 = PATTERNS[
                    i
                ]


                p2 = PATTERNS[
                    j
                ]


                x = table.loc[
                    table[
                        "pattern_label"
                    ]
                    ==
                    p1,
                    metric
                ].dropna().to_numpy(
                    dtype=float
                )


                y = table.loc[
                    table[
                        "pattern_label"
                    ]
                    ==
                    p2,
                    metric
                ].dropna().to_numpy(
                    dtype=float
                )


                result = mannwhitneyu(
                    x,
                    y,
                    alternative="two-sided"
                )


                rank_biserial = (
                    2.0
                    *
                    result.statistic
                    /
                    (
                        len(
                            x
                        )
                        *
                        len(
                            y
                        )
                    )
                    -
                    1.0
                )


                local_rows.append(
                    {
                        "analysis_level":
                            level_name,

                        "metric":
                            metric,

                        "pattern_1":
                            p1,

                        "pattern_2":
                            p2,

                        "n1":
                            len(
                                x
                            ),

                        "n2":
                            len(
                                y
                            ),

                        "median_1":
                            float(
                                np.median(
                                    x
                                )
                            ),

                        "median_2":
                            float(
                                np.median(
                                    y
                                )
                            ),

                        "U":
                            result.statistic,

                        "rank_biserial":
                            rank_biserial,

                        "P":
                            result.pvalue,
                    }
                )


        local_fdr = bh_fdr(
            [
                row[
                    "P"
                ]
                for row
                in local_rows
            ]
        )


        for row, fdr in zip(
            local_rows,
            local_fdr
        ):

            row[
                "BH_FDR_55_pairs"
            ] = fdr


        pairwise_rows.extend(
            local_rows
        )


pairwise = pd.DataFrame(
    pairwise_rows
)


PAIRWISE_OUT = (
    OUTDIR
    / "Fig2H_pairwise_MannWhitney_BH.tsv"
)


pairwise.to_csv(
    PAIRWISE_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# DeepSHAP vs ISM Spearman
# ============================================================

corr_rows = []


rho, pvalue = spearmanr(
    seqlets[
        "DeepSHAP_sum"
    ],
    seqlets[
        "ISM_effect"
    ],
    nan_policy="omit"
)


corr_rows.append(
    {
        "scope":
            "all_seqlets",

        "pattern_label":
            "ALL",

        "n":
            len(
                seqlets
            ),

        "Spearman_rho":
            rho,

        "P":
            pvalue,
    }
)


for pattern in PATTERNS:

    sub = seqlets.loc[
        seqlets[
            "pattern_label"
        ]
        ==
        pattern
    ]


    rho, pvalue = spearmanr(
        sub[
            "DeepSHAP_sum"
        ],
        sub[
            "ISM_effect"
        ],
        nan_policy="omit"
    )


    corr_rows.append(
        {
            "scope":
                "within_pattern",

            "pattern_label":
                pattern,

            "n":
                len(
                    sub
                ),

            "Spearman_rho":
                rho,

            "P":
                pvalue,
        }
    )


corr = pd.DataFrame(
    corr_rows
)


within = (
    corr[
        "scope"
    ]
    ==
    "within_pattern"
)


corr.loc[
    within,
    "BH_FDR_11_patterns"
] = bh_fdr(
    corr.loc[
        within,
        "P"
    ].to_numpy(
        dtype=float
    )
)


CORR_OUT = (
    OUTDIR
    / "Fig2H_DeepSHAP_vs_ISM_Spearman.tsv"
)


corr.to_csv(
    CORR_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Main plotting table
# ============================================================

plot_rows = []


for _, row in pattern_summary.iterrows():

    plot_rows.append(
        {
            "pattern_label":
                row[
                    "pattern_label"
                ],

            "annotation":
                row[
                    "annotation"
                ],

            "seqlet_n":
                row[
                    "seqlet_n"
                ],

            "metric":
                "DeepSHAP contribution",

            "median":
                row[
                    "DeepSHAP_sum_median"
                ],

            "Q1":
                row[
                    "DeepSHAP_sum_Q1"
                ],

            "Q3":
                row[
                    "DeepSHAP_sum_Q3"
                ],

            "P2p5":
                row[
                    "DeepSHAP_sum_P2p5"
                ],

            "P97p5":
                row[
                    "DeepSHAP_sum_P97p5"
                ],
        }
    )


    plot_rows.append(
        {
            "pattern_label":
                row[
                    "pattern_label"
                ],

            "annotation":
                row[
                    "annotation"
                ],

            "seqlet_n":
                row[
                    "seqlet_n"
                ],

            "metric":
                "ISM effect",

            "median":
                row[
                    "ISM_effect_median"
                ],

            "Q1":
                row[
                    "ISM_effect_Q1"
                ],

            "Q3":
                row[
                    "ISM_effect_Q3"
                ],

            "P2p5":
                row[
                    "ISM_effect_P2p5"
                ],

            "P97p5":
                row[
                    "ISM_effect_P97p5"
                ],
        }
    )


plot_table = pd.DataFrame(
    plot_rows
)


PLOT_OUT = (
    OUTDIR
    / "Fig2H_main_plotting_table.tsv"
)


plot_table.to_csv(
    PLOT_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Console report
# ============================================================

print()
print(
    "=" * 110
)
print(
    "PATTERN SUMMARY"
)
print(
    "=" * 110
)


columns = [

    "pattern_label",
    "annotation",
    "seqlet_n",
    "region_n",

    "DeepSHAP_sum_median",
    "DeepSHAP_sum_Q1",
    "DeepSHAP_sum_Q3",

    "ISM_effect_median",
    "ISM_effect_Q1",
    "ISM_effect_Q3",

    "ISM_frac_negative_median",
]


print(
    pattern_summary[
        columns
    ].to_string(
        index=False
    )
)


print()
print(
    "=" * 110
)
print(
    "KRUSKAL-WALLIS"
)
print(
    "=" * 110
)


print(
    kw_table.to_string(
        index=False
    )
)


print()
print(
    "=" * 110
)
print(
    "DeepSHAP vs ISM"
)
print(
    "=" * 110
)


print(
    corr.to_string(
        index=False
    )
)


print()
print(
    "=" * 110
)
print(
    "OUTPUTS"
)
print(
    "=" * 110
)


for path in [

    PRED_AUDIT_OUT,
    SEQLET_OUT,
    SUMMARY_OUT,
    REGION_COLLAPSED_OUT,
    KW_OUT,
    PAIRWISE_OUT,
    CORR_OUT,
    PLOT_OUT,

]:

    print(
        path
    )


print()
print(
    "DONE"
)
