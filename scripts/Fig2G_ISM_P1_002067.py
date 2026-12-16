# AUTO-GENERATED: original source remains unchanged.
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fig2g refined representative saturation ISM

Candidates
----------
P6-A:
    pattern_6 / DOF-CDF-like
    co_dACR_K27ac_union_002598__w003
    seqlet 95-129 (1-based inclusive)
    rc=False

P1:
    pattern_1 / ERF-like
    co_dACR_K27ac_union_002067__w003
    seqlet 228-262 (1-based inclusive)
    rc=True

For every 500-bp exemplar:
    mutate each position to the other 3 nucleotides
    => 500 x 3 = 1500 mutants

Formal effect:
    delta_logit = mutant_logit - WT_logit

Negative delta_logit means the mutation lowers CNN enhancer-like output.

This script does NOT redefine enhancer classes or motif classes.
It only evaluates two reported TF-MoDISco instances.
"""

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


from pathlib import Path
import math
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# Paths
# ============================================================

BASE = Path(
    "results/deep_learning_sequence_grammar/"
    "Fig2_10seed_consensus_interpretation"
)

SHAP_NPZ = (
    BASE
    / "08_canonical_seed123_DeepSHAP"
    / "formal_SHAP"
    / "channel_level_SHAP_seed123_canonical_windows.npz"
)

CANONICAL_TABLE = (
    BASE
    / "07_canonical_windows"
    / "Fig2_canonical_windows_10seed_scored.tsv"
)

AUDIT_TABLE = (
    BASE
    / "16_Fig2G_P1_P6_motif_representativeness_audit"
    / "P1_P6_complete_motif_representativeness_audit.tsv"
)

MODEL_ROOT = Path(
    "results/dl_binary_enhancer_like_vs_inactive_leave_one_chr_out"
)

OUTDIR = (
    BASE
    / "42_Fig2G_P1_002067_formal_ISM"
)

OUTDIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Fixed formal candidates
# ============================================================

CANDIDATES = [{'candidate': 'P6-A',
  'pattern': 'pattern_6',
  'annotation': 'DOF/CDF-like',
  'window_id': 'co_dACR_K27ac_union_002598__w003',
  'seqlet_start_1based': 95,
  'seqlet_end_1based_inclusive': 129,
  'is_revcomp': 0},
 {'candidate': 'P1',
  'pattern': 'pattern_1',
  'annotation': 'ERF-like',
  'window_id': 'co_dACR_K27ac_union_002067__w003',
  'seqlet_start_1based': 228,
  'seqlet_end_1based_inclusive': 262,
  'is_revcomp': 1}]


BASES = np.asarray(["A", "C", "G", "T"])
BASE_TO_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}

BATCH_SIZE = 512
SEED = 123

DEVICE = torch.device("cpu")


# ============================================================
# Formal CNN
#
# AdaptiveMaxPool1d(1) from training is exactly equivalent
# here to MaxPool1d(31) after the two preceding pool layers
# for fixed 500-bp inputs.
# ============================================================

class FormalCNN500(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(
                4, 128,
                kernel_size=15,
                padding=7
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(
                128, 128,
                kernel_size=9,
                padding=4
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(
                128, 256,
                kernel_size=7,
                padding=3
            ),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.MaxPool1d(31),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(-1)


# ============================================================
# Utilities
# ============================================================

def decode_value(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    return str(x)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def reverse_complement(seq):
    table = str.maketrans("ACGT", "TGCA")
    return seq.translate(table)[::-1]


def find_column(df, candidates, required=True):
    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise RuntimeError(
            "Could not find any of these columns:\n"
            + "\n".join(candidates)
            + "\nAvailable columns:\n"
            + "\n".join(df.columns.astype(str))
        )

    return None


# ============================================================
# Checkpoint loading
# ============================================================

def extract_state_dict(checkpoint):

    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]

        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]

        elif all(
            isinstance(v, torch.Tensor)
            for v in checkpoint.values()
        ):
            state = checkpoint

        else:
            tensor_items = {
                k: v
                for k, v in checkpoint.items()
                if isinstance(v, torch.Tensor)
            }

            if len(tensor_items) < 10:
                raise RuntimeError(
                    "Could not identify model state_dict "
                    "inside checkpoint."
                )

            state = tensor_items

    else:
        raise RuntimeError(
            "Unexpected checkpoint type: "
            f"{type(checkpoint)}"
        )

    cleaned = {}

    for key, value in state.items():

        new_key = str(key)

        for prefix in (
            "module.",
            "model.",
        ):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]

        cleaned[new_key] = value

    return cleaned


def load_state_robust(model, state):

    """
    First try direct strict loading.

    If training-script module names differ from this reconstruction,
    fall back to ordered tensor mapping.

    Final correctness is still audited against the stored seed123
    probabilities from the formal DeepSHAP NPZ.
    """

    try:
        model.load_state_dict(
            state,
            strict=True
        )
        return "direct_strict"

    except RuntimeError as direct_error:
        print(
            "  Direct strict state_dict loading did not match "
            "module names."
        )
        print(
            "  Falling back to ordered tensor mapping."
        )

    target_state = model.state_dict()

    source_items = list(state.items())
    target_items = list(target_state.items())

    if len(source_items) != len(target_items):
        raise RuntimeError(
            "State-dict tensor count differs between checkpoint "
            "and reconstructed CNN.\n"
            f"checkpoint tensors = {len(source_items)}\n"
            f"target tensors     = {len(target_items)}"
        )

    remapped = {}

    for (
        source_key,
        source_tensor
    ), (
        target_key,
        target_tensor
    ) in zip(
        source_items,
        target_items
    ):

        if tuple(source_tensor.shape) != tuple(target_tensor.shape):
            raise RuntimeError(
                "Ordered state_dict fallback encountered "
                "a shape mismatch:\n"
                f"source {source_key}: "
                f"{tuple(source_tensor.shape)}\n"
                f"target {target_key}: "
                f"{tuple(target_tensor.shape)}\n\n"
                f"Original strict-loading error:\n"
                f"{direct_error}"
            )

        remapped[target_key] = source_tensor

    model.load_state_dict(
        remapped,
        strict=True
    )

    return "ordered_shape_verified"


# ============================================================
# Model prediction
# ============================================================

@torch.no_grad()
def predict_logits(model, onehot_array, batch_size=BATCH_SIZE):

    model.eval()

    onehot_array = np.asarray(
        onehot_array,
        dtype=np.float32
    )

    outputs = []

    for start in range(
        0,
        len(onehot_array),
        batch_size
    ):

        batch = torch.from_numpy(
            onehot_array[
                start:start + batch_size
            ]
        ).to(DEVICE)

        logits = model(batch)

        outputs.append(
            logits.detach().cpu().numpy()
        )

    return np.concatenate(
        outputs,
        axis=0
    )


# ============================================================
# Generate all 1500 single-base mutants
# ============================================================

def generate_saturation_mutants(
    wt_onehot,
    sequence
):

    wt_onehot = np.asarray(
        wt_onehot,
        dtype=np.float32
    )

    if wt_onehot.shape != (4, 500):
        raise RuntimeError(
            f"Expected one-hot shape (4,500), "
            f"found {wt_onehot.shape}"
        )

    if len(sequence) != 500:
        raise RuntimeError(
            f"Expected 500-bp sequence, found {len(sequence)}"
        )

    mutants = []
    metadata = []

    for pos0 in range(500):

        ref_base = sequence[pos0].upper()

        if ref_base not in BASE_TO_INDEX:
            raise RuntimeError(
                f"Non-ACGT reference base at position "
                f"{pos0 + 1}: {ref_base}"
            )

        ref_index = BASE_TO_INDEX[ref_base]

        observed_index = int(
            np.argmax(
                wt_onehot[:, pos0]
            )
        )

        if observed_index != ref_index:
            raise RuntimeError(
                f"Sequence/one-hot mismatch at position "
                f"{pos0 + 1}: "
                f"sequence={ref_base}, "
                f"onehot={BASES[observed_index]}"
            )

        for alt_base in BASES:

            if alt_base == ref_base:
                continue

            alt_index = BASE_TO_INDEX[
                alt_base
            ]

            mutant = wt_onehot.copy()

            mutant[
                :,
                pos0
            ] = 0.0

            mutant[
                alt_index,
                pos0
            ] = 1.0

            mutants.append(
                mutant
            )

            metadata.append(
                {
                    "position_0based": pos0,
                    "position_1based": pos0 + 1,
                    "reference_base": ref_base,
                    "alternative_base": alt_base,
                }
            )

    mutants = np.stack(
        mutants,
        axis=0
    )

    metadata = pd.DataFrame(
        metadata
    )

    if mutants.shape != (1500, 4, 500):
        raise RuntimeError(
            f"Unexpected mutant tensor shape: "
            f"{mutants.shape}"
        )

    if len(metadata) != 1500:
        raise RuntimeError(
            f"Expected 1500 mutations; "
            f"found {len(metadata)}"
        )

    return mutants, metadata


# ============================================================
# Formal input loading
# ============================================================

print()
print("=" * 96)
print("FIG2G REFINED P6/P1 FORMAL SATURATION ISM")
print("=" * 96)

for path in (
    SHAP_NPZ,
    CANONICAL_TABLE,
    AUDIT_TABLE,
):
    if not path.exists():
        raise FileNotFoundError(path)

print()
print("DeepSHAP NPZ:")
print(SHAP_NPZ)

print()
print("Canonical table:")
print(CANONICAL_TABLE)

print()
print("Motif audit table:")
print(AUDIT_TABLE)


# ============================================================
# DeepSHAP NPZ
# ============================================================

npz = np.load(
    SHAP_NPZ,
    allow_pickle=False
)

required_keys = [
    "window_ids",
    "region_ids",
    "consensus_percentiles",
    "ensemble_probs",
    "representative_seed_probs",
    "sequences",
    "onehot",
    "shap",
]

missing_keys = [
    key
    for key in required_keys
    if key not in npz.files
]

if missing_keys:
    raise RuntimeError(
        "Missing NPZ keys:\n"
        + "\n".join(missing_keys)
    )

window_ids = np.asarray(
    [
        decode_value(x)
        for x in npz["window_ids"]
    ]
)

region_ids = np.asarray(
    [
        decode_value(x)
        for x in npz["region_ids"]
    ]
)

sequences = np.asarray(
    [
        decode_value(x).upper()
        for x in npz["sequences"]
    ]
)

consensus_percentiles = np.asarray(
    npz["consensus_percentiles"],
    dtype=float
)

ensemble_probs = np.asarray(
    npz["ensemble_probs"],
    dtype=float
)

representative_seed_probs = np.asarray(
    npz["representative_seed_probs"],
    dtype=float
)

onehot = np.asarray(
    npz["onehot"],
    dtype=np.float32
)

shap = np.asarray(
    npz["shap"],
    dtype=np.float32
)

if onehot.shape != (EXPECTED_POSITIVE_REGIONS, 4, 500):
    raise RuntimeError(
        f"Unexpected onehot shape: {onehot.shape}"
    )

if shap.shape != onehot.shape:
    raise RuntimeError(
        "SHAP and one-hot shapes differ."
    )

observed_shap = np.sum(
    shap * onehot,
    axis=1
)

window_to_index = {}

for i, wid in enumerate(window_ids):

    if wid in window_to_index:
        raise RuntimeError(
            f"Duplicated window ID in NPZ: {wid}"
        )

    window_to_index[wid] = i


# ============================================================
# Canonical metadata
# ============================================================

canonical = pd.read_csv(
    CANONICAL_TABLE,
    sep="\t"
)

canonical_window_col = find_column(
    canonical,
    [
        "seq_id",
        "window_id",
        "canonical_window_id",
    ]
)


chrom_col = find_column(
    canonical,
    [
        "chrom",
        "chr",
        "chromosome",
        "Chromosome",
    ]
)

start_col = find_column(
    canonical,
    [
        "window_start",
        "start",
        "canonical_start",
    ],
    required=False
)

end_col = find_column(
    canonical,
    [
        "window_end",
        "end",
        "canonical_end",
    ],
    required=False
)

fold_col = find_column(
    canonical,
    [
        "fold",
        "loco_fold",
        "model_fold",
    ],
    required=False
)


# ============================================================
# Audit table
# ============================================================

audit = pd.read_csv(
    AUDIT_TABLE,
    sep="\t"
)


# ============================================================
# Result containers
# ============================================================

all_mutation_tables = []
all_position_tables = []
all_combined_position_tables = []
exemplar_rows = []
prediction_audit_rows = []


# ============================================================
# Process each refined candidate
# ============================================================

for candidate in CANDIDATES:

    candidate_name = candidate[
        "candidate"
    ]

    window_id = candidate[
        "window_id"
    ]

    pattern = candidate[
        "pattern"
    ]

    annotation = candidate[
        "annotation"
    ]

    seqlet_start1 = int(
        candidate[
            "seqlet_start_1based"
        ]
    )

    seqlet_end1 = int(
        candidate[
            "seqlet_end_1based_inclusive"
        ]
    )

    expected_rc = int(
        candidate[
            "is_revcomp"
        ]
    )

    print()
    print("=" * 96)
    print(
        f"{candidate_name} | "
        f"{pattern} | "
        f"{annotation}"
    )
    print("=" * 96)

    # --------------------------------------------------------
    # NPZ index
    # --------------------------------------------------------

    if window_id not in window_to_index:
        raise RuntimeError(
            f"{window_id} not found in formal DeepSHAP NPZ."
        )

    example_idx = int(
        window_to_index[
            window_id
        ]
    )

    sequence = sequences[
        example_idx
    ]

    wt_onehot = onehot[
        example_idx
    ]

    stored_seed123_prob = float(
        representative_seed_probs[
            example_idx
        ]
    )

    ensemble_prob = float(
        ensemble_probs[
            example_idx
        ]
    )

    consensus_percentile = float(
        consensus_percentiles[
            example_idx
        ]
    )

    region_id = region_ids[
        example_idx
    ]

    # --------------------------------------------------------
    # Confirm exact real TF-MoDISco seqlet from audit table
    # --------------------------------------------------------

    audit_match = audit.loc[
        (
            audit["pattern"].astype(str)
            ==
            pattern
        )
        &
        (
            audit["window_id"].astype(str)
            ==
            window_id
        )
        &
        (
            pd.to_numeric(
                audit["seqlet_start_1based"]
            )
            ==
            seqlet_start1
        )
        &
        (
            pd.to_numeric(
                audit[
                    "seqlet_end_1based_inclusive"
                ]
            )
            ==
            seqlet_end1
        )
    ].copy()

    if len(audit_match) != 1:
        raise RuntimeError(
            f"{candidate_name}: expected exactly one "
            f"audit-table seqlet match; "
            f"found {len(audit_match)}"
        )

    audit_row = audit_match.iloc[0]

    observed_rc = int(
        audit_row[
            "is_revcomp"
        ]
    )

    if observed_rc != expected_rc:
        raise RuntimeError(
            f"{candidate_name}: rc mismatch. "
            f"expected={expected_rc}, "
            f"audit={observed_rc}"
        )

    # --------------------------------------------------------
    # Canonical coordinates and fold
    # --------------------------------------------------------

    canonical_match = canonical.loc[
        canonical[
            canonical_window_col
        ].astype(str)
        ==
        window_id
    ].copy()

    if len(canonical_match) != 1:
        raise RuntimeError(
            f"{candidate_name}: expected one canonical "
            f"metadata row; found {len(canonical_match)}"
        )

    metadata_row = canonical_match.iloc[0]

    chrom = str(
        metadata_row[
            chrom_col
        ]
    )

    if fold_col is not None:

        fold = str(
            metadata_row[
                fold_col
            ]
        )

    else:

        if chrom.startswith(
            "fold_"
        ):
            fold = chrom
        else:
            fold = (
                "fold_"
                +
                chrom
            )

    window_start = (
        int(
            metadata_row[
                start_col
            ]
        )
        if start_col is not None
        else np.nan
    )

    window_end = (
        int(
            metadata_row[
                end_col
            ]
        )
        if end_col is not None
        else np.nan
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model_file = (
        MODEL_ROOT
        /
        fold
        /
        f"seed_{SEED}"
        /
        "best_model.pt"
    )

    if not model_file.exists():
        raise FileNotFoundError(
            f"{candidate_name}: model not found:\n"
            f"{model_file}"
        )

    print(
        "Window:",
        window_id
    )

    print(
        "Region:",
        region_id
    )

    print(
        "Chromosome:",
        chrom
    )

    print(
        "LOCO fold:",
        fold
    )

    print(
        "Model:",
        model_file
    )

    print(
        "Seqlet:",
        f"{seqlet_start1}-{seqlet_end1}"
    )

    print(
        "rc:",
        bool(expected_rc)
    )

    model = FormalCNN500().to(
        DEVICE
    )

    checkpoint = torch.load(
        model_file,
        map_location=DEVICE,
        **{}
    )

    state = extract_state_dict(
        checkpoint
    )

    loading_method = load_state_robust(
        model,
        state
    )

    model.eval()

    print(
        "Model-loading method:",
        loading_method
    )

    # --------------------------------------------------------
    # WT reproduction
    # --------------------------------------------------------

    wt_logit = float(
        predict_logits(
            model,
            wt_onehot[
                None,
                ...
            ]
        )[0]
    )

    wt_prob = float(
        sigmoid(
            wt_logit
        )
    )

    prob_abs_error = abs(
        wt_prob
        -
        stored_seed123_prob
    )

    print(
        "Stored seed123 probability:",
        f"{stored_seed123_prob:.10f}"
    )

    print(
        "Direct WT logit:",
        f"{wt_logit:.10f}"
    )

    print(
        "Direct WT probability:",
        f"{wt_prob:.10f}"
    )

    print(
        "Absolute probability reproduction error:",
        f"{prob_abs_error:.3e}"
    )

    # Formal previous runs reproduced at tiny numerical error.
    # A large mismatch means the wrong fold/model/state was loaded.
    if prob_abs_error > 1e-4:
        raise RuntimeError(
            f"{candidate_name}: WT probability reproduction "
            f"failed: abs error={prob_abs_error:.6g}"
        )

    # --------------------------------------------------------
    # Saturation mutants
    # --------------------------------------------------------

    mutants, mutation_metadata = (
        generate_saturation_mutants(
            wt_onehot,
            sequence
        )
    )

    mutant_logits = predict_logits(
        model,
        mutants
    )

    mutant_probs = sigmoid(
        mutant_logits
    )

    mutation_table = (
        mutation_metadata.copy()
    )

    mutation_table.insert(
        0,
        "candidate",
        candidate_name
    )

    mutation_table.insert(
        1,
        "pattern",
        pattern
    )

    mutation_table.insert(
        2,
        "annotation",
        annotation
    )

    mutation_table.insert(
        3,
        "window_id",
        window_id
    )

    mutation_table.insert(
        4,
        "region_id",
        region_id
    )

    mutation_table.insert(
        5,
        "chrom",
        chrom
    )

    mutation_table[
        "window_start"
    ] = window_start

    mutation_table[
        "window_end"
    ] = window_end

    mutation_table[
        "fold"
    ] = fold

    mutation_table[
        "seqlet_start_1based"
    ] = seqlet_start1

    mutation_table[
        "seqlet_end_1based_inclusive"
    ] = seqlet_end1

    mutation_table[
        "is_revcomp"
    ] = expected_rc

    mutation_table[
        "in_seqlet"
    ] = (
        (
            mutation_table[
                "position_1based"
            ]
            >=
            seqlet_start1
        )
        &
        (
            mutation_table[
                "position_1based"
            ]
            <=
            seqlet_end1
        )
    ).astype(int)

    mutation_table[
        "wt_logit"
    ] = wt_logit

    mutation_table[
        "wt_probability"
    ] = wt_prob

    mutation_table[
        "mutant_logit"
    ] = mutant_logits

    mutation_table[
        "mutant_probability"
    ] = mutant_probs

    mutation_table[
        "delta_logit"
    ] = (
        mutant_logits
        -
        wt_logit
    )

    mutation_table[
        "delta_probability"
    ] = (
        mutant_probs
        -
        wt_prob
    )

    if len(
        mutation_table
    ) != 1500:
        raise RuntimeError(
            f"{candidate_name}: mutation table does not "
            "contain 1500 rows."
        )

    # --------------------------------------------------------
    # Position-level summary
    # --------------------------------------------------------

    position_summary = (
        mutation_table
        .groupby(
            [
                "candidate",
                "pattern",
                "annotation",
                "window_id",
                "region_id",
                "chrom",
                "position_0based",
                "position_1based",
                "reference_base",
                "in_seqlet",
            ],
            as_index=False
        )
        .agg(
            mean_delta_logit=(
                "delta_logit",
                "mean"
            ),
            median_delta_logit=(
                "delta_logit",
                "median"
            ),
            min_delta_logit=(
                "delta_logit",
                "min"
            ),
            max_delta_logit=(
                "delta_logit",
                "max"
            ),
            mean_delta_probability=(
                "delta_probability",
                "mean"
            ),
            min_delta_probability=(
                "delta_probability",
                "min"
            ),
        )
    )

    # Fraction of the 3 substitutions that reduce logit.
    fraction_negative = (
        mutation_table
        .assign(
            mutation_decreases_logit=(
                mutation_table[
                    "delta_logit"
                ]
                <
                0
            ).astype(float)
        )
        .groupby(
            "position_1based"
        )[
            "mutation_decreases_logit"
        ]
        .mean()
        .rename(
            "fraction_substitutions_delta_logit_lt_0"
        )
        .reset_index()
    )

    position_summary = position_summary.merge(
        fraction_negative,
        on="position_1based",
        how="left",
        validate="one_to_one"
    )

    # --------------------------------------------------------
    # DeepSHAP + ISM combined per-position table
    # --------------------------------------------------------

    shap_values = observed_shap[
        example_idx
    ]

    combined = position_summary.copy()

    combined[
        "observed_DeepSHAP_contribution"
    ] = [
        float(
            shap_values[
                pos1 - 1
            ]
        )
        for pos1 in combined[
            "position_1based"
        ]
    ]

    combined[
        "base"
    ] = [
        sequence[
            pos1 - 1
        ]
        for pos1 in combined[
            "position_1based"
        ]
    ]

    combined[
        "seqlet_start_1based"
    ] = seqlet_start1

    combined[
        "seqlet_end_1based_inclusive"
    ] = seqlet_end1

    combined[
        "is_revcomp"
    ] = expected_rc

    combined[
        "wt_logit"
    ] = wt_logit

    combined[
        "wt_probability"
    ] = wt_prob

    combined[
        "cnn_consensus_percentile"
    ] = consensus_percentile

    combined[
        "ensemble_probability"
    ] = ensemble_prob

    combined[
        "stored_seed123_probability"
    ] = stored_seed123_prob

    # --------------------------------------------------------
    # Seqlet-level audit metrics
    # --------------------------------------------------------

    seqlet_mutations = mutation_table.loc[
        mutation_table[
            "in_seqlet"
        ]
        ==
        1
    ].copy()

    outside_mutations = mutation_table.loc[
        mutation_table[
            "in_seqlet"
        ]
        ==
        0
    ].copy()

    if len(
        seqlet_mutations
    ) != 105:
        raise RuntimeError(
            f"{candidate_name}: expected "
            f"35 x 3 = 105 seqlet mutations; "
            f"found {len(seqlet_mutations)}"
        )

    if len(
        outside_mutations
    ) != 1395:
        raise RuntimeError(
            f"{candidate_name}: expected 1395 outside "
            f"mutations; found {len(outside_mutations)}"
        )

    seqlet_delta = seqlet_mutations[
        "delta_logit"
    ].to_numpy(
        dtype=float
    )

    outside_delta = outside_mutations[
        "delta_logit"
    ].to_numpy(
        dtype=float
    )

    seqlet_start0 = (
        seqlet_start1
        -
        1
    )

    seqlet_end0 = (
        seqlet_end1
    )

    raw_seqlet_sequence = sequence[
        seqlet_start0:
        seqlet_end0
    ]

    oriented_seqlet_sequence = (
        reverse_complement(
            raw_seqlet_sequence
        )
        if expected_rc
        else raw_seqlet_sequence
    )

    audit_pwm_similarity = float(
        audit_row[
            "ic_weighted_pwm_probability"
        ]
    )

    audit_weighted_identity = float(
        audit_row[
            "ic_weighted_consensus_identity"
        ]
    )

    audit_positive_shap = float(
        audit_row[
            "positive_DeepSHAP_mass"
        ]
    )

    prediction_audit_rows.append(
        {
            "candidate":
                candidate_name,

            "pattern":
                pattern,

            "annotation":
                annotation,

            "window_id":
                window_id,

            "region_id":
                region_id,

            "chrom":
                chrom,

            "window_start":
                window_start,

            "window_end":
                window_end,

            "fold":
                fold,

            "seqlet_start_1based":
                seqlet_start1,

            "seqlet_end_1based_inclusive":
                seqlet_end1,

            "is_revcomp":
                expected_rc,

            "raw_seqlet_sequence":
                raw_seqlet_sequence,

            "TFMoDISco_oriented_sequence":
                oriented_seqlet_sequence,

            "PWM_similarity":
                audit_pwm_similarity,

            "weighted_consensus_identity":
                audit_weighted_identity,

            "positive_DeepSHAP_mass":
                audit_positive_shap,

            "cnn_consensus_percentile":
                consensus_percentile,

            "ensemble_probability":
                ensemble_prob,

            "stored_seed123_probability":
                stored_seed123_prob,

            "direct_wt_logit":
                wt_logit,

            "direct_wt_probability":
                wt_prob,

            "wt_probability_abs_error":
                prob_abs_error,

            "n_total_mutations":
                len(
                    mutation_table
                ),

            "n_seqlet_mutations":
                len(
                    seqlet_mutations
                ),

            "seqlet_mean_delta_logit":
                float(
                    np.mean(
                        seqlet_delta
                    )
                ),

            "seqlet_median_delta_logit":
                float(
                    np.median(
                        seqlet_delta
                    )
                ),

            "seqlet_min_delta_logit":
                float(
                    np.min(
                        seqlet_delta
                    )
                ),

            "seqlet_max_delta_logit":
                float(
                    np.max(
                        seqlet_delta
                    )
                ),

            "seqlet_fraction_delta_logit_lt_0":
                float(
                    np.mean(
                        seqlet_delta
                        <
                        0
                    )
                ),

            "outside_mean_delta_logit":
                float(
                    np.mean(
                        outside_delta
                    )
                ),

            "outside_median_delta_logit":
                float(
                    np.median(
                        outside_delta
                    )
                ),

            "outside_fraction_delta_logit_lt_0":
                float(
                    np.mean(
                        outside_delta
                        <
                        0
                    )
                ),

            "model_loading_method":
                loading_method,
        }
    )

    exemplar_rows.append(
        {
            "candidate":
                candidate_name,

            "pattern":
                pattern,

            "annotation":
                annotation,

            "window_id":
                window_id,

            "region_id":
                region_id,

            "example_idx":
                example_idx,

            "chrom":
                chrom,

            "window_start":
                window_start,

            "window_end":
                window_end,

            "fold":
                fold,

            "seqlet_start_1based":
                seqlet_start1,

            "seqlet_end_1based_inclusive":
                seqlet_end1,

            "is_revcomp":
                expected_rc,

            "raw_seqlet_sequence":
                raw_seqlet_sequence,

            "TFMoDISco_oriented_sequence":
                oriented_seqlet_sequence,

            "PWM_similarity":
                audit_pwm_similarity,

            "weighted_consensus_identity":
                audit_weighted_identity,

            "positive_DeepSHAP_mass":
                audit_positive_shap,

            "cnn_consensus_percentile":
                consensus_percentile,

            "ensemble_probability":
                ensemble_prob,

            "seed123_probability":
                stored_seed123_prob,
        }
    )

    all_mutation_tables.append(
        mutation_table
    )

    all_position_tables.append(
        position_summary
    )

    all_combined_position_tables.append(
        combined
    )

    # --------------------------------------------------------
    # Console result
    # --------------------------------------------------------

    print()
    print(
        "PWM similarity:",
        f"{audit_pwm_similarity:.6f}"
    )

    print(
        "Weighted consensus identity:",
        f"{audit_weighted_identity:.6f}"
    )

    print(
        "Positive DeepSHAP mass:",
        f"{audit_positive_shap:.6f}"
    )

    print()
    print(
        "WT logit:",
        f"{wt_logit:.6f}"
    )

    print(
        "WT probability:",
        f"{wt_prob:.10f}"
    )

    print()
    print(
        "Seqlet mutations:",
        len(
            seqlet_mutations
        )
    )

    print(
        "Seqlet mean delta-logit:",
        f"{np.mean(seqlet_delta):.6f}"
    )

    print(
        "Seqlet median delta-logit:",
        f"{np.median(seqlet_delta):.6f}"
    )

    print(
        "Seqlet min delta-logit:",
        f"{np.min(seqlet_delta):.6f}"
    )

    print(
        "Seqlet max delta-logit:",
        f"{np.max(seqlet_delta):.6f}"
    )

    print(
        "Seqlet fraction delta-logit < 0:",
        f"{np.mean(seqlet_delta < 0):.6f}"
    )

    print(
        "Outside mean delta-logit:",
        f"{np.mean(outside_delta):.6f}"
    )

    print(
        "Outside median delta-logit:",
        f"{np.median(outside_delta):.6f}"
    )

    print()

    strongest = (
        seqlet_mutations
        .sort_values(
            "delta_logit",
            ascending=True
        )
        .head(10)
    )

    print(
        "Strongest seqlet-disrupting substitutions:"
    )

    print(
        strongest[
            [
                "position_1based",
                "reference_base",
                "alternative_base",
                "delta_logit",
            ]
        ].to_string(
            index=False
        )
    )


# ============================================================
# Combine and save
# ============================================================

all_mutations = pd.concat(
    all_mutation_tables,
    axis=0,
    ignore_index=True
)

all_positions = pd.concat(
    all_position_tables,
    axis=0,
    ignore_index=True
)

combined_positions = pd.concat(
    all_combined_position_tables,
    axis=0,
    ignore_index=True
)

exemplars = pd.DataFrame(
    exemplar_rows
)

prediction_audit = pd.DataFrame(
    prediction_audit_rows
)


# ------------------------------------------------------------
# Main output files
# ------------------------------------------------------------

EXEMPLAR_OUT = (
    OUTDIR
    / "Fig2G_refined_exemplars.tsv"
)

MUTATION_OUT = (
    OUTDIR
    / "Fig2G_refined_seed123_saturation_ISM_all_mutations.tsv"
)

POSITION_OUT = (
    OUTDIR
    / "Fig2G_refined_seed123_saturation_ISM_position_summary.tsv"
)

COMBINED_OUT = (
    OUTDIR
    / "Fig2G_refined_DeepSHAP_ISM_combined_position_table.tsv"
)

AUDIT_OUT = (
    OUTDIR
    / "Fig2G_refined_seed123_ISM_prediction_and_seqlet_audit.tsv"
)


exemplars.to_csv(
    EXEMPLAR_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)

all_mutations.to_csv(
    MUTATION_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)

all_positions.to_csv(
    POSITION_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)

combined_positions.to_csv(
    COMBINED_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)

prediction_audit.to_csv(
    AUDIT_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


# ============================================================
# Also write one mutation table per candidate
# ============================================================

for candidate_name in exemplars[
    "candidate"
]:

    safe_name = (
        str(candidate_name)
        .replace("/", "-")
        .replace(" ", "_")
    )

    sub = all_mutations.loc[
        all_mutations[
            "candidate"
        ]
        ==
        candidate_name
    ]

    sub.to_csv(
        OUTDIR
        /
        (
            f"{safe_name}_"
            "seed123_saturation_ISM_all_mutations.tsv"
        ),
        sep="\t",
        index=False,
        float_format="%.10g"
    )


# ============================================================
# Final compact comparison
# ============================================================

comparison_columns = [
    "candidate",
    "window_id",
    "seqlet_start_1based",
    "seqlet_end_1based_inclusive",
    "is_revcomp",
    "PWM_similarity",
    "weighted_consensus_identity",
    "positive_DeepSHAP_mass",
    "cnn_consensus_percentile",
    "stored_seed123_probability",
    "seqlet_mean_delta_logit",
    "seqlet_median_delta_logit",
    "seqlet_min_delta_logit",
    "seqlet_fraction_delta_logit_lt_0",
    "outside_mean_delta_logit",
    "outside_median_delta_logit",
]

comparison = (
    prediction_audit[
        comparison_columns
    ]
    .copy()
)

COMPARISON_OUT = (
    OUTDIR
    / "Fig2G_refined_candidate_comparison.tsv"
)

comparison.to_csv(
    COMPARISON_OUT,
    sep="\t",
    index=False,
    float_format="%.10g"
)


print()
print("=" * 96)
print("REFINED SATURATION ISM COMPLETE")
print("=" * 96)

print()
print(
    comparison.to_string(
        index=False
    )
)

print()
print("Outputs:")
print(" ", EXEMPLAR_OUT)
print(" ", MUTATION_OUT)
print(" ", POSITION_OUT)
print(" ", COMBINED_OUT)
print(" ", AUDIT_OUT)
print(" ", COMPARISON_OUT)

print("=" * 96)
