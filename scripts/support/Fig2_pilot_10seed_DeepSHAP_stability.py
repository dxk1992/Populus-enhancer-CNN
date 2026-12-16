#!/usr/bin/env python3

# Expected cohort size is recorded in the supplied input manifest configuration.
from pathlib import Path as _InputPath
import json as _input_json
EXPECTED_POSITIVE_REGIONS = int(_input_json.loads(
    _InputPath("input/binary_input_config.json").read_text()
)["formal_positive_regions"])


import os
import re
import random
from itertools import combinations

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

import shap

from scipy.stats import spearmanr


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = (
    os.getcwd()
)

REPRESENTATIVE_FILE = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "01_representative_windows",
    "Fig2_enhancer_like_consensus_top1_windows.tsv",
)

WINDOW_MASTER_FILE = os.path.join(
    PROJECT_ROOT,
    "input",
    "dl_input",
    "all_windows.tsv",
)

GENOME_FASTA = os.path.join(
    PROJECT_ROOT,
    "input",
    "ref",
    "Potra02.fa",
)

MODEL_ROOT = os.path.join(
    PROJECT_ROOT,
    "results",
    "dl_binary_enhancer_like_vs_inactive_leave_one_chr_out",
)

OUTDIR = os.path.join(
    PROJECT_ROOT,
    "results",
    "deep_learning_sequence_grammar",
    "Fig2_10seed_consensus_interpretation",
    "02_DeepSHAP_10seed_pilot",
)

os.makedirs(
    OUTDIR,
    exist_ok=True,
)


# ============================================================
# Fixed analysis parameters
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

N_DECILES = 10

N_PER_DECILE = 10

N_BACKGROUND = 100

PILOT_RANDOM_SEED = 20260904

TOP_POSITION_FRACTION = 0.05

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# Output files
# ============================================================

PILOT_WINDOWS_OUT = os.path.join(
    OUTDIR,
    "Fig2_DeepSHAP_pilot_100_windows.tsv",
)

BASE_CONTRIB_OUT = os.path.join(
    OUTDIR,
    "Fig2_DeepSHAP_pilot_base_contributions_10seed.npz",
)

SEED_PAIR_OUT = os.path.join(
    OUTDIR,
    "Fig2_DeepSHAP_pilot_seed_pair_stability.tsv",
)

WINDOW_SUMMARY_OUT = os.path.join(
    OUTDIR,
    "Fig2_DeepSHAP_pilot_window_stability_summary.tsv",
)

DECILE_SUMMARY_OUT = os.path.join(
    OUTDIR,
    "Fig2_DeepSHAP_pilot_decile_summary.tsv",
)

OVERALL_SUMMARY_OUT = os.path.join(
    OUTDIR,
    "Fig2_DeepSHAP_pilot_overall_summary.tsv",
)


# ============================================================
# CNN architecture
#
# Kept identical to the existing SHAP script.
# ============================================================

class BinaryCNN(nn.Module):

    def __init__(self):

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
                2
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
                2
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

            nn.AdaptiveMaxPool1d(
                1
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
        x,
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


class ShapOutputWrapper(nn.Module):

    def __init__(
        self,
        model,
    ):

        super().__init__()

        self.model = model


    def forward(
        self,
        x,
    ):

        y = self.model(
            x
        )

        if y.dim() == 1:

            y = y.unsqueeze(
                1
            )

        return y


# ============================================================
# Sequence utilities
#
# Intentionally retained from the existing formal SHAP script.
# ============================================================

BASE_TO_IDX = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}


def read_fasta_by_chr(
    fasta,
):

    seqs = {}

    name = None

    chunks = []

    with open(
        fasta
    ) as f:

        for line in f:

            line = line.rstrip()

            if not line:

                continue

            if line.startswith(
                ">"
            ):

                if name is not None:

                    seqs[
                        name
                    ] = "".join(
                        chunks
                    ).upper()

                name = (
                    line[
                        1:
                    ]
                    .split()[0]
                )

                chunks = []

            else:

                chunks.append(
                    line.strip()
                )

        if name is not None:

            seqs[
                name
            ] = "".join(
                chunks
            ).upper()

    return seqs


def clean_seq(
    seq,
):

    seq = seq.upper()

    seq = re.sub(
        "[^ACGT]",
        "N",
        seq,
    )

    return seq


def one_hot_encode(
    seq,
):

    seq = clean_seq(
        seq
    )

    arr = np.zeros(
        (
            4,
            len(seq),
        ),
        dtype=np.float32,
    )

    for i, base in enumerate(
        seq
    ):

        if base in BASE_TO_IDX:

            arr[
                BASE_TO_IDX[
                    base
                ],
                i,
            ] = 1.0

    return arr


def dinuc_shuffle(
    seq,
):

    seq = clean_seq(
        seq
    )

    if len(
        seq
    ) <= 2:

        return seq

    edges = {}

    for a, b in zip(
        seq[:-1],
        seq[1:],
    ):

        if a not in edges:

            edges[
                a
            ] = []

        edges[
            a
        ].append(
            b
        )

    for k in edges:

        random.shuffle(
            edges[
                k
            ]
        )

    start = seq[
        0
    ]

    out = [
        start
    ]

    current = start

    for _ in range(
        len(seq) - 1
    ):

        if (
            current in edges
            and
            len(
                edges[
                    current
                ]
            ) > 0
        ):

            nxt = (
                edges[
                    current
                ]
                .pop()
            )

        else:

            nxt = random.choice(
                [
                    "A",
                    "C",
                    "G",
                    "T",
                ]
            )

        out.append(
            nxt
        )

        current = nxt

    return "".join(
        out
    )


def make_background_fixed(
    seq,
    n_background,
    background_seed,
):

    # Preserve global Python random state
    old_state = random.getstate()

    random.seed(
        int(
            background_seed
        )
    )

    backgrounds = []

    for _ in range(
        n_background
    ):

        backgrounds.append(
            one_hot_encode(
                dinuc_shuffle(
                    seq
                )
            )
        )

    random.setstate(
        old_state
    )

    return np.stack(
        backgrounds,
        axis=0,
    )


# ============================================================
# Model utilities
# ============================================================

def get_model_file(
    fold,
    seed,
):

    model_file = os.path.join(
        MODEL_ROOT,
        fold,
        f"seed_{seed}",
        "best_model.pt",
    )

    if not os.path.exists(
        model_file
    ):

        raise FileNotFoundError(
            model_file
        )

    return model_file


def load_model(
    model_file,
    device,
):

    model = BinaryCNN()

    state = torch.load(
        model_file,
        map_location=device,
    )

    if (
        isinstance(
            state,
            dict,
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
            dict,
        )
        and
        "state_dict"
        in state
    ):

        state = state[
            "state_dict"
        ]

    new_state = {}

    for k, v in state.items():

        kk = k

        if kk.startswith(
            "module."
        ):

            kk = kk.replace(
                "module.",
                "",
                1,
            )

        if kk.startswith(
            "model."
        ):

            kk = kk.replace(
                "model.",
                "",
                1,
            )

        new_state[
            kk
        ] = v

    model.load_state_dict(
        new_state,
        strict=True,
    )

    model.to(
        device
    )

    model.eval()

    return model


# ============================================================
# SHAP utilities
# ============================================================

def normalize_shap_array(
    shap_values,
):

    if isinstance(
        shap_values,
        list,
    ):

        shap_arr = shap_values[
            0
        ]

    else:

        shap_arr = shap_values

    shap_arr = np.asarray(
        shap_arr
    )

    if shap_arr.ndim == 4:

        shap_arr = shap_arr[
            0,
            :,
            :,
            0,
        ]

    elif shap_arr.ndim == 3:

        shap_arr = shap_arr[
            0
        ]

    else:

        raise ValueError(
            "Unexpected SHAP shape: "
            f"{shap_arr.shape}"
        )

    return shap_arr.astype(
        np.float32
    )


def actual_base_contrib(
    shap_arr,
    onehot_arr,
):

    return (
        shap_arr
        *
        onehot_arr
    ).sum(
        axis=0
    )


# ============================================================
# Statistical utilities
# ============================================================

def safe_spearman(
    x,
    y,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    if (
        np.std(
            x
        ) == 0
        or
        np.std(
            y
        ) == 0
    ):

        return np.nan

    return float(
        spearmanr(
            x,
            y,
        ).statistic
    )


def top_abs_position_set(
    x,
    fraction=0.05,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    k = max(
        1,
        int(
            np.ceil(
                len(x)
                *
                fraction
            )
        ),
    )

    order = np.argsort(
        -np.abs(
            x
        )
    )

    return set(
        order[
            :k
        ].tolist()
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

    return (
        len(
            a
            &
            b
        )
        /
        len(
            union
        )
    )


def signed_agreement_top_union(
    x,
    y,
    fraction=0.05,
):

    sx = top_abs_position_set(
        x,
        fraction=fraction,
    )

    sy = top_abs_position_set(
        y,
        fraction=fraction,
    )

    pos = sorted(
        sx
        |
        sy
    )

    if len(
        pos
    ) == 0:

        return np.nan

    xx = np.asarray(
        x
    )[
        pos
    ]

    yy = np.asarray(
        y
    )[
        pos
    ]

    return float(
        np.mean(
            np.sign(
                xx
            )
            ==
            np.sign(
                yy
            )
        )
    )


# ============================================================
# Read formal representative-window master
# ============================================================

print()
print("=" * 80)
print("FIG2 10-SEED DEEPSHAP ATTRIBUTION STABILITY PILOT")
print("=" * 80)

print()
print("Device:", DEVICE)


rep = pd.read_csv(
    REPRESENTATIVE_FILE,
    sep="\t",
)


required_rep = [
    "seq_id",
    "region_id",
    "fold",
    "heldout_chr",
    "cnn_ensemble_prob",
    "cnn_consensus_percentile",
    "cnn_seed_percentile_sd",
]


missing = [
    x
    for x in required_rep
    if x not in rep.columns
]


if missing:

    raise ValueError(
        "Representative master missing columns: "
        +
        ", ".join(
            missing
        )
    )


if len(
    rep
) != EXPECTED_POSITIVE_REGIONS:

    raise ValueError(
        "Expected the full set of representative windows, "
        f"found {len(rep)}"
    )


if rep[
    "region_id"
].duplicated().any():

    raise ValueError(
        "Representative master contains duplicated regions."
    )


# ============================================================
# Read original window coordinates
# ============================================================

windows = pd.read_csv(
    WINDOW_MASTER_FILE,
    sep="\t",
)


required_windows = [
    "window_id",
    "region_id",
    "chr",
    "window_start",
    "window_end",
]


missing = [
    x
    for x in required_windows
    if x not in windows.columns
]


if missing:

    raise ValueError(
        "all_windows.tsv missing columns: "
        +
        ", ".join(
            missing
        )
    )


windows[
    "window_id"
] = windows[
    "window_id"
].astype(
    str
)


rep[
    "seq_id"
] = rep[
    "seq_id"
].astype(
    str
)


# ============================================================
# Join genomic coordinates
#
# seq_id in the 10-seed score table corresponds to window_id.
# ============================================================

coord = windows[
    [
        "window_id",
        "region_id",
        "chr",
        "window_start",
        "window_end",
    ]
].copy()


coord = coord.rename(
    columns={
        "region_id":
            "region_id_from_window_master",
    }
)


dat = rep.merge(
    coord,
    left_on="seq_id",
    right_on="window_id",
    how="left",
    validate="one_to_one",
)


# ============================================================
# Coordinate QC
# ============================================================

if dat[
    "window_id"
].isna().any():

    bad = dat.loc[
        dat[
            "window_id"
        ].isna(),
        "seq_id",
    ].head(
        20
    ).tolist()

    raise RuntimeError(
        "Representative windows missing from all_windows.tsv. "
        "Examples: "
        +
        ", ".join(
            bad
        )
    )


region_mismatch = (
    dat[
        "region_id"
    ].astype(
        str
    )
    !=
    dat[
        "region_id_from_window_master"
    ].astype(
        str
    )
)


if region_mismatch.any():

    bad = dat.loc[
        region_mismatch,
        [
            "seq_id",
            "region_id",
            "region_id_from_window_master",
        ],
    ].head(
        20
    )

    raise RuntimeError(
        "Region ID mismatch after coordinate join:\n"
        +
        bad.to_string(
            index=False
        )
    )


dat[
    "window_length"
] = (
    pd.to_numeric(
        dat[
            "window_end"
        ]
    )
    -
    pd.to_numeric(
        dat[
            "window_start"
        ]
    )
)


if not (
    dat[
        "window_length"
    ]
    == 500
).all():

    bad = dat.loc[
        dat[
            "window_length"
        ]
        != 500,
        [
            "seq_id",
            "chr",
            "window_start",
            "window_end",
            "window_length",
        ],
    ].head(
        20
    )

    raise RuntimeError(
        "Non-500-bp representative windows detected:\n"
        +
        bad.to_string(
            index=False
        )
    )


if not (
    dat[
        "heldout_chr"
    ].astype(
        str
    )
    ==
    dat[
        "chr"
    ].astype(
        str
    )
).all():

    bad = dat.loc[
        dat[
            "heldout_chr"
        ].astype(
            str
        )
        !=
        dat[
            "chr"
        ].astype(
            str
        ),
        [
            "seq_id",
            "heldout_chr",
            "chr",
            "fold",
        ],
    ].head(
        20
    )

    raise RuntimeError(
        "heldout_chr != genomic chr:\n"
        +
        bad.to_string(
            index=False
        )
    )


# ============================================================
# Check all 190 formal models
# ============================================================

missing_models = []


for chrom in sorted(
    dat[
        "heldout_chr"
    ].unique()
):

    fold = (
        dat.loc[
            dat[
                "heldout_chr"
            ]
            ==
            chrom,
            "fold",
        ]
        .iloc[
            0
        ]
    )

    for seed in SEEDS:

        model_file = get_model_file(
            fold,
            seed,
        )

        if not os.path.exists(
            model_file
        ):

            missing_models.append(
                model_file
            )


if missing_models:

    raise RuntimeError(
        "Missing formal CNN models:\n"
        +
        "\n".join(
            missing_models
        )
    )


# ============================================================
# Consensus-score deciles
# ============================================================

dat[
    "consensus_decile"
] = (
    pd.qcut(
        dat[
            "cnn_consensus_percentile"
        ],
        q=N_DECILES,
        labels=False,
        duplicates="drop",
    )
    +
    1
)


observed_deciles = sorted(
    dat[
        "consensus_decile"
    ]
    .dropna()
    .astype(
        int
    )
    .unique()
    .tolist()
)


if observed_deciles != list(
    range(
        1,
        11,
    )
):

    raise RuntimeError(
        "Expected 10 consensus-score deciles, found: "
        +
        str(
            observed_deciles
        )
    )


# ============================================================
# Deterministic 10-per-decile sample
# ============================================================

pilot_parts = []


for decile in range(
    1,
    11,
):

    current = dat.loc[
        dat[
            "consensus_decile"
        ]
        ==
        decile
    ].copy()

    if len(
        current
    ) < N_PER_DECILE:

        raise RuntimeError(
            f"Decile {decile} contains fewer than "
            f"{N_PER_DECILE} windows."
        )

    sampled = current.sample(
        n=N_PER_DECILE,
        random_state=(
            PILOT_RANDOM_SEED
            +
            decile
        ),
        replace=False,
    )

    pilot_parts.append(
        sampled
    )


pilot = pd.concat(
    pilot_parts,
    ignore_index=True,
)


pilot = pilot.sort_values(
    [
        "consensus_decile",
        "cnn_consensus_percentile",
        "seq_id",
    ]
).reset_index(
    drop=True
)


if len(
    pilot
) != 100:

    raise RuntimeError(
        f"Expected 100 pilot windows, found {len(pilot)}"
    )


pilot.to_csv(
    PILOT_WINDOWS_OUT,
    sep="\t",
    index=False,
)


print()
print(
    "Pilot windows:",
    len(
        pilot
    ),
)

print(
    "Consensus score range:",
    f"{pilot['cnn_consensus_percentile'].min():.4f}",
    "-",
    f"{pilot['cnn_consensus_percentile'].max():.4f}",
)


# ============================================================
# Read genome
# ============================================================

print()
print("Reading genome FASTA...")

genome = read_fasta_by_chr(
    GENOME_FASTA
)


# ============================================================
# Allocate output arrays
#
# Dimensions:
# window x seed x channel x position
# window x seed x position
# ============================================================

n_windows = len(
    pilot
)

n_seeds = len(
    SEEDS
)

sequence_length = 500


all_channel_shap = np.zeros(
    (
        n_windows,
        n_seeds,
        4,
        sequence_length,
    ),
    dtype=np.float32,
)


all_base_contrib = np.zeros(
    (
        n_windows,
        n_seeds,
        sequence_length,
    ),
    dtype=np.float32,
)


all_raw_logits = np.zeros(
    (
        n_windows,
        n_seeds,
    ),
    dtype=np.float32,
)


all_sequences = []


# ============================================================
# Run DeepSHAP
#
# CRITICAL:
# For a given window, the same background tensor is reused
# across all 10 independently initialized CNNs.
# ============================================================

device = torch.device(
    DEVICE
)


for window_index, row in pilot.iterrows():

    seq_id = str(
        row[
            "seq_id"
        ]
    )

    fold = str(
        row[
            "fold"
        ]
    )

    chrom = str(
        row[
            "chr"
        ]
    )

    start = int(
        row[
            "window_start"
        ]
    )

    end = int(
        row[
            "window_end"
        ]
    )

    seq = genome[
        chrom
    ][
        start:end
    ].upper()

    seq = clean_seq(
        seq
    )


    if len(
        seq
    ) != 500:

        raise RuntimeError(
            f"{seq_id}: sequence length is {len(seq)}, not 500."
        )


    x_np = one_hot_encode(
        seq
    )


    # One deterministic, window-specific background set.
    #
    # Importantly, it is generated ONCE here and then reused
    # for all 10 seeds.

    background_seed = (
        PILOT_RANDOM_SEED
        +
        window_index
        *
        1009
    )


    bg_np = make_background_fixed(
        seq,
        n_background=N_BACKGROUND,
        background_seed=background_seed,
    )


    x = torch.tensor(
        x_np[
            None,
            :,
            :,
        ],
        dtype=torch.float32,
        device=device,
    )


    bg = torch.tensor(
        bg_np,
        dtype=torch.float32,
        device=device,
    )


    all_sequences.append(
        seq
    )


    print()
    print(
        f"[{window_index + 1:3d}/{n_windows}] "
        f"{seq_id} "
        f"{fold} "
        f"decile={int(row['consensus_decile'])} "
        f"consensus={row['cnn_consensus_percentile']:.4f}"
    )


    for seed_index, seed in enumerate(
        SEEDS
    ):

        model_file = get_model_file(
            fold,
            seed,
        )


        model = load_model(
            model_file,
            device,
        )


        # Raw CNN logit for audit

        with torch.no_grad():

            raw_logit = float(
                model(
                    x
                )
                .detach()
                .cpu()
                .numpy()
                .reshape(
                    -1
                )[
                    0
                ]
            )


        all_raw_logits[
            window_index,
            seed_index,
        ] = raw_logit


        shap_model = ShapOutputWrapper(
            model
        )

        shap_model.eval()


        explainer = shap.DeepExplainer(
            shap_model,
            bg,
        )


        shap_values = explainer.shap_values(
            x
        )


        shap_arr = normalize_shap_array(
            shap_values
        )


        if shap_arr.shape != (
            4,
            500,
        ):

            raise RuntimeError(
                f"{seq_id}, seed {seed}: "
                f"unexpected SHAP shape "
                f"{shap_arr.shape}"
            )


        contrib = actual_base_contrib(
            shap_arr,
            x_np,
        ).astype(
            np.float32
        )


        all_channel_shap[
            window_index,
            seed_index,
            :,
            :,
        ] = shap_arr


        all_base_contrib[
            window_index,
            seed_index,
            :,
        ] = contrib


        print(
            f"    seed={seed:<10d} "
            f"logit={raw_logit: .4f} "
            f"absSHAP={np.abs(contrib).sum():.4f}"
        )


        del explainer
        del shap_model
        del model

        if DEVICE == "cuda":

            torch.cuda.empty_cache()


# ============================================================
# Save raw attribution arrays before statistics
# ============================================================

np.savez_compressed(
    BASE_CONTRIB_OUT,

    window_ids=pilot[
        "seq_id"
    ].astype(
        str
    ).to_numpy(),

    region_ids=pilot[
        "region_id"
    ].astype(
        str
    ).to_numpy(),

    folds=pilot[
        "fold"
    ].astype(
        str
    ).to_numpy(),

    heldout_chr=pilot[
        "heldout_chr"
    ].astype(
        str
    ).to_numpy(),

    consensus_decile=pilot[
        "consensus_decile"
    ].astype(
        int
    ).to_numpy(),

    consensus_percentile=pilot[
        "cnn_consensus_percentile"
    ].astype(
        float
    ).to_numpy(),

    seeds=np.asarray(
        SEEDS,
        dtype=np.int64,
    ),

    sequences=np.asarray(
        all_sequences,
    ),

    raw_logits=all_raw_logits,

    channel_shap=all_channel_shap,

    base_contrib=all_base_contrib,
)


# ============================================================
# Pairwise seed stability
# ============================================================

pair_rows = []


for i, row in pilot.iterrows():

    current = all_base_contrib[
        i,
        :,
        :,
    ]


    for s1, s2 in combinations(
        range(
            n_seeds
        ),
        2,
    ):

        x = current[
            s1
        ]

        y = current[
            s2
        ]


        rho = safe_spearman(
            x,
            y,
        )


        top_x = top_abs_position_set(
            x,
            fraction=TOP_POSITION_FRACTION,
        )

        top_y = top_abs_position_set(
            y,
            fraction=TOP_POSITION_FRACTION,
        )


        top_jaccard = jaccard(
            top_x,
            top_y,
        )


        sign_agreement = signed_agreement_top_union(
            x,
            y,
            fraction=TOP_POSITION_FRACTION,
        )


        pair_rows.append(
            {
                "seq_id":
                    row[
                        "seq_id"
                    ],

                "region_id":
                    row[
                        "region_id"
                    ],

                "fold":
                    row[
                        "fold"
                    ],

                "heldout_chr":
                    row[
                        "heldout_chr"
                    ],

                "consensus_decile":
                    int(
                        row[
                            "consensus_decile"
                        ]
                    ),

                "cnn_consensus_percentile":
                    float(
                        row[
                            "cnn_consensus_percentile"
                        ]
                    ),

                "cnn_seed_percentile_sd":
                    float(
                        row[
                            "cnn_seed_percentile_sd"
                        ]
                    ),

                "seed1":
                    SEEDS[
                        s1
                    ],

                "seed2":
                    SEEDS[
                        s2
                    ],

                "attribution_spearman":
                    rho,

                "top5pct_position_jaccard":
                    top_jaccard,

                "top5pct_signed_agreement":
                    sign_agreement,
            }
        )


pair_df = pd.DataFrame(
    pair_rows
)


pair_df.to_csv(
    SEED_PAIR_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Window-level summaries
# ============================================================

window_rows = []


for i, row in pilot.iterrows():

    pair_current = pair_df.loc[
        pair_df[
            "seq_id"
        ]
        ==
        row[
            "seq_id"
        ]
    ]


    current = all_base_contrib[
        i,
        :,
        :,
    ]


    mean_contrib = np.mean(
        current,
        axis=0,
    )


    median_contrib = np.median(
        current,
        axis=0,
    )


    mean_vs_median_rho = safe_spearman(
        mean_contrib,
        median_contrib,
    )


    abs_attr_per_seed = np.sum(
        np.abs(
            current
        ),
        axis=1,
    )


    window_rows.append(
        {
            "seq_id":
                row[
                    "seq_id"
                ],

            "region_id":
                row[
                    "region_id"
                ],

            "fold":
                row[
                    "fold"
                ],

            "heldout_chr":
                row[
                    "heldout_chr"
                ],

            "consensus_decile":
                int(
                    row[
                        "consensus_decile"
                    ]
                ),

            "cnn_consensus_percentile":
                float(
                    row[
                        "cnn_consensus_percentile"
                    ]
                ),

            "cnn_ensemble_prob":
                float(
                    row[
                        "cnn_ensemble_prob"
                    ]
                ),

            "cnn_seed_percentile_sd":
                float(
                    row[
                        "cnn_seed_percentile_sd"
                    ]
                ),

            "median_pairwise_attribution_spearman":
                pair_current[
                    "attribution_spearman"
                ].median(),

            "min_pairwise_attribution_spearman":
                pair_current[
                    "attribution_spearman"
                ].min(),

            "median_top5pct_position_jaccard":
                pair_current[
                    "top5pct_position_jaccard"
                ].median(),

            "median_top5pct_signed_agreement":
                pair_current[
                    "top5pct_signed_agreement"
                ].median(),

            "mean_vs_median_consensus_spearman":
                mean_vs_median_rho,

            "mean_abs_attribution_sum":
                float(
                    np.mean(
                        abs_attr_per_seed
                    )
                ),

            "sd_abs_attribution_sum":
                float(
                    np.std(
                        abs_attr_per_seed,
                        ddof=1,
                    )
                ),
        }
    )


window_df = pd.DataFrame(
    window_rows
)


window_df.to_csv(
    WINDOW_SUMMARY_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Decile summary
# ============================================================

decile_summary = (
    window_df.groupby(
        "consensus_decile",
        as_index=False,
    )
    .agg(

        n_windows=(
            "seq_id",
            "size",
        ),

        median_consensus_percentile=(
            "cnn_consensus_percentile",
            "median",
        ),

        median_prediction_seed_sd=(
            "cnn_seed_percentile_sd",
            "median",
        ),

        median_attribution_spearman=(
            "median_pairwise_attribution_spearman",
            "median",
        ),

        median_top5pct_jaccard=(
            "median_top5pct_position_jaccard",
            "median",
        ),

        median_signed_agreement=(
            "median_top5pct_signed_agreement",
            "median",
        ),

        median_mean_vs_median_rho=(
            "mean_vs_median_consensus_spearman",
            "median",
        ),
    )
)


decile_summary.to_csv(
    DECILE_SUMMARY_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Overall summary
# ============================================================

prediction_vs_attribution_rho = safe_spearman(

    window_df[
        "cnn_consensus_percentile"
    ],

    window_df[
        "median_pairwise_attribution_spearman"
    ],
)


prediction_sd_vs_attribution_rho = safe_spearman(

    window_df[
        "cnn_seed_percentile_sd"
    ],

    window_df[
        "median_pairwise_attribution_spearman"
    ],
)


overall = pd.DataFrame(
    [
        {
            "n_windows":
                len(
                    window_df
                ),

            "n_seeds":
                len(
                    SEEDS
                ),

            "seed_pairs_per_window":
                int(
                    len(
                        list(
                            combinations(
                                SEEDS,
                                2,
                            )
                        )
                    )
                ),

            "n_background":
                N_BACKGROUND,

            "median_window_pairwise_attribution_spearman":
                window_df[
                    "median_pairwise_attribution_spearman"
                ].median(),

            "q25_window_pairwise_attribution_spearman":
                window_df[
                    "median_pairwise_attribution_spearman"
                ].quantile(
                    0.25
                ),

            "q75_window_pairwise_attribution_spearman":
                window_df[
                    "median_pairwise_attribution_spearman"
                ].quantile(
                    0.75
                ),

            "median_window_top5pct_position_jaccard":
                window_df[
                    "median_top5pct_position_jaccard"
                ].median(),

            "median_window_signed_agreement":
                window_df[
                    "median_top5pct_signed_agreement"
                ].median(),

            "median_mean_vs_median_consensus_spearman":
                window_df[
                    "mean_vs_median_consensus_spearman"
                ].median(),

            "Spearman_consensus_score_vs_attribution_stability":
                prediction_vs_attribution_rho,

            "Spearman_prediction_seedSD_vs_attribution_stability":
                prediction_sd_vs_attribution_rho,
        }
    ]
)


overall.to_csv(
    OVERALL_SUMMARY_OUT,
    sep="\t",
    index=False,
)


# ============================================================
# Console summary
# ============================================================

print()
print("=" * 80)
print("PILOT SUMMARY")
print("=" * 80)

print(
    "Pilot windows:",
    len(
        window_df
    ),
)

print(
    "Seeds:",
    len(
        SEEDS
    ),
)

print(
    "Median window pairwise attribution Spearman:",
    f"{window_df['median_pairwise_attribution_spearman'].median():.4f}",
)

print(
    "Median top-5% position Jaccard:",
    f"{window_df['median_top5pct_position_jaccard'].median():.4f}",
)

print(
    "Median top-5% signed agreement:",
    f"{window_df['median_top5pct_signed_agreement'].median():.4f}",
)

print(
    "Median mean-vs-median attribution Spearman:",
    f"{window_df['mean_vs_median_consensus_spearman'].median():.4f}",
)

print(
    "Consensus score vs attribution stability rho:",
    f"{prediction_vs_attribution_rho:.4f}",
)

print(
    "Prediction seed-SD vs attribution stability rho:",
    f"{prediction_sd_vs_attribution_rho:.4f}",
)

print()
print("Outputs:")

for path in [
    PILOT_WINDOWS_OUT,
    BASE_CONTRIB_OUT,
    SEED_PAIR_OUT,
    WINDOW_SUMMARY_OUT,
    DECILE_SUMMARY_OUT,
    OVERALL_SUMMARY_OUT,
]:

    print(
        " ",
        path,
    )

print()
print("DONE")
