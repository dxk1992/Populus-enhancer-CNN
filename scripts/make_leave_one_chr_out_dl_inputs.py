#!/usr/bin/env python3

import os
import re
import argparse
import pandas as pd


def read_fasta(path):
    records = {}
    name = None
    seqs = []

    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records[name] = "".join(seqs)
                name = line[1:].split()[0]
                seqs = []
            else:
                seqs.append(line.strip())

        if name is not None:
            records[name] = "".join(seqs)

    return records


def write_fasta(records, ids, outfa, width=80):
    with open(outfa, "w") as out:
        for sid in ids:
            seq = records[sid]
            out.write(f">{sid}\n")
            for i in range(0, len(seq), width):
                out.write(seq[i:i + width] + "\n")


def detect_id_col(df):
    for c in ["window_id", "seq_id", "sequence_id", "id", "region_id", "union_id", "name"]:
        if c in df.columns:
            return c
    return df.columns[0]


def detect_binary_label(df):
    y = pd.to_numeric(df["binary_label"], errors="raise")
    if not y.isin([0, 1]).all():
        raise ValueError("Expected binary_label values 0 or 1")
    return y.astype(int)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="input/dl_input")
    parser.add_argument("--outdir", default="input/dl_input_leave_one_chr_out")
    parser.add_argument("--order", default="input/LOCO_window_order.tsv.gz")
    args = parser.parse_args()
    order = pd.read_csv(args.order, sep="\t")

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------
    # Load all original FASTA and label files
    # ------------------------------------------------------------
    all_records = {}
    label_tables = []

    for split in ["train", "valid", "test"]:
        fa = os.path.join(args.input_dir, f"{split}.fa")
        lab = os.path.join(args.input_dir, f"{split}_labels.tsv")

        all_records.update(read_fasta(fa))

        df = pd.read_csv(lab, sep="\t")
        df["_original_split"] = split
        label_tables.append(df)

    labels = pd.concat(label_tables, axis=0, ignore_index=True)

    id_col = detect_id_col(labels)
    labels[id_col] = labels[id_col].astype(str)
    labels = labels.drop_duplicates(subset=[id_col]).copy()

    # ------------------------------------------------------------
    # Add chr from all_windows.tsv
    # ------------------------------------------------------------
    all_windows_file = os.path.join(args.input_dir, "all_windows.tsv")
    if not os.path.exists(all_windows_file):
        raise FileNotFoundError(all_windows_file)

    win = pd.read_csv(all_windows_file, sep="\t")
    if "window_id" not in win.columns or "chr" not in win.columns:
        raise ValueError("all_windows.tsv must contain window_id and chr columns.")

    win["window_id"] = win["window_id"].astype(str)
    win["chr"] = win["chr"].astype(str)

    chr_map = dict(zip(win["window_id"], win["chr"]))
    labels["_chr"] = labels[id_col].map(chr_map)

    if labels["_chr"].isna().any():
        bad = labels[labels["_chr"].isna()][id_col].head(10).tolist()
        raise ValueError(f"Cannot map chromosome for IDs: {bad}")

    labels = labels[labels[id_col].isin(all_records)].copy()

    # ------------------------------------------------------------
    # Keep only chr1-chr19
    # ------------------------------------------------------------
    before_n = labels.shape[0]
    labels = labels[labels["_chr"].str.match(r"^chr([1-9]|1[0-9])$")].copy()
    after_n = labels.shape[0]

    print(f"Kept chr1-chr19 only: {after_n} / {before_n} windows")

    labels["_binary_y"] = detect_binary_label(labels)

    chr_order = [f"chr{i}" for i in range(1, 20)]

    # ------------------------------------------------------------
    # Save chromosome count summary
    # ------------------------------------------------------------
    chr_summary = (
        labels
        .groupby("_chr", as_index=False)
        .agg(
            n=(id_col, "count"),
            positive=("_binary_y", "sum")
        )
        .rename(columns={"_chr": "chr"})
    )
    chr_summary["negative"] = chr_summary["n"] - chr_summary["positive"]
    chr_summary["positive_rate"] = chr_summary["positive"] / chr_summary["n"]
    chr_summary["chr_order"] = chr_summary["chr"].str.replace("chr", "", regex=False).astype(int)
    chr_summary = chr_summary.sort_values("chr_order").drop(columns=["chr_order"])

    chr_summary.to_csv(
        os.path.join(args.outdir, "chromosome_count_summary.tsv"),
        sep="\t",
        index=False
    )

    print("\nChromosome count summary:")
    print(chr_summary.to_string(index=False))

    # ------------------------------------------------------------
    # Generate 19 folds
    # ------------------------------------------------------------
    fold_rows = []

    for i, test_chr in enumerate(chr_order):
        valid_chr = chr_order[(i + 1) % len(chr_order)]
        train_chrs = [c for c in chr_order if c not in [test_chr, valid_chr]]

        fold_name = f"fold_{test_chr}"
        fold_dir = os.path.join(args.outdir, fold_name)
        os.makedirs(fold_dir, exist_ok=True)

        split_def = {
            "train": train_chrs,
            "valid": [valid_chr],
            "test": [test_chr]
        }

        with open(os.path.join(fold_dir, "chromosome_split_chrs.txt"), "w") as out:
            out.write("train\t" + ",".join(train_chrs) + "\n")
            out.write("valid\t" + valid_chr + "\n")
            out.write("test\t" + test_chr + "\n")

        for split, chrs in split_def.items():
            sub = labels[labels["_chr"].isin(chrs)].copy()
            expected = order.loc[(order["fold"] == fold_name) & (order["split"] == split)].sort_values("row_index")["window_id"].tolist()
            ids = sub[id_col].tolist()
            if ids != expected:
                raise ValueError(f"Frozen input order mismatch: {fold_name}/{split}")

            out_label = sub.drop(columns=["_binary_y"])
            out_label.to_csv(
                os.path.join(fold_dir, f"{split}_labels.tsv"),
                sep="\t",
                index=False
            )

            write_fasta(
                all_records,
                ids,
                os.path.join(fold_dir, f"{split}.fa")
            )

            fold_rows.append({
                "fold": fold_name,
                "split": split,
                "chromosomes": ",".join(chrs),
                "n": len(sub),
                "positive": int(sub["_binary_y"].sum()),
                "negative": int((1 - sub["_binary_y"]).sum()),
                "positive_rate": float(sub["_binary_y"].mean()) if len(sub) > 0 else 0
            })

        print(f"{fold_name}: test={test_chr}, valid={valid_chr}, train_n_chr={len(train_chrs)}")

    fold_summary = pd.DataFrame(fold_rows)
    fold_summary.to_csv(
        os.path.join(args.outdir, "leave_one_chr_out_split_summary.tsv"),
        sep="\t",
        index=False
    )

    print("\nDone.")
    print("Output:", args.outdir)


if __name__ == "__main__":
    main()
