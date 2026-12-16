#!/usr/bin/env python3

import os
import re
import json
import random
import argparse
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_curve,
    precision_recall_curve
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Utils
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_fasta(fa):
    records = []
    name = None
    seqs = []

    with open(fa) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(seqs).upper()))
                name = line[1:].split()[0]
                seqs = []
            else:
                seqs.append(line.strip())

        if name is not None:
            records.append((name, "".join(seqs).upper()))

    return records


def one_hot(seq, max_len=None):
    if max_len is None:
        max_len = len(seq)

    arr = np.zeros((4, max_len), dtype=np.float32)
    mapping = {
        "A": 0,
        "C": 1,
        "G": 2,
        "T": 3
    }

    seq = seq[:max_len]
    for i, b in enumerate(seq):
        if b in mapping:
            arr[mapping[b], i] = 1.0

    return arr


def detect_id_col(df):
    candidates = [
        "window_id", "seq_id", "sequence_id", "id",
        "region_id", "union_id", "name"
    ]

    for c in candidates:
        if c in df.columns:
            return c

    return df.columns[0]


def detect_binary_label(df):
    y = pd.to_numeric(df["binary_label"], errors="raise")
    if not y.isin([0, 1]).all():
        raise ValueError("Expected binary_label values 0 or 1")
    return y.astype(int), "binary_label"


def load_split(fa, label_tsv, max_len=None):
    records = read_fasta(fa)
    ids = [x[0] for x in records]
    seqs = [x[1] for x in records]

    labels = pd.read_csv(label_tsv, sep="\t")
    id_col = detect_id_col(labels)
    y, label_source = detect_binary_label(labels)

    labels = labels.copy()
    labels["_binary_y_"] = y.values
    labels[id_col] = labels[id_col].astype(str)

    label_map = dict(zip(labels[id_col], labels["_binary_y_"]))

    y_list = []
    keep_ids = []
    keep_seqs = []

    missing = 0
    for sid, seq in zip(ids, seqs):
        if sid in label_map:
            y_list.append(int(label_map[sid]))
            keep_ids.append(sid)
            keep_seqs.append(seq)
        else:
            missing += 1

    if missing > 0:
        print(f"Warning: {missing} fasta records missing labels in {label_tsv}")

    if max_len is None:
        max_len = max(len(s) for s in keep_seqs)

    X = np.stack([one_hot(s, max_len=max_len) for s in keep_seqs])
    y = np.array(y_list, dtype=np.float32)

    info = {
        "n": len(y),
        "positive": int(y.sum()),
        "negative": int((1 - y).sum()),
        "id_col": id_col,
        "label_source": label_source,
        "max_len": max_len
    }

    return keep_ids, X, y, info


class SeqDataset(Dataset):
    def __init__(self, ids, X, y):
        self.ids = ids
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.ids[idx], self.X[idx], self.y[idx]


# ============================================================
# Model
# ============================================================

class BinaryCNN(nn.Module):
    def __init__(self, seq_len):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv1d(4, 128, kernel_size=15, padding=7),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(128, 128, kernel_size=9, padding=4),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(4),

            nn.Conv1d(128, 256, kernel_size=7, padding=3),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveMaxPool1d(1)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x).squeeze(1)
        return x


def evaluate(model, loader, device):
    model.eval()

    all_ids = []
    all_y = []
    all_prob = []

    with torch.no_grad():
        for ids, X, y in loader:
            X = X.to(device)
            logits = model(X)
            prob = torch.sigmoid(logits).cpu().numpy()

            all_ids.extend(ids)
            all_y.extend(y.numpy())
            all_prob.extend(prob)

    y_true = np.array(all_y).astype(int)
    y_prob = np.array(all_prob)
    y_pred = (y_prob >= 0.5).astype(int)

    out = {
        "n": int(len(y_true)),
        "positive": int(y_true.sum()),
        "negative": int((1 - y_true).sum()),
        "AUROC": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "AUPRC": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "MCC": float(matthews_corrcoef(y_true, y_pred))
    }

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    out["precision"] = float(precision)
    out["recall"] = float(recall)
    out["F1"] = float(f1)

    pred_df = pd.DataFrame({
        "seq_id": all_ids,
        "true_label": y_true,
        "pred_prob_enhancer_like": y_prob,
        "pred_label_0.5": y_pred
    })

    return out, pred_df


def plot_roc_pr(y_true, y_prob, out_prefix, title_prefix):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    precision, recall, _ = precision_recall_curve(y_true, y_prob)

    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)

    plt.figure(figsize=(4.2, 4.0))
    plt.plot(fpr, tpr, linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"{title_prefix} ROC\nAUROC = {auroc:.3f}")
    plt.tight_layout()
    plt.savefig(out_prefix + ".ROC.pdf")
    plt.savefig(out_prefix + ".ROC.png", dpi=300)
    plt.close()

    plt.figure(figsize=(4.2, 4.0))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"{title_prefix} PR\nAUPRC = {auprc:.3f}")
    plt.tight_layout()
    plt.savefig(out_prefix + ".PR.pdf")
    plt.savefig(out_prefix + ".PR.png", dpi=300)
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_dir", default="input/dl_input")
    parser.add_argument("--outdir", default="results/dl_binary_enhancer_like_vs_inactive")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=8)

    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)

    train_fa = os.path.join(args.input_dir, "train.fa")
    valid_fa = os.path.join(args.input_dir, "valid.fa")
    test_fa = os.path.join(args.input_dir, "test.fa")

    train_label = os.path.join(args.input_dir, "train_labels.tsv")
    valid_label = os.path.join(args.input_dir, "valid_labels.tsv")
    test_label = os.path.join(args.input_dir, "test_labels.tsv")

    print("Loading training data...")

    # Use max length from all FASTA, normally 1500 bp
    all_records = read_fasta(train_fa) + read_fasta(valid_fa) + read_fasta(test_fa)
    max_len = max(len(s) for _, s in all_records)

    train_ids, X_train, y_train, train_info = load_split(train_fa, train_label, max_len=max_len)
    valid_ids, X_valid, y_valid, valid_info = load_split(valid_fa, valid_label, max_len=max_len)
    test_ids, X_test, y_test, test_info = load_split(test_fa, test_label, max_len=max_len)

    info = {
        "train": train_info,
        "valid": valid_info,
        "test": test_info,
        "max_len": max_len
    }

    with open(os.path.join(args.outdir, "data_summary.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(json.dumps(info, indent=2))

    train_ds = SeqDataset(train_ids, X_train, y_train)
    valid_ds = SeqDataset(valid_ids, X_valid, y_valid)
    test_ds = SeqDataset(test_ids, X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = BinaryCNN(seq_len=max_len).to(device)

    n_pos = float(y_train.sum())
    n_neg = float((1 - y_train).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_valid_auprc = -1
    best_epoch = -1
    bad_epochs = 0

    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []

        for ids, X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        train_metrics, _ = evaluate(model, train_loader, device)
        valid_metrics, _ = evaluate(model, valid_loader, device)

        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "train_AUROC": train_metrics["AUROC"],
            "train_AUPRC": train_metrics["AUPRC"],
            "valid_AUROC": valid_metrics["AUROC"],
            "valid_AUPRC": valid_metrics["AUPRC"],
            "valid_F1": valid_metrics["F1"],
            "valid_MCC": valid_metrics["MCC"]
        }

        history.append(row)

        print(
            f"Epoch {epoch:03d} "
            f"loss={row['loss']:.4f} "
            f"valid_AUROC={row['valid_AUROC']:.4f} "
            f"valid_AUPRC={row['valid_AUPRC']:.4f} "
            f"valid_F1={row['valid_F1']:.4f} "
            f"valid_MCC={row['valid_MCC']:.4f}"
        )

        if valid_metrics["AUPRC"] > best_valid_auprc:
            best_valid_auprc = valid_metrics["AUPRC"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), os.path.join(args.outdir, "best_model.pt"))
        else:
            bad_epochs += 1

        if bad_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break

    pd.DataFrame(history).to_csv(
        os.path.join(args.outdir, "training_history.tsv"),
        sep="\t",
        index=False
    )

    print("Loading best model:", best_epoch)
    model.load_state_dict(torch.load(os.path.join(args.outdir, "best_model.pt"), map_location=device))

    final_metrics = {}
    pred_tables = {}

    for split_name, loader in [
        ("train", train_loader),
        ("valid", valid_loader),
        ("test", test_loader)
    ]:
        metrics, pred_df = evaluate(model, loader, device)
        final_metrics[split_name] = metrics
        pred_tables[split_name] = pred_df

        pred_df.to_csv(
            os.path.join(args.outdir, f"{split_name}_predictions.tsv"),
            sep="\t",
            index=False
        )

        plot_roc_pr(
            pred_df["true_label"].values,
            pred_df["pred_prob_enhancer_like"].values,
            os.path.join(args.outdir, f"{split_name}_enhancer_like_vs_inactive"),
            f"{split_name}"
        )

    with open(os.path.join(args.outdir, "final_metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=2)

    metrics_rows = []
    for split_name, m in final_metrics.items():
        row = {"split": split_name}
        row.update(m)
        metrics_rows.append(row)

    pd.DataFrame(metrics_rows).to_csv(
        os.path.join(args.outdir, "final_metrics.tsv"),
        sep="\t",
        index=False
    )

    print("\nFinal metrics:")
    print(pd.DataFrame(metrics_rows).to_string(index=False))

    print("\nDone.")
    print("Output dir:", args.outdir)


if __name__ == "__main__":
    main()
