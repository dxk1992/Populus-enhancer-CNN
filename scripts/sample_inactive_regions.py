#!/usr/bin/env python3
"""Original negative-region sampling and window augmentation, using explicit binary labels.
The supplied positive catalogue and realized initial split are used to preserve the original
window selection. This is a methods companion; the main training workflow uses the frozen
window manifest. Fresh sampling is not a substitute for the published cohort.
"""
import argparse
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

def read_chrom_sizes(path):
    chrom_sizes = {}
    with open(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            arr = line.rstrip("\n").split()
            if len(arr) < 2:
                continue
            chrom_sizes[arr[0]] = int(arr[1])
    return chrom_sizes


def read_bed_intervals(path):
    intervals = defaultdict(list)
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            if line.startswith("#") or line.lower().startswith("track") or line.lower().startswith("browser"):
                continue
            arr = line.rstrip("\n").split()
            if len(arr) < 3:
                continue
            chrom = arr[0]
            try:
                start = int(float(arr[1]))
                end = int(float(arr[2]))
            except ValueError:
                continue
            if end > start:
                intervals[chrom].append((start, end))
    return intervals


def merge_intervals(intervals, gap=0):
    """
    intervals: list of (start, end), 0-based half-open
    gap=0: merge overlapping or directly adjacent intervals
    """
    if not intervals:
        return []

    intervals = sorted(intervals)
    merged = []

    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e + gap:
            if e > cur_e:
                cur_e = e
        else:
            merged.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    merged.append((cur_s, cur_e))
    return merged


def merge_interval_dict(interval_dict, gap=0):
    out = {}
    for chrom, ivs in interval_dict.items():
        out[chrom] = merge_intervals(ivs, gap=gap)
    return out


def add_interval_dict(target, source):
    for chrom, ivs in source.items():
        target[chrom].extend(ivs)


def read_gtf_gene_and_tss_intervals(gtf_path, chrom_sizes, distal_cutoff=1000):
    """
    Return:
      gene_intervals: gene body intervals
      tss_buffer_intervals: TSS +/- distal_cutoff intervals
    Coordinates converted to 0-based half-open.
    """
    gene_intervals = defaultdict(list)
    tss_intervals = defaultdict(list)

    with open(gtf_path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            arr = line.rstrip("\n").split("\t")
            if len(arr) < 9:
                continue

            chrom, source, feature, start, end, score, strand, frame, attrs = arr

            if feature.lower() != "gene":
                continue
            if chrom not in chrom_sizes:
                continue

            start1 = int(start)
            end1 = int(end)

            # gene body, 0-based half-open
            gene_s = max(0, start1 - 1)
            gene_e = min(chrom_sizes[chrom], end1)
            if gene_e > gene_s:
                gene_intervals[chrom].append((gene_s, gene_e))

            # TSS 1-based
            if strand == "-":
                tss = end1
            else:
                tss = start1

            tss_s = max(0, tss - distal_cutoff - 1)
            tss_e = min(chrom_sizes[chrom], tss + distal_cutoff)

            if tss_e > tss_s:
                tss_intervals[chrom].append((tss_s, tss_e))

    return gene_intervals, tss_intervals


def complement_intervals(chrom_sizes, occupied):
    """
    occupied: dict chrom -> merged intervals, 0-based half-open
    """
    bg = defaultdict(list)

    for chrom, size in chrom_sizes.items():
        pos = 0
        for s, e in occupied.get(chrom, []):
            s = max(0, min(s, size))
            e = max(0, min(e, size))
            if s > pos:
                bg[chrom].append((pos, s))
            pos = max(pos, e)
        if pos < size:
            bg[chrom].append((pos, size))

    return bg


def sample_inactive_regions(
    bg_intervals,
    chrom_sizes,
    n_inactive,
    window_size,
    seed=123,
    max_tries=200000,
):
    rng = random.Random(seed)

    candidates = []
    weights = []

    for chrom, ivs in bg_intervals.items():
        if chrom not in chrom_sizes:
            continue
        for s, e in ivs:
            length = e - s
            possible = length - window_size + 1
            if possible > 0:
                candidates.append((chrom, s, e))
                weights.append(possible)

    if not candidates:
        raise RuntimeError("No background intervals available for inactive sampling.")

    total_weight = sum(weights)
    sampled = []
    seen = set()

    tries = 0
    while len(sampled) < n_inactive and tries < max_tries:
        tries += 1

        pick = rng.choices(range(len(candidates)), weights=weights, k=1)[0]
        chrom, s, e = candidates[pick]

        max_start = e - window_size
        start = rng.randint(s, max_start)
        end = start + window_size

        key = (chrom, start, end)
        if key in seen:
            continue

        seen.add(key)

        region_id = f"inactive_{len(sampled) + 1:06d}"
        row = {
            "region_id": region_id,
            "chr": chrom,
            "orig_start": start,
            "orig_end": end,
            "canonical_start": start,
            "canonical_end": end,
            "label_group": "Inactive distal",
            "binary_label": 0,
        }
        sampled.append(row)

    if len(sampled) < n_inactive:
        print(
            f"WARNING: requested {n_inactive} inactive regions but sampled {len(sampled)}",
            file=sys.stderr,
        )

    return pd.DataFrame(sampled)


def make_windows_for_region(row, chrom_sizes, window_size, augment_extend, stride):
    chrom = row["chr"]
    size = chrom_sizes[chrom]
    region_id = row["region_id"]
    split = row["split"]

    canonical_start = int(row["canonical_start"])
    canonical_end = int(row["canonical_end"])

    windows = []

    if split == "train":
        extended_start = canonical_start - augment_extend
        extended_end = canonical_end + augment_extend

        start = extended_start
        while start + window_size <= extended_end:
            end = start + window_size

            # Keep full-length in-bound windows only
            if start >= 0 and end <= size:
                windows.append((start, end))

            start += stride

        # In case boundary removes all augmented windows, use canonical.
        if not windows:
            if canonical_start >= 0 and canonical_end <= size and canonical_end - canonical_start == window_size:
                windows.append((canonical_start, canonical_end))

    else:
        windows.append((canonical_start, canonical_end))

    # remove duplicates
    windows = list(dict.fromkeys(windows))

    out = []
    for idx, (s, e) in enumerate(windows, start=1):
        window_id = f"{region_id}__w{idx:03d}"
        rec = row.to_dict()
        rec.update({
            "window_id": window_id,
            "window_start": int(s),
            "window_end": int(e),
            "window_size": int(e - s),
        })
        out.append(rec)

    return out


def make_all_windows(region_df, chrom_sizes, window_size, augment_extend, stride):
    records = []
    for _, row in region_df.iterrows():
        records.extend(
            make_windows_for_region(
                row=row,
                chrom_sizes=chrom_sizes,
                window_size=window_size,
                augment_extend=augment_extend,
                stride=stride,
            )
        )
    return pd.DataFrame(records)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--regions', default='input/binary_regions.tsv')
    p.add_argument('--chrom-sizes', default='input/ref/genome.sizes')
    p.add_argument('--gtf', default='input/ref/Potra02_genes.gtf')
    p.add_argument('--atac-dir', default='input/peak/ATAC')
    p.add_argument('--h3k27ac-dir', default='input/peak/H3K27ac')
    p.add_argument('--outdir', default='results/negative_sampling')
    p.add_argument('--n-inactive', type=int, default=3000)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--augment-only', action='store_true', help='Recreate windows using the realized split in the supplied region catalogue; no peak inputs needed.')
    a = p.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    regions = pd.read_csv(a.regions, sep='\t')
    sizes = read_chrom_sizes(a.chrom_sizes)
    if not a.augment_only:
        occupied = defaultdict(list)
        for _, r in regions[regions.binary_label == 1].iterrows():
            occupied[r.chr].append((int(r.orig_start), int(r.orig_end)))
        for directory in (a.atac_dir, a.h3k27ac_dir):
            beds = list(Path(directory).glob('*.bed'))
            if not beds:
                raise FileNotFoundError(f'No BED files: {directory}')
            for bed in beds:
                add_interval_dict(occupied, read_bed_intervals(bed))
        genes, tss = read_gtf_gene_and_tss_intervals(a.gtf, sizes, distal_cutoff=1000)
        add_interval_dict(occupied, genes)
        add_interval_dict(occupied, tss)
        background = complement_intervals(sizes, merge_interval_dict(occupied, gap=0))
        negative = sample_inactive_regions(background, sizes, a.n_inactive, 500, seed=a.seed)
        negative.to_csv(out/'sampled_inactive_regions.tsv', sep='\t', index=False)
        print('Newly sampled inactive regions:', len(negative))
        # A comparison is informative, but the frozen manifest remains authoritative.
        fields = ['region_id', 'chr', 'orig_start', 'orig_end']
        original = regions[regions.binary_label == 0][fields].reset_index(drop=True)
        print('Matches frozen negative catalogue:', original.equals(negative[fields].reset_index(drop=True)))
    windows = make_all_windows(regions, sizes, window_size=500, augment_extend=100, stride=50)
    windows.to_csv(out/'windows_from_frozen_regions.tsv', sep='\t', index=False)
    print('Windows reconstructed using realized splits:', len(windows))

if __name__ == '__main__':
    main()
