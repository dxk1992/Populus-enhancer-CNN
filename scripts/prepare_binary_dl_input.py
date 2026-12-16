#!/usr/bin/env python3
"""Recreate the frozen sequence cohort from its coordinate manifest and reference FASTA."""
import argparse
from pathlib import Path
import re
import pandas as pd

class IndexedFasta:
    def __init__(self, fasta_path, fai_path=None):
        self.fasta_path = fasta_path
        self.fai_path = fai_path or fasta_path + ".fai"
        self.index = {}
        self.fp = open(fasta_path, "rb")

        with open(self.fai_path) as f:
            for line in f:
                arr = line.rstrip("\n").split("\t")
                if len(arr) < 5:
                    continue
                chrom = arr[0]
                length = int(arr[1])
                offset = int(arr[2])
                line_bases = int(arr[3])
                line_width = int(arr[4])
                self.index[chrom] = {
                    "length": length,
                    "offset": offset,
                    "line_bases": line_bases,
                    "line_width": line_width,
                }

    def fetch(self, chrom, start, end):
        """
        0-based half-open.
        Returns uppercase sequence. Out-of-bound bases are padded with N.
        """
        if chrom not in self.index:
            return "N" * (end - start)

        info = self.index[chrom]
        chrom_len = info["length"]

        left_pad = max(0, -start)
        right_pad = max(0, end - chrom_len)

        s = max(0, start)
        e = min(chrom_len, end)

        if e <= s:
            return "N" * (end - start)

        seq_parts = []

        line_bases = info["line_bases"]
        line_width = info["line_width"]
        offset = info["offset"]

        cur = s
        while cur < e:
            line_idx = cur // line_bases
            line_pos = cur % line_bases
            take = min(e - cur, line_bases - line_pos)
            file_pos = offset + line_idx * line_width + line_pos
            self.fp.seek(file_pos)
            seq_parts.append(self.fp.read(take).decode("ascii"))
            cur += take

        seq = ("".join(seq_parts)).upper()
        seq = re.sub("[^ACGTN]", "N", seq)

        return "N" * left_pad + seq + "N" * right_pad

    def close(self):
        self.fp.close()



def write_fasta_for_windows(windows_df, fasta, out_fa):
    with open(out_fa, "w") as out:
        for _, r in windows_df.iterrows():
            chrom = r["chr"]
            start = int(r["window_start"])
            end = int(r["window_end"])
            seq = fasta.fetch(chrom, start, end)

            header = str(r["window_id"])
            out.write(f">{header}\n")

            for i in range(0, len(seq), 80):
                out.write(seq[i:i+80] + "\n")



def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default='input/binary_windows.tsv')
    p.add_argument('--genome',default='input/ref/Potra02.fa')
    p.add_argument('--outdir',default='input/dl_input')
    a=p.parse_args(); out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.manifest,sep='\t')
    required=['region_id','chr','orig_start','orig_end','canonical_start','canonical_end','window_id','window_start','window_end','window_size','binary_label','label_group','split']
    if not set(required)<=set(d): raise ValueError('Incomplete window manifest')
    d=d[required].copy()
    assert d.window_id.is_unique and d.binary_label.isin([0,1]).all()
    assert (d.window_end-d.window_start==500).all() and (d.window_size==500).all()
    assert (d.canonical_end-d.canonical_start==500).all()
    assert d.groupby('region_id').binary_label.nunique().max()==1
    assert d.groupby('region_id').split.nunique().max()==1
    assert d.split.isin(['train','valid','test']).all()
    assert (d.label_group==d.binary_label.map({1:'Enhancer-like',0:'Inactive distal'})).all()
    d.to_csv(out/'all_windows.tsv',sep='\t',index=False)
    fasta=IndexedFasta(a.genome)
    try:
        for split in ['train','valid','test']:
            sub=d[d.split==split]
            assert all(c in fasta.index for c in sub.chr)
            sub.to_csv(out/f'{split}_windows.tsv',sep='\t',index=False)
            sub[['window_id','region_id','label_group','binary_label']].to_csv(out/f'{split}_labels.tsv',sep='\t',index=False)
            write_fasta_for_windows(sub,fasta,out/f'{split}.fa')
    finally: fasta.close()
    print('Prepared',len(d),'windows; regions:',d.region_id.nunique())
if __name__=='__main__': main()
