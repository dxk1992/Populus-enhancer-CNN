#!/usr/bin/env python3
"""Collect the genuine 190 fold/seed metrics for the label-permutation experiment and Fig. S1."""
from pathlib import Path
import pandas as pd
SEEDS=[42,123,2026,664684501,859609197,105651906,977183659,1487811888,691137218,1193477591]
ROOT=Path('results/dl_binary_enhancer_like_vs_inactive_leave_one_chr_out')
rows=[]
for i in range(1,20):
    c=f'chr{i}'
    for s in SEEDS:
        f=ROOT/f'fold_{c}'/f'seed_{s}'/'final_metrics.tsv'
        d=pd.read_csv(f,sep='\t'); assert set(d.split)=={'train','valid','test'} and len(d)==3,f
        d['audit_chromosome']=c; d['audit_seed']=s; rows.append(d)
d=pd.concat(rows,ignore_index=True)
assert len(d)==570 and d[['AUROC','AUPRC']].notna().all().all()
out=Path('results/Manuscript_Fig2_audit'); out.mkdir(parents=True,exist_ok=True)
d.to_csv(out/'Fig2B_all_model_metrics.tsv',sep='\t',index=False)
out=Path('results/Supplementary_Figures/FigS1_CNN'); out.mkdir(parents=True,exist_ok=True)
d[d.split=='test'].rename(columns={'audit_chromosome':'Chromosome','audit_seed':'Seed'}).to_csv(out/'FigS1AB_LOCO_190_model_performance.tsv',sep='\t',index=False)
print('[PASS] 570 split metrics, 190 test models')
