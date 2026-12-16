#!/usr/bin/env python3
"""Reconstruct final Fig. 2B/C statistics from consensus predictions, not from plotted values."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score, average_precision_score

def read(p): return pd.read_csv(p, sep='\t')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions', default='results/deep_learning_sequence_grammar/CNN_10seed_final_consensus_score/CNN_LOCO_10seed_final_window_scores.tsv')
    p.add_argument('--manifest', default='input/binary_windows.tsv')
    p.add_argument('--atlas-membership', default='input/atlas_membership.tsv')
    p.add_argument('--outdir', default='results/Manuscript_Fig2_audit/123_final_freeze')
    p.add_argument('--verify-frozen', action='store_true', help='Compare scores and metrics against the supplied paper reference tables.')
    a=p.parse_args(); out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True)
    x=read(a.predictions); w=read(a.manifest); ch=[f'chr{i}' for i in range(1,20)]
    w=w[w.chr.isin(ch)]
    score_definition = 'saved_consensus_percentile' if 'saved_consensus_percentile' in x else 'recomputed_consensus_percentile'
    if 'saved_consensus_percentile' in x:
        # Frozen reference route; reconstruct seed-specific percentile SD from the raw scores.
        seeds=[42,123,2026,664684501,859609197,105651906,977183659,1487811888,691137218,1193477591]
        probs=[f'prob_seed_{s}' for s in seeds]
        x['cnn_consensus_percentile']=x['saved_consensus_percentile']
        ranks=x.groupby('heldout_chr')[probs].rank(method='average')
        sizes=x.groupby('heldout_chr')['seq_id'].transform('size')
        ranks=ranks.sub(.5).div(sizes,axis=0)
        x['cnn_seed_percentile_sd']=ranks.to_numpy().std(axis=1,ddof=0)
        reconstructed=ranks.to_numpy().mean(axis=1)
        # Reranking can differ at ties after TSV float serialization.
        rr=pd.Series(reconstructed,index=x.index).groupby(x.heldout_chr).rank(method='average').sub(.5).div(sizes)
        print('Re-ranked consensus max absolute difference:', float(abs(rr-x.cnn_consensus_percentile).max()))
    assert x.seq_id.is_unique and w.window_id.is_unique
    assert set(x.seq_id)==set(w.window_id)
    x=x.merge(w[['window_id','region_id','chr','binary_label']],left_on='seq_id',right_on='window_id',validate='one_to_one')
    assert (x.heldout_chr==x.chr).all() and (x.true_label==x.binary_label).all()
    assert x.cnn_consensus_percentile.between(0,1).all()
    rows=[]
    for c in ch:
        g=x[x.heldout_chr==c]; y=g.true_label; s=g.cnn_consensus_percentile
        rows.append(dict(heldout_chr=c,score_definition=score_definition,n=len(g),n_positive=int(y.sum()),AUROC=roc_auc_score(y,s),AUPRC=average_precision_score(y,s)))
    perf=pd.DataFrame(rows)
    region=x.groupby(['region_id','true_label','heldout_chr'],as_index=False).agg(n_windows=('seq_id','size'),cnn_consensus_percentile_mean=('cnn_consensus_percentile','mean'),cnn_consensus_percentile_median=('cnn_consensus_percentile','median'),cnn_seed_percentile_sd_mean=('cnn_seed_percentile_sd','mean'))
    assert region.region_id.is_unique and region.true_label.value_counts().to_dict()==w.drop_duplicates('region_id').binary_label.value_counts().to_dict()
    region['Class']=region.true_label.map({1:'Enhancer-like',0:'Inactive distal'})
    region=region.merge(read(a.atlas_membership),on='region_id',how='left',validate='one_to_one'); assert region.in_final_enhancer_atlas.notna().all()
    assert set(region.loc[region.in_final_enhancer_atlas.astype(str).str.lower()=='true','region_id']) == set(read(a.atlas_membership).loc[lambda d: d.in_final_enhancer_atlas.astype(str).str.lower()=='true','region_id'])
    pos=region.loc[region.true_label==1,'cnn_consensus_percentile_mean']; neg=region.loc[region.true_label==0,'cnn_consensus_percentile_mean']
    u,pv=mannwhitneyu(pos,neg,alternative='two-sided',method='asymptotic'); stat=pd.DataFrame([dict(n_positive=len(pos),n_negative=len(neg),U=u,P=pv,rank_biserial_correlation=2*u/(len(pos)*len(neg))-1)])
    summary=region.groupby('Class')['cnn_consensus_percentile_mean'].agg(n_regions='size',mean='mean',SD='std',median='median',Q1=lambda v:v.quantile(.25),Q3=lambda v:v.quantile(.75)).reset_index()
    for name,df in [('Fig2B_final_19chr_metrics',perf),('Fig2C_final_region_scores',region),('Fig2C_final_statistics',stat),('Fig2C_final_summary',summary)]: df.to_csv(out/(name+'.tsv'),sep='\t',index=False)
    perf[['AUROC','AUPRC']].agg(['mean','std','median','min','max']).rename_axis('Statistic').to_csv(out/'Fig2B_final_summary.tsv',sep='\t')
    if a.verify_frozen:
        r=read('reference_results/Fig2B_final_19chr_metrics.tsv').set_index('heldout_chr').loc[perf.heldout_chr]
        err=np.max(np.abs(r[['AUROC','AUPRC']].to_numpy()-perf[['AUROC','AUPRC']].to_numpy()))
        assert err<1e-12,err
        r=read('reference_results/Fig2C_final_region_scores.tsv').set_index('region_id').loc[region.region_id]
        for col in ['n_windows','true_label','cnn_consensus_percentile_mean','cnn_consensus_percentile_median','cnn_seed_percentile_sd_mean']:
            e=float(np.max(np.abs(r[col].to_numpy()-region[col].to_numpy()))); print(col,'max error',e); assert e<1e-12
        print('[PASS] Frozen 19-chromosome AUROC/AUPRC; all 7,787 region scores; max metric error',err)
    print(perf[['AUROC','AUPRC']].mean().to_string()); print(summary.to_string(index=False)); print(stat.to_string(index=False))
if __name__=='__main__':main()
