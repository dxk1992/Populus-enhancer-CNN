#!/usr/bin/env python3
from pathlib import Path
import pandas as pd
import numpy as np
p=Path('results/deep_learning_sequence_grammar/Fig2_10seed_consensus_interpretation/12_canonical_JASPAR2026_Tomtom_annotation/summary/canonical_P0_P10_JASPAR2026_annotation_summary.tsv')
a=pd.read_csv(p,sep='\t'); b=pd.read_csv('reference_results/S2C_Motif_patterns.tsv',sep='\t')
a['Pattern']=a.pattern.str.replace('pattern_','P',regex=False)
a=a.set_index('Pattern').loc[b.Pattern]; b=b.set_index('Pattern')
assert len(a)==11 and a.seqlet_support.tolist()==b.N_seqlets.tolist()
for c in ['best_JASPAR_ID','best_JASPAR_name','best_orientation','de_novo_consensus']:
    assert a[c].fillna('').astype(str).tolist()==b[c].fillna('').astype(str).tolist(),c
for c in ['best_qvalue','best_pvalue','best_Evalue','best_overlap']:
    np.testing.assert_allclose(a[c],b[c],rtol=1e-7,atol=1e-15,equal_nan=True,err_msg=c)
print('[PASS] 11 patterns and their reported motif annotations agree with Table S2')
