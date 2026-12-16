# Sequence-based analysis of poplar enhancer-like regions

Analysis scripts accompanying the manuscript on seasonal regulation in poplar. The code covers binary CNN training, chromosome-held-out prediction, model interpretation and the shuffled-label control (Fig. 2 and Fig. S1). It is a research-script collection, not an installable software package.

## Inputs and software

Positive label (1): enhancer-like regions. Negative label (0): randomly sampled inactive distal intergenic regions. The seasonal enhancer-like atlas contains 5,166 regions. The supplied binary manifests record the actual sequence-modeling cohort, which is not identical to the seasonal atlas; `input/atlas_membership.tsv` records their correspondence. Exact cohort sizes and window assignments are available in the input manifests and configuration. Coordinates are zero-based and half-open.

Use the original reference genome at `input/ref/Potra02.fa` with its `.fai` index and `genome.sizes`, and JASPAR 2026 CORE plants (non-redundant MEME format) at `input/motif/JASPAR2026_CORE_plants_non-redundant_pfms_meme.txt`. The exact file hashes are in `input/reference_checksums.tsv`. These external resources and CNN checkpoints are not included.

Python dependencies: NumPy, pandas, SciPy, scikit-learn, PyTorch and Matplotlib. For interpretation, use the recorded environment in `envs/` (Python 3.8, PyTorch 1.10.2, SHAP 0.37.0, TensorFlow 2.6.0, TF-MoDISco 0.5.6.5), with the compatibility patch if needed. Tomtom requires MEME Suite; R figure scripts require the packages imported in each script. The exact original CNN training environment and Tomtom version/command were not recovered. Run commands from the repository root, in the appropriate activated environment.

## 1. Training data and CNN

The main workflow starts from the realized binary sample and window manifest, retaining the original order rather than drawing a new dataset. The original negative sampling and augmentation methods are provided separately in `scripts/sample_inactive_regions.py`. That script requires the original ATAC and H3K27ac BEDs and GTF for fresh sampling, or `--augment-only` with chromosome sizes for reconstructing windows from the realized splits. Sampling excludes positive regions, ATAC/H3K27ac peaks, gene bodies and TSS ±1 kb; 500-bp negative windows are sampled with seed 123. The original window augmentation uses ±100 bp and a 50-bp stride for the initial training subset, prior to LOCO reassignment. Use the supplied realized manifest to reproduce the original training inputs; fresh sampling is an alternative for new datasets.

```bash
python scripts/prepare_binary_dl_input.py
python scripts/make_leave_one_chr_out_dl_inputs.py
bash scripts/run_binary_leave_one_chr_out_19fold_10seeds_lsf.sh
```

The held-out chromosome is the test set; the next chromosome cyclically is the validation set. All other chromosomes are training data. The original 10 seeds, CNN architecture, Adam optimizer, learning rate 0.001, batch size 64, maximum 50 epochs and patience 8 are retained. The launcher uses LSF; on other systems invoke the trainer directly for each chromosome and seed. Example:

```bash
python scripts/train_binary_enhancer_like_vs_inactive_cnn.py --input_dir input/dl_input_leave_one_chr_out/fold_chr1 --outdir results/dl_binary_enhancer_like_vs_inactive_leave_one_chr_out/fold_chr1/seed_42 --epochs 50 --batch_size 64 --lr 0.001 --seed 42 --patience 8
```

## 2. Ensemble prediction and region scores

```bash
python scripts/collect_binary_model_metrics.py
python scripts/CNN_LOCO_10seed_harmonization_audit.py
python scripts/CNN_LOCO_10seed_final_consensus_score.py
python scripts/reconstruct_final_binary_statistics.py
```

Run after all 190 models have finished, or provide the original model results using the same fold/seed layout. Consensus scores are chromosome-specific seed percentile ranks averaged across seeds and ranked again within chromosome. Region scores are means across windows.

To calculate Fig. 2B/C statistics directly from the saved formal predictions without model training:

```bash
python scripts/reconstruct_final_binary_statistics.py --predictions reference_results/verified_10seed_heldout_predictions.tsv --verify-frozen
Rscript figures/Fig2_125_final_BC.R
```

## 3. DeepSHAP and TF-MoDISco

```bash
python scripts/Fig2_audit_10seed_consensus_top1_windows.py
python scripts/Fig2_prepare_canonical_windows.py
python scripts/Fig2_run_seed123_DeepSHAP_canonical_windows.py
PYTHONPATH="$PWD/scripts/tfmodisco_compat${PYTHONPATH:+:$PYTHONPATH}" python scripts/Fig2_TFMoDISco_numpy_compat_launcher.py
```

The interpretation uses the full set of canonical sequences, chromosome-held-out seed-123 models and 100 dinucleotide-shuffled backgrounds. The supporting seed-selection and window-robustness scripts are in `scripts/support/`; they document how these settings were selected and are not prerequisites for applying the fixed formal settings. To reproduce those supporting analyses, see the short sequence below.

## 4. Motif annotation and saturation ISM

```bash
bash scripts/run_canonical_motif_annotation.sh
python scripts/Fig2H_all_seqlets_DeepSHAP_saturation_ISM.py
python scripts/Fig2H_matched_local_background_DeepSHAP_ISM.py
python scripts/Fig2G_audit_P1_P6_motif_representativeness.py
python scripts/Fig2G_ISM_P1_002067.py
```

The motif annotation wrapper exports the canonical patterns to MEME format and matches them against JASPAR. It specifies Pearson distance and retains non-significant best matches; these explicit reproduction settings are not a confirmed record of the original Tomtom command. The expected motif annotation is supplied in `reference_results/S2C_Motif_patterns.tsv`; `scripts/support/verify_motif_annotation.py` compares the generated annotation against it.

ISM evaluates 2,659 positive seqlets and matched local backgrounds; the effect is mutant minus wild-type logit. The reported representative loci are PtGK2 and PtASMT. Only the two reported exemplar loci are evaluated by the release script.

## 5. Shuffled-label control

```bash
python scripts/FigS1_04_shuffled_10seed_LOCO.py --mode prepare
python scripts/FigS1_04_shuffled_10seed_LOCO.py --mode submit
# After the jobs finish:
python scripts/FigS1_04_shuffled_10seed_LOCO.py --mode collect
Rscript figures/FigS1_05_final.R
```

Training and validation labels are permuted separately at region level. Test labels remain unchanged. This uses the same CNN trainer and requires the original true-label metrics from step 2. The `worker --job-id N` mode permits individual execution without the submission wrapper.

## Supporting analyses and figures

Optional method-selection commands, after the corresponding ensemble outputs exist:

```bash
python scripts/support/CNN_LOCO_10seed_validation_convergence.py
python scripts/support/Fig2_finalize_10seed_consensus_top1_windows.py
python scripts/support/Fig2_pilot_10seed_DeepSHAP_stability.py
python scripts/support/Fig2_select_representative_seed.py
python scripts/support/Fig2_audit_representative_window_robustness.py
```

Final figure scripts are separated into `figures/`; run them after their input analyses. Historical filename panel letters are retained to avoid changing output dependencies. `results/` is generated locally and excluded from version control.

## Scope and availability

The supplied frozen-score route was checked against the manuscript metrics: AUROC 0.883645, AUPRC 0.922733, and median region scores 0.642476 and 0.199398 (positive and negative, respectively). All 19 chromosome-level metrics and all 7,787 region scores agree with the supplied frozen tables at floating-point tolerance. Full training, real-genome sequence reconstruction and downstream interpretation were not rerun during repository preparation. Retraining can yield numerical differences; the saved consensus scores preserve the published ordering at floating-point ties. The repository is organized by computational method. DeepSHAP and ISM are also used for locus-specific interpretation; the included scripts implement the reported canonical-cohort and representative-locus analyses. Applying them to another locus requires adapting the input coordinates and, where applicable, variant sequences; no separate AP2-specific workflow is supplied. The original motif matching parameters and training environment remain unconfirmed.
