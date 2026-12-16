#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
TOMTOM_BIN="${TOMTOM_BIN:-tomtom}"
BASE=results/deep_learning_sequence_grammar/Fig2_10seed_consensus_interpretation
JASPAR=input/motif/JASPAR2026_CORE_plants_non-redundant_pfms_meme.txt
# Keep non-significant best matches for unresolved patterns as well.
# These are explicit reproduction settings; the historical command is not in the supplied record.
"$PYTHON_BIN" scripts/export_canonical_patterns_to_MEME.py
"$TOMTOM_BIN" -oc "$BASE/12_canonical_JASPAR2026_Tomtom_annotation/tomtom" -dist pearson -thresh 1.0 "$BASE/11_canonical_pattern_export/canonical_positive_patterns.meme" "$JASPAR"
"$PYTHON_BIN" scripts/Fig2_summarize_canonical_JASPAR2026_Tomtom.py
