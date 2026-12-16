#!/usr/bin/env python3

import sys
import runpy

import numpy as np


# ============================================================
# NumPy compatibility layer for legacy TensorFlow
#
# Older TensorFlow releases still reference aliases removed
# from NumPy >= 1.24, such as:
#
#   np.object
#   np.bool
#   np.int
#   np.float
#   np.complex
#   np.str
#
# Restore these aliases before TensorFlow is imported.
# This does NOT modify the installed NumPy package.
# ============================================================

_NUMPY_LEGACY_ALIASES = {
    "object": object,
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "str": str,
}


for name, value in _NUMPY_LEGACY_ALIASES.items():

    if name not in np.__dict__:

        setattr(
            np,
            name,
            value,
        )


# ============================================================
# Run the formal Fig2 TF-MoDISco script as __main__
#
# sys.argv is preserved, so arguments such as:
#
#   --help
#   --n_cores 8
#   --outdir ...
#
# work normally.
# ============================================================

TARGET_SCRIPT = (
    "scripts/"
    "Fig2_run_seed123_canonical_TFMoDISco_TF2compat.py"
)


if __name__ == "__main__":

    runpy.run_path(
        TARGET_SCRIPT,
        run_name="__main__",
    )
