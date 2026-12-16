#!/usr/bin/env python3

"""
Process-wide compatibility layer for legacy TensorFlow / TF-MoDISco.

Why this file exists
--------------------
The legacy TensorFlow version used by the established TF-MoDISco
environment still references NumPy aliases removed in NumPy >= 1.24,
for example:

    np.object
    np.bool
    np.int
    np.float
    np.complex
    np.str

A normal wrapper/launcher only fixes the parent Python process.
TF-MoDISco uses joblib/loky multiprocessing, whose worker processes
start fresh Python interpreters and import TensorFlow independently.

Python automatically imports a module named ``sitecustomize`` during
interpreter startup if the directory containing this file is on
PYTHONPATH. Therefore this compatibility patch is inherited by both:

    - the parent TF-MoDISco process
    - all joblib/loky worker processes

The installed NumPy package is NOT modified.
"""

import numpy as np


LEGACY_NUMPY_ALIASES = {
    "object": object,
    "bool": bool,
    "int": int,
    "float": float,
    "complex": complex,
    "str": str,
}


for name, builtin_type in LEGACY_NUMPY_ALIASES.items():

    if name not in np.__dict__:

        setattr(
            np,
            name,
            builtin_type,
        )
