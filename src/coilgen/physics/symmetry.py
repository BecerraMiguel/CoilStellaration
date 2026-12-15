"""Field-period and stellarator symmetry of a coilset.

Only the unique coils of one half field period are stored. The full coilset has ``2 N_FP`` images:
``N_FP`` rotations, each with and without the stellarator-symmetric partner ``(x, -y, -z)``, whose
current is reversed. Image 0 is the identity.
"""

from __future__ import annotations

import numpy as np


def image_maps(n_field_periods: int) -> tuple[np.ndarray, np.ndarray]:
    """``(maps [2 N_FP, 3, 3], current signs [2 N_FP])``."""
    maps, signs = [], []
    for period in range(n_field_periods):
        a = 2 * np.pi * period / n_field_periods
        rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
        maps += [rot, rot @ np.diag([1.0, -1.0, -1.0])]
        signs += [1.0, -1.0]
    return np.stack(maps), np.array(signs)
