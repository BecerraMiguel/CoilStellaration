"""NumPy evaluation of stellarator-symmetric plasma boundaries (ConStellaration convention).

``R(theta, phi) = sum_{m,n} r_cos[m, n] cos(m theta - NFP n phi)`` and
``Z(theta, phi) = sum_{m,n} z_sin[m, n] sin(m theta - NFP n phi)``, with arrays of shape
``[n_pol, n_tor]`` (m = 0..n_pol-1, n = -(n_tor-1)/2 .. (n_tor-1)/2). Lengths in metres, R0 ~ 1 m.
"""

from __future__ import annotations

import numpy as np


def surface_rz(
    r_cos: np.ndarray, z_sin: np.ndarray, nfp: int, theta: np.ndarray, phi: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(R, Z)`` on the tensor grid ``theta x phi``, each of shape ``[len(theta), len(phi)]``."""
    m = np.arange(r_cos.shape[0])[:, None]
    n = np.arange(r_cos.shape[1])[None, :] - r_cos.shape[1] // 2
    ang = (
        m[None, None] * theta[:, None, None, None] - n[None, None] * nfp * phi[None, :, None, None]
    )
    radius = (r_cos * np.cos(ang)).sum(axis=(-1, -2))
    z = (z_sin * np.sin(ang)).sum(axis=(-1, -2))
    return radius, z


def surface_points(
    r_cos: np.ndarray, z_sin: np.ndarray, nfp: int, n_theta: int = 128, n_phi: int = 384
) -> np.ndarray:
    """Cartesian points over the **full torus**, shape ``[n_theta * n_phi, 3]``."""
    theta = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    phi = np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    radius, z = surface_rz(r_cos, z_sin, nfp, theta, phi)
    pts = np.stack([radius * np.cos(phi), radius * np.sin(phi), z], axis=-1)
    return pts.reshape(-1, 3)


def major_radius(r_cos: np.ndarray) -> float:
    """``R0`` = the (m = 0, n = 0) coefficient of ``r_cos`` (what the circle baseline reads)."""
    return float(r_cos[0, r_cos.shape[1] // 2])
