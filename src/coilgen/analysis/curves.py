"""NumPy geometry of ``FourierXYZCoil`` curves for EDA (no JAX/DESC needed).

DESC layout of the ``2N + 1`` coefficients of each Cartesian component:
``[sin N, ..., sin 1, const, cos 1, ..., cos N]``, i.e. index ``j`` holds mode ``n = j - N`` with
basis ``cos(n s)`` for ``n >= 0`` and ``sin(|n| s)`` for ``n < 0``, parameter ``s in [0, 2 pi)``.

Coefficient arrays have shape ``[..., 3, 2N + 1]`` (x, y, z rows); lengths in metres with the
dataset normalisation R = 1 m. Gauge transformations implemented here (all leave the curve, and
hence every benchmark metric, unchanged):

- :func:`shift_origin`: ``r(s) -> r(s + delta)`` (origin of the parameter);
- :func:`reverse`: ``r(s) -> r(-s)`` (orientation; the current must change sign to keep B);
- permutation of the coils of a coilset (any order of the unique coils gives the same coilset).
"""

from __future__ import annotations

import numpy as np


def order_from_modes(n_modes: int) -> int:
    return (n_modes - 1) // 2


def mode_numbers(n_modes: int) -> np.ndarray:
    """Signed mode number of each coefficient index, shape ``[2N + 1]`` (``-N..N``)."""
    n = order_from_modes(n_modes)
    return np.arange(-n, n + 1)


def fourier_basis(s: np.ndarray, n_modes: int, derivative: int = 0) -> np.ndarray:
    """Basis (or its ``derivative``-th derivative) at ``s``, shape ``[len(s), 2N + 1]``."""
    s = np.asarray(s, dtype=float)[:, None]
    n = mode_numbers(n_modes)[None, :]
    k = np.abs(n)
    phase = k * s + derivative * np.pi / 2  # d^p/ds^p cos(ks) = k^p cos(ks + p pi/2)
    cos_part = np.cos(phase)
    sin_part = np.sin(phase)
    basis = np.where(n >= 0, cos_part, sin_part) * (k.astype(float) ** derivative)
    if derivative > 0:
        basis[:, n[0] == 0] = 0.0
    return basis


def evaluate(coeffs: np.ndarray, s: np.ndarray, derivative: int = 0) -> np.ndarray:
    """Points (or derivatives) of the curves, shape ``[..., len(s), 3]``."""
    basis = fourier_basis(s, coeffs.shape[-1], derivative)
    return np.einsum("...cm,sm->...sc", coeffs, basis)


def default_s(n_points: int = 128) -> np.ndarray:
    return np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)


def curvature(coeffs: np.ndarray, n_points: int = 256) -> np.ndarray:
    """Curvature ``|r' x r''| / |r'|^3`` (1/m), shape ``[..., n_points]``."""
    s = default_s(n_points)
    d1 = evaluate(coeffs, s, 1)
    d2 = evaluate(coeffs, s, 2)
    num = np.linalg.norm(np.cross(d1, d2), axis=-1)
    den = np.linalg.norm(d1, axis=-1) ** 3
    return num / np.maximum(den, 1e-300)


def centroid(coeffs: np.ndarray) -> np.ndarray:
    """Mean point of each curve over the parameter (the constant term), shape ``[..., 3]``."""
    return coeffs[..., order_from_modes(coeffs.shape[-1])]


def centroid_toroidal_angle(coeffs: np.ndarray) -> np.ndarray:
    """Toroidal angle ``phi = atan2(y, x)`` of each curve's centroid (rad, in (-pi, pi])."""
    c = centroid(coeffs)
    return np.arctan2(c[..., 1], c[..., 0])


def vector_area(coeffs: np.ndarray) -> np.ndarray:
    """Vector area ``(1/2) closed-integral r x dr`` (m^2), shape ``[..., 3]``.

    Exact in Fourier space: ``pi * sum_n n (a_n x b_n)`` with ``a_n``/``b_n`` the cos/sin vectors.
    Its sign along the local toroidal direction gives the curve's orientation.
    """
    nm = coeffs.shape[-1]
    n = order_from_modes(nm)
    out = np.zeros(coeffs.shape[:-2] + (3,))
    for k in range(1, n + 1):
        a = coeffs[..., :, n + k]
        b = coeffs[..., :, n - k]
        out += k * np.cross(a, b)
    return np.pi * out


def toroidal_unit_vector(phi: np.ndarray) -> np.ndarray:
    """``e_phi = (-sin phi, cos phi, 0)``, shape ``[..., 3]``."""
    return np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=-1)


def orientation(coeffs: np.ndarray) -> np.ndarray:
    """``sign(A . e_phi(phi_c))``: +1 if the coil circulates counter-clockwise about ``e_phi``."""
    phi = centroid_toroidal_angle(coeffs)
    return np.sign(np.einsum("...c,...c->...", vector_area(coeffs), toroidal_unit_vector(phi)))


def origin_poloidal_angle(coeffs: np.ndarray) -> np.ndarray:
    """Poloidal angle (rad) of the start point ``r(0)`` around the coil's centroid.

    Measured in the (R, Z) half-plane at the centroid's toroidal angle: ``atan2(dZ, dR)`` with
    ``dR``/``dZ`` the components of ``r(0) - centroid``. ``0`` = outboard midplane side.
    """
    c = centroid(coeffs)
    r0 = evaluate(coeffs, np.zeros(1))[..., 0, :]
    d = r0 - c
    phi = np.arctan2(c[..., 1], c[..., 0])
    e_r = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], axis=-1)
    d_r = np.einsum("...c,...c->...", d, e_r)
    return np.arctan2(d[..., 2], d_r)


def shift_origin(coeffs: np.ndarray, delta: np.ndarray | float) -> np.ndarray:
    """Coefficients of ``r(s + delta)``; ``delta`` broadcasts over the leading dims."""
    nm = coeffs.shape[-1]
    n = order_from_modes(nm)
    out = coeffs.copy()
    delta = np.asarray(delta, dtype=float)[..., None]
    for k in range(1, n + 1):
        a = coeffs[..., :, n + k]
        b = coeffs[..., :, n - k]
        c, s = np.cos(k * delta), np.sin(k * delta)
        out[..., :, n + k] = a * c + b * s
        out[..., :, n - k] = b * c - a * s
    return out


def reverse(coeffs: np.ndarray) -> np.ndarray:
    """Coefficients of ``r(-s)`` (flips the sign of every sine coefficient)."""
    n = order_from_modes(coeffs.shape[-1])
    out = coeffs.copy()
    out[..., :, :n] *= -1.0
    return out


def mode_energy(coeffs: np.ndarray) -> np.ndarray:
    """Energy per |n| (sum of squared cos+sin coefficients over x, y, z), shape ``[..., N + 1]``.

    By Parseval, ``mean_s |r(s) - c|^2 = (1/2) sum_{n>=1} energy_n``.
    """
    n = order_from_modes(coeffs.shape[-1])
    sq = (coeffs**2).sum(axis=-2)
    out = np.zeros(coeffs.shape[:-2] + (n + 1,))
    out[..., 0] = sq[..., n]
    for k in range(1, n + 1):
        out[..., k] = sq[..., n + k] + sq[..., n - k]
    return out


def canonicalize(
    coeffs: np.ndarray, currents: np.ndarray, n_coils: int, n_grid: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Canonical gauge for one coilset (A3 prototype).

    1. order coils by centroid toroidal angle;
    2. orientation: reverse coils with negative :func:`orientation` and flip their current;
    3. origin: shift ``s`` so that ``r(0)`` is the point of largest major radius ``R``.

    Args:
        coeffs: ``[n_coils_max, 3, 2N + 1]`` (only the first ``n_coils`` are used).
        currents: ``[n_coils_max]``.

    Returns:
        ``(coeffs, currents)`` of the first ``n_coils`` coils in canonical gauge.
    """
    c = coeffs[:n_coils].copy()
    j = currents[:n_coils].copy()
    order = np.argsort(centroid_toroidal_angle(c))
    c, j = c[order], j[order]
    flip = orientation(c) < 0
    c[flip] = reverse(c[flip])
    j[flip] = -j[flip]
    s = default_s(n_grid)
    pts = evaluate(c, s)
    radius = np.hypot(pts[..., 0], pts[..., 1])
    delta = s[np.argmax(radius, axis=-1)]
    return shift_origin(c, delta), j


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Symmetric mean nearest-neighbour distance between point sets ``[..., P, 3]`` (m).

    Invariant to the parametrisation (origin and orientation) of either curve.
    """
    d = np.linalg.norm(a[..., :, None, :] - b[..., None, :, :], axis=-1)
    return 0.5 * (d.min(axis=-1).mean(axis=-1) + d.min(axis=-2).mean(axis=-1))


def stellarator_symmetric_images(coeffs: np.ndarray, n_field_periods: int) -> np.ndarray:
    """Coefficients of the mirrored images of the unique coils (DESC ``CoilSet(sym=True)``).

    DESC reflects ``xyz`` through the plane of toroidal angle ``pi / NFP`` and then through
    ``z = 0``, and lists the mirrored coils in reverse order with currents ``-I[::-1]``. Since both
    reflections are linear maps of ``xyz``, the image coefficients are that map applied to the
    coefficients. Returns shape ``[n_coils, 3, 2N + 1]`` (already in DESC's reversed order).
    """
    ang = np.pi / n_field_periods
    normal = np.array([-np.sin(ang), np.cos(ang), 0.0])
    reflect_plane = np.eye(3) - 2 * np.outer(normal, normal)
    reflect_z = np.diag([1.0, 1.0, -1.0])
    m = reflect_z @ reflect_plane
    return np.einsum("ij,kjm->kim", m, coeffs)[::-1]
