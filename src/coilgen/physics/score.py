"""The benchmark score in JAX; same formulas as ``coilgen.analysis.scoring`` (tested equal)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from coilgen.analysis.scoring import ALPHA, LOWER_BOUND, STRICT_TOL, TARGET_FLOOR


def violations(achieved: jax.Array, target: jax.Array) -> jax.Array:
    """Normalised violations ``[..., 4]`` (``inf`` for non-finite values)."""
    raw = jnp.where(LOWER_BOUND, target - achieved, achieved - target)
    v = jnp.maximum(raw / jnp.maximum(jnp.abs(target), TARGET_FLOOR), 0.0)
    return jnp.where(jnp.isfinite(achieved) & jnp.isfinite(target), v, jnp.inf)


def score(v: jax.Array) -> jax.Array:
    return jnp.exp(-(v / ALPHA).mean(-1))


def strict(v: jax.Array) -> jax.Array:
    return (v <= STRICT_TOL).all(-1)
