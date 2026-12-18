"""Run an ONNX submission on an :class:`~coilgen.eval.sets.EvalSet` like the official evaluator.

Inputs, types and output handling follow upstream ``leaderboard/src/backend`` (``marshal.py`` and
``onnx_model.py``; not an installed package, hence reimplemented): unscaled ``float32`` arrays,
``int64`` scalars, one instance per call, only the inputs the graph declares, ``float64`` outputs.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from coilgen.data import MAX_COILS
from coilgen.eval.sets import EvalSet

MAX_ONNX_BYTES = 50 * 1024 * 1024
REQUIRED_INPUTS = (
    "boundary_r_cos",
    "boundary_z_sin",
    "requirement_metrics",
    "n_field_periods",
    "n_coils_per_half_period",
)
OUTPUT_NAMES = ("coil_x_n", "coil_y_n", "coil_z_n", "currents")
TRACKS_KEY = "supported_tracks"
TRACKS_VALUES = ("fixed_shape", "fixed_shape,variable_shape")


@dataclass
class Predictions:
    """Padded coilsets aligned with an evaluation set.

    ``n_coils`` is the number of coils the model returned; 0 if it failed on the instance (see
    ``errors``, instance position -> message). ``coeffs`` is ``[n, MAX_COILS, 3, n_modes]``.
    """

    coeffs: np.ndarray
    currents: np.ndarray
    n_coils: np.ndarray
    inference_time_s: np.ndarray
    errors: dict[int, str]

    @property
    def mean_time_s(self) -> float:
        t = self.inference_time_s[np.isfinite(self.inference_time_s)]
        return float(t.mean()) if len(t) else float("nan")


def _session(path: Path | str):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def validate_onnx_contract(path: Path | str) -> tuple[list[str], list[str]]:
    """``(errors, supported tracks)`` of a submission; no errors means the leaderboard accepts it.

    Same checks as upstream ``inspect_onnx``, plus the 50 MiB limit checked before download.
    """
    errors = []
    size = Path(path).stat().st_size
    if size > MAX_ONNX_BYTES:
        errors.append(f"ONNX file is {size / 2**20:.1f} MiB; the limit is 50 MiB")
    try:
        session = _session(path)
    except Exception as exc:  # noqa: BLE001 - any load failure is a contract error
        return [*errors, f"Could not load ONNX model: {exc}"], []
    inputs = {i.name for i in session.get_inputs()}
    outputs = {o.name for o in session.get_outputs()}
    errors += [f"Missing required input tensor: {n!r}" for n in REQUIRED_INPUTS if n not in inputs]
    errors += [f"Missing required output tensor: {n!r}" for n in OUTPUT_NAMES if n not in outputs]
    tracks = session.get_modelmeta().custom_metadata_map.get(TRACKS_KEY)
    if tracks not in TRACKS_VALUES:
        errors.append(f"Invalid ONNX metadata {TRACKS_KEY}={tracks!r}; expected {TRACKS_VALUES}")
    return errors, [] if errors else tracks.split(",")


def model_inputs(eval_set: EvalSet, i: int) -> dict[str, np.ndarray]:
    """Raw ONNX feed of instance ``i``."""
    return {
        "boundary_r_cos": np.asarray(eval_set.r_cos[i], np.float32),
        "boundary_z_sin": np.asarray(eval_set.z_sin[i], np.float32),
        "requirement_metrics": np.asarray(eval_set.targets[i], np.float32),
        "n_field_periods": np.asarray(eval_set.nfp[i], np.int64),
        "n_coils_per_half_period": np.asarray(eval_set.n_coils[i], np.int64),
    }


def _coilset(outputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Model outputs as a float64 coilset dict; raises ``ValueError`` if it is malformed."""
    c = {k: np.asarray(outputs[k], dtype=float) for k in OUTPUT_NAMES}
    c["currents"] = c["currents"].reshape(-1)
    shape = c["coil_x_n"].shape
    if len(shape) != 2 or shape[1] % 2 == 0 or 0 in shape:
        raise ValueError(f"coil_x_n has shape {shape}; expected [n_coils, 2N + 1]")
    if {c["coil_y_n"].shape, c["coil_z_n"].shape} != {shape} or len(c["currents"]) != shape[0]:
        raise ValueError(f"inconsistent output shapes: { {k: v.shape for k, v in c.items()} }")
    return c


def predict(
    path: Path | str, eval_set: EvalSet, progress: Callable[[str], None] | None = None
) -> Predictions:
    """Predicted coilsets of the model at ``path`` for every instance of ``eval_set``."""
    from coilgen.eval.fast import pack_coilsets  # imports jax

    session = _session(path)
    names = {i.name for i in session.get_inputs()}
    n = len(eval_set)
    coilsets, times = [], np.full(n, np.nan)
    n_coils, errors = np.zeros(n, int), {}
    blank = {k: np.zeros((1, 1)) for k in OUTPUT_NAMES[:3]} | {"currents": np.zeros(1)}
    last = time.time()
    for i in range(n):
        feed = {k: v for k, v in model_inputs(eval_set, i).items() if k in names}
        coilset = blank
        try:
            t0 = time.perf_counter()
            raw = session.run(list(OUTPUT_NAMES), feed)
            times[i] = time.perf_counter() - t0
            c = _coilset(dict(zip(OUTPUT_NAMES, raw, strict=True)))
            n_coils[i] = len(c["currents"])
            if n_coils[i] <= MAX_COILS:  # more coils than any target has: scored 0 anyway
                coilset = c
        except Exception as exc:  # noqa: BLE001 - one bad instance scores 0, like upstream
            errors[i] = f"{type(exc).__name__}: {exc}"[:300]
        coilsets.append(coilset)
        if progress and time.time() - last > 20:
            last = time.time()
            progress(f"{i + 1}/{n} predictions")
    coeffs, currents, _ = pack_coilsets(coilsets)
    return Predictions(coeffs, currents, n_coils, times, errors)
