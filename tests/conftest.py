from pathlib import Path

import pytest


def cpu_has_avx() -> bool:
    try:
        return " avx " in f" {Path('/proc/cpuinfo').read_text()} ".replace("\n", " ")
    except OSError:
        return True  # non-Linux: assume jaxlib works


requires_avx = pytest.mark.skipif(
    not cpu_has_avx(), reason="jaxlib wheels require AVX (missing on this CPU)"
)
