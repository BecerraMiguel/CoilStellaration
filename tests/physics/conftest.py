import pytest

from tests.conftest import cpu_has_avx

# jaxlib needs AVX: without it these modules cannot even be imported.
collect_ignore_glob = [] if cpu_has_avx() else ["test_*.py"]


@pytest.fixture(autouse=True)
def _x64():
    """Physics tests run in float64 without leaking the setting into other tests."""
    import jax

    with jax.enable_x64(True):
        yield
