from tests.conftest import cpu_has_avx

# jaxlib needs AVX: without it these modules cannot even be imported.
collect_ignore_glob = [] if cpu_has_avx() else ["test_*.py"]
