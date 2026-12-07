"""Run the test suite in float64, as the experiments do."""

import jax

jax.config.update("jax_enable_x64", True)

import pytest  # noqa: E402


@pytest.fixture(autouse=True, scope="module")
def _clear_compiled():
    """Every alga.minimize call compiles fresh closures; one process running the whole suite
    otherwise keeps thousands of executables and runs out of memory mappings (vm.max_map_count)."""
    yield
    jax.clear_caches()
