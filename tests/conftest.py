"""Shared helpers for the astromultiphase test suite (run with: pytest)."""
import numpy as np
import pytest

from astromultiphase import ModelConfig, MultiphaseModel

PC_CGS = 3.086e18
L_C_TEST = 100. * PC_CGS     # cold-structure size used in most tests [cm]

# ModelConfig fields set as attributes rather than with cfg.set()
CONFIG_ATTRIBUTES = ("z", "Zmetal", "X", "dim_to_plot", "Fast_calc", "Beta_plasma")


def make_config(**settings):
    """ModelConfig with the given parameters (cfg.set) and attributes (z, Zmetal, ...)."""
    cfg = ModelConfig()
    cfg.set("L_c", L_C_TEST)
    for name, value in settings.items():
        if name in CONFIG_ATTRIBUTES:
            setattr(cfg, name, value)
        else:
            cfg.set(name, value)
    return cfg


@pytest.fixture
def run_model():
    """Run the model: run_model(nH_c=..., Chi=..., z=...) -> result dict."""
    def _run(**settings):
        return MultiphaseModel(make_config(**settings)).run()
    return _run


@pytest.fixture(scope="module")
def fiducial_result():
    """Single-point run at the default parameters (computed once per test module)."""
    return MultiphaseModel(make_config()).run()


def assert_finite_positive(values, name=""):
    values = np.asarray(values)
    assert np.all(np.isfinite(values)), f"{name}: non-finite values"
    assert np.all(values > 0), f"{name}: non-positive values"
