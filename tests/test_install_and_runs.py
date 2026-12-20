"""Installation, data files, and basic model runs (single point, 1D profile, 2D map)."""
from importlib.resources import files

import numpy as np
import pytest

import astromultiphase
from astromultiphase import ModelConfig
from astromultiphase.model import compute_quantities
from astromultiphase.physics.phases import build_phases
from astromultiphase.physics.quantities import TIMESCALE_REGISTRY, Timescale

from conftest import assert_finite_positive, make_config

# Quantities every run should produce, finite and positive
CORE_QUANTITIES = ["t_cool_mix", "t_adv_hot", "t_cond_mix", "t_visMHD_hot",
                   "L_jeans_cold", "L_crit_cold", "L_crit_hot", "L_Field_cold", "L_mfpi_hot"]


# ------------------------------------------------------------------ #
# Installation
# ------------------------------------------------------------------ #
def test_version_is_set():
    assert astromultiphase.__version__ not in ("", "unknown")


def test_package_data_installed():
    """Cooling tables and plot style must be shipped with the package."""
    cooling_dir = files("astromultiphase.cooling_dat")
    for table in ("cooling_heating_table_PIE.h5", "cooling_heating_table_CIE.h5"):
        assert cooling_dir.joinpath(table).is_file(), f"missing {table}"
    assert files("astromultiphase").joinpath("presentation.mplstyle").is_file()


# ------------------------------------------------------------------ #
# Model runs
# ------------------------------------------------------------------ #
def test_single_point_run(fiducial_result):
    assert fiducial_result["meta"]["kind"] == "scalar"
    for key in CORE_QUANTITIES:
        assert np.ndim(fiducial_result["quantities"][key]) == 0
        assert_finite_positive(fiducial_result["quantities"][key], key)


def test_profile_run(run_model):
    """Arrays of the same length give a 1D profile."""
    result = run_model(nH_c=np.logspace(-2, 1, 6), Chi=np.logspace(1, 3, 6))
    assert result["meta"]["kind"] == "profile"
    for key in CORE_QUANTITIES:
        assert np.shape(result["quantities"][key]) == (6,)
        assert_finite_positive(result["quantities"][key], key)


def test_map_run(run_model):
    """Arrays of different lengths give a 2D map, shape (len(x), len(y))."""
    result = run_model(nH_c=np.logspace(-2, 1, 5), Chi=np.logspace(1, 3, 4))
    assert result["meta"]["kind"] == "grid"
    for key in CORE_QUANTITIES:
        assert np.shape(result["quantities"][key]) == (5, 4)
        assert_finite_positive(result["quantities"][key], key)
    for name, value in result["dimensionless"]["value"].items():
        assert np.shape(value) == (5, 4), name


def test_L_c_zero_uses_jeans_length(run_model):
    """L_c = 0 means L_c = L_jeans,cold / NL."""
    result = run_model(L_c=0.)
    expected = result["quantities"]["L_jeans_cold"] / ModelConfig().get("NL")
    np.testing.assert_allclose(result["quantities"]["Lc_cold"], expected, rtol=1e-12)


# ------------------------------------------------------------------ #
# Clear errors
# ------------------------------------------------------------------ #
def test_unknown_parameter_raises():
    with pytest.raises(KeyError, match="not_a_parameter"):
        ModelConfig().set("not_a_parameter", 1.)


def test_unknown_dimensionless_number_raises(run_model):
    with pytest.raises(ValueError, match="Not_a_number"):
        run_model(dim_to_plot=("Da", "Not_a_number"))


def test_failing_quantity_is_reported(monkeypatch):
    """A quantity that raises is listed in the failures and announced by a warning."""
    def broken(T):
        raise ZeroDivisionError("deliberate failure")

    cfg = make_config()
    phases = build_phases(cfg.get("nH_c"), cfg.get("T_c"), cfg.get("Chi"), cfg)
    registry = {"t_broken": Timescale(name="t_broken", func=broken, phases=("hot",))}
    results, failures = compute_quantities(phases, registry, cfg.get("L_c"),
                                           cfg.get("Chi"), cfg.get("Mach"), cfg)
    assert results == {}
    assert "t_broken_hot" in failures and "deliberate failure" in failures["t_broken_hot"]

    # Through a full run: warning, and the other quantities are still computed
    monkeypatch.setitem(TIMESCALE_REGISTRY, "t_broken", registry["t_broken"])
    from astromultiphase import MultiphaseModel
    with pytest.warns(RuntimeWarning, match="t_broken_hot"):
        result = MultiphaseModel(cfg).run()
    assert "t_broken_hot" not in result["quantities"]
    assert "t_cool_mix" in result["quantities"]
