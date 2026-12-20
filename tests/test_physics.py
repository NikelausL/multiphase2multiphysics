"""Physical relations of the framework (paper Sect. 2): phases, Damkohler numbers, scalings, conduction."""
import numpy as np
import pytest

from astromultiphase.physics import constants as cst
from astromultiphase.physics.lengthscales import L_Field
from astromultiphase.physics.phases import build_phases, mixing_layer

from conftest import L_C_TEST, make_config


# ------------------------------------------------------------------ #
# Phases: isobaric contrast and mixing layer
# ------------------------------------------------------------------ #
def test_phase_construction():
    """chi = rho_c / rho_h = T_h / T_c; T_mix = (T_c T_h)^1/2; rho_mix = (rho_c rho_h)^1/2."""
    nH_c, T_c, chi = np.logspace(-2, 1, 4), 1e4, np.logspace(1, 3, 4)
    phases = build_phases(nH_c, T_c, chi, make_config())
    cold, hot, mix = phases["cold"], phases["hot"], phases["mix"]

    np.testing.assert_allclose(cold.rho / hot.rho, chi)
    np.testing.assert_allclose(hot.T / cold.T, chi)
    np.testing.assert_allclose(mix.T, np.sqrt(cold.T * hot.T))
    np.testing.assert_allclose(mix.rho, np.sqrt(cold.rho * hot.rho))
    np.testing.assert_allclose(mix.nH, np.sqrt(cold.nH * hot.nH))


def test_mass_density():
    """rho = n_H m_p / X (hydrogen mass fraction X)."""
    cfg = make_config()
    phases = build_phases(np.logspace(-2, 1, 4), 1e4, 100., cfg)
    for phase in phases.values():
        np.testing.assert_allclose(phase.rho, phase.nH * cst.mp_cgs / cfg.X)


@pytest.mark.parametrize("phase_name", ["cold", "mix", "hot"])
def test_mixing_layer_matches_build_phases(phase_name):
    """The mixing layer rebuilt from any phase equals the one built by build_phases."""
    cfg = make_config()
    chi = np.logspace(1, 3, 4)
    phases = build_phases(np.logspace(-2, 1, 4), 1e4, chi, cfg)
    p = phases[phase_name]
    ml = mixing_layer(phase_name, p.nH, p.T, chi, cfg)
    mix, cold, hot = phases["mix"], phases["cold"], phases["hot"]
    for name in ("nH", "T", "n", "ne", "rho", "m0"):
        np.testing.assert_allclose(getattr(ml, name), getattr(mix, name), rtol=1e-12, err_msg=name)
    np.testing.assert_allclose(ml.T_cold, cold.T, rtol=1e-12)
    np.testing.assert_allclose(ml.T_hot, hot.T, rtol=1e-12)
    np.testing.assert_allclose(ml.cs_hot, hot.cs, rtol=1e-12)


def test_field_length_independent_of_phase():
    """l_Fi describes the mixing layer: same value from the cold, mixing and hot phases."""
    cfg = make_config()
    chi = np.logspace(1, 3, 4)
    phases = build_phases(np.logspace(-2, 1, 4), 1e4, chi, cfg)
    l_Fi = {name: L_Field(p.nH, p.T, chi, cfg, name) for name, p in phases.items()}
    np.testing.assert_allclose(l_Fi["cold"], l_Fi["mix"], rtol=1e-10)
    np.testing.assert_allclose(l_Fi["hot"], l_Fi["mix"], rtol=1e-10)


# ------------------------------------------------------------------ #
# Damkohler numbers
# ------------------------------------------------------------------ #
def test_Da_definition(fiducial_result):
    """Da = t_adv,hot / t_cool,mix (paper Eq. 31)."""
    q = fiducial_result["quantities"]
    np.testing.assert_allclose(fiducial_result["dimensionless"]["value"]["Da"],
                               q["t_adv_hot"] / q["t_cool_mix"])


def test_Da_hot_equals_L_c_over_l_crit_hot(fiducial_result):
    """Da_hot = t_adv,hot / t_cool,hot = L_c / l_crit,hot."""
    q = fiducial_result["quantities"]
    np.testing.assert_allclose(q["t_adv_hot"] / q["t_cool_hot"], L_C_TEST / q["L_crit_hot"])


def test_Da_equals_L_c_over_l_crit_cold(fiducial_result):
    """Da = t_adv,hot / t_cool,mix = L_c / l_crit,cold."""
    np.testing.assert_allclose(fiducial_result["dimensionless"]["value"]["Da"],
                               L_C_TEST / fiducial_result["quantities"]["L_crit_cold"], rtol=1e-6)


# ------------------------------------------------------------------ #
# Scalings
# ------------------------------------------------------------------ #
def test_l_crit_proportional_to_Mach(run_model):
    """l_crit = v_sh t_cool with v_sh = M c_s,hot: l_crit is proportional to M."""
    l_M1 = run_model(Mach=1.)["quantities"]
    l_M3 = run_model(Mach=3.)["quantities"]
    for key in ("L_crit_cold", "L_crit_hot"):
        np.testing.assert_allclose(l_M3[key] / l_M1[key], 3.)


def test_advection_time_inversely_proportional_to_Mach(run_model):
    """t_adv,hot = L_c / (M c_s,hot)."""
    t_M1 = run_model(Mach=1.)["quantities"]["t_adv_hot"]
    t_M3 = run_model(Mach=3.)["quantities"]["t_adv_hot"]
    np.testing.assert_allclose(t_M1 / t_M3, 3.)


# ------------------------------------------------------------------ #
# Saturated conduction: k_eff = k_class / (1 + k_class / k_sat)
# ------------------------------------------------------------------ #
def test_conduction_unsaturated_limit(run_model):
    """For a very large saturation fraction, k_eff -> k_class: t_cond no longer depends on f_sat."""
    t_1e6 = run_model(f_sat=1e6)["quantities"]["t_cond_mix"]
    t_1e8 = run_model(f_sat=1e8)["quantities"]["t_cond_mix"]
    np.testing.assert_allclose(t_1e6, t_1e8, rtol=1e-5)


def test_conduction_saturation_slows_conduction(run_model):
    """Lower f_sat lowers k_sat, hence k_eff: t_cond increases monotonically as f_sat decreases."""
    f_sat_values = [1e2, 0.15, 1e-2, 1e-4]
    t_cond = [run_model(f_sat=f)["quantities"]["t_cond_mix"] for f in f_sat_values]
    assert np.all(np.diff(t_cond) > 0)
    # Strongly saturated: much slower than the classical (Spitzer) value
    assert t_cond[-1] > 1e3 * t_cond[0]


@pytest.mark.parametrize("key", ["L_Debye_hot", "L_mfp_HD_hot", "L_mfpe_hot", "L_mfpi_hot", "L_mfpie_hot"])
def test_hydrogen_fraction_reaches_length_scales(run_model, key):
    """cfg.X is used (not a fixed default) by the plasma length scales."""
    value_default = run_model()["quantities"][key]
    value_X07 = run_model(X=0.7)["quantities"][key]
    assert not np.isclose(value_X07, value_default, rtol=1e-6)


def test_ohmic_length_uses_hot_sound_speed(fiducial_result):
    """l_Ohm,cold = eta_O / v_sh, with the same v_sh = M c_s,hot as t_adv,hot."""
    from astromultiphase.physics import constants as c
    q = fiducial_result["quantities"]
    v_sh = L_C_TEST / q["t_adv_hot"]
    cold = build_phases(1., 1e4, 100., make_config())["cold"]
    sig_e = 8.28e-9 * np.sqrt(cold.T / 100.)
    eta_O = c.c_light_cgs**2 * c.me_cgs / (4. * np.pi) / c.e_cgs**2 * cold.n / cold.ne * sig_e
    np.testing.assert_allclose(q["L_Ohm_cold"], eta_O / v_sh, rtol=1e-10)
