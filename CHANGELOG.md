# Changelog

All notable changes to `astromultiphase` are listed here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the version numbers follow [Semantic Versioning](https://semver.org/).


## [0.1.0] - 2026-12-20

First test release, accompanying Ledos, Gronke, Gaspari et al.,
*The critical scales ruling astrophysical multiphase gas: application to the
cosmic evolution of the circum-galactic medium* (PASA, submitted).

### Changed
- `PT_eq` returns, by default, the warm (photo-ionised, T ~ 10^4 K) equilibrium only
  (`branch="warm"`): the equilibrium curve P_eq(n_H) is kept up to its first
  pressure maximum, and pressures above it return NaN (no warm equilibrium).
  Previously, warm and cold equilibria were sorted together by pressure, so that
  T_eq could jump between ~6000 K and a few 100 K at neighbouring pressures.
  The former behaviour is available with `branch="all"`.
- Paper figures (`examples/paper_figures/halo_utils.py`): the hot gas follows the
  Komatsu & Seljak (2001) polytrope in temperature as well as in density, so that
  chi, the hot sound speed and the Mach number vary with radius; the cold gas is in
  thermal and pressure equilibrium with the hot gas at each radius
  (`PT_eq(P_hot(r))`), instead of the density scaled as P_hot at constant T_cold.
  Fig. 8 stops at z = 5.5 and shows in dark grey the haloes where the cold gas has
  no warm equilibrium.


### Added
- Cold, hot and mixing-layer phases (`build_phases`, `mixing_layer`), with an
  isobaric density contrast chi and per-phase ionisation fractions.
- Registered time scales (cooling, advection, shear, conduction, viscosity,
  Alfven, ambipolar diffusion, recombination, cosmic-ray heating) and length
  scales (l_crit, Field, shattering, Jeans, viscous, mean free paths, ...),
  extendable with `register_timescale` and `register_lengthscale`.
- Dimensionless numbers (Da, Da_hot, Fi, Fi_mix, Re_hot, Re_mix, Kn, Pe, ...),
  extendable with `register_dimensionless`.
- Scalar, 1D-profile and 2D-map runs from scalar or array inputs (`ModelConfig.set`).
- Cooling and heating from CLOUDY tables (photo-ionisation equilibrium with the
  Haardt & Madau 2012 UV background, optional CIE), at redshift `cfg.z` and
  metallicity `cfg.Zmetal` (10^-3 to 1 Z_sun).
- `T_c = 0`: cold gas at its warmest thermally stable equilibrium temperature
  between 10 K and 10^5.5 K (`T_eq`); cold gas in pressure equilibrium (`PT_eq`).
- Regime maps (`plot_map`) with automatic placement of contour labels and
  keywords; package plot style (`use_style`) with a fallback when LaTeX is missing.
- Example scripts, and the scripts producing every figure of the paper
  (`examples/paper_figures/`, optional extra `[figures]`).
- Test suite (`pytest`, optional extra `[test]`) and continuous testing on
  GitHub Actions (Linux and Windows, Python 3.10 to 3.14).

### Fixed (since the development versions used for early drafts of the paper)
- Mass density `thermodynamics.dens` is now n_H m_p / X (it was 0.635 times
  too small): affects densities, sound speeds and every scale using them.
- The mixing layer is built in the same way everywhere (`mixing_layer`):
  `L_crit`, `L_Field`, `t_cond`, `L_nu`, `L_Ohm` and `L_Amb` now use the
  mixing-layer ionisation and heat capacity, and the hot-phase sound speed for
  the shear velocity. Da = L_c / l_crit,cold now holds exactly.
- `L_Field` evaluated from the hot phase used T_c = T_h Chi instead of T_h / Chi
  (affected l_nu,hot and Re_hot).
- Quantities asking for the electron density `ne` received the total density.
- `T_eq` no longer returns false equilibria (minima of |Lambda_net| that do not
  cross zero), and finds equilibria below 10^3 K; it is also ~100 times faster.
- `PT_eq` cached results without the metallicity; the model now passes `cfg.z`
  and `cfg.Zmetal` to `T_eq`.
- Ion, electron and electron-ion mean free paths are now distinct
  (`L_mfpi`, `L_mfpe`, `L_mfpie`; Kn uses `L_mfpie`), and the plasma length
  scales use `cfg.X`.
- Coulomb logarithm evaluated element-wise on maps.
- `L_shatter` and `t_cool_min` are computed by a vectorised scan of the isobar
  (`cooling_utils.isobaric_minimum`, about 25 times faster), from T_c to T_h for
  every point and every map pixel. `L_shatter` now uses the adiabatic sound speed
  (1.29 times larger than before). The former scipy versions, which could stop at
  a local minimum, are kept as `L_shatter2` and `t_cool_min2` and are skipped by
  default (`Fast_calc = True`).
- Harmless divide-by-zero and invalid-value warnings are no longer shown.
