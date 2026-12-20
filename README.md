# astromultiphase

[![tests](https://github.com/NikelausL/multiphase2multiphysics/actions/workflows/tests.yml/badge.svg)](https://github.com/NikelausL/multiphase2multiphysics/actions/workflows/tests.yml)

**Characteristic scales ruling astrophysical multiphase gas.**

`astromultiphase` computes the time scales, length scales and dimensionless
numbers of a cold gas structure embedded in a hot medium, with the mixing
layer between them, and draws regime maps of the dominant physics:
radiative cooling, shear, thermal conduction, viscosity, ambipolar diffusion
and cosmic-ray heating.

It is the companion code of Ledos, Gronke, Gaspari et al., *The critical
scales ruling astrophysical multiphase gas: application to the cosmic
evolution of the circum-galactic medium* (PASA, submitted), and is meant
for observers and simulators alike: give the properties of a system, get the
scales and regimes that govern it.

## Installation

Python ≥ 3.10. The dependencies (numpy, scipy, matplotlib, h5py, tqdm) are
installed automatically.

```bash
pip install git+https://github.com/NikelausL/multiphase2multiphysics.git
```

or, to modify the code:

```bash
git clone https://github.com/NikelausL/multiphase2multiphysics.git
cd multiphase2multiphysics
pip install -e .
```

Optional extras: `pip install -e ".[figures]"` adds `matplotlib-label-lines`,
used by the paper figure scripts, and `pip install -e ".[test]"` adds `pytest`
(see [Tests](#tests)).

A LaTeX installation is optional: if it is missing or incomplete, figures
use matplotlib's built-in maths rendering.

## Quick start

All inputs and outputs are in **cgs units**.

### Scales of a single system

```python
from astromultiphase import ModelConfig, MultiphaseModel

pc = 3.086e18                      # 1 parsec in cm

cfg = ModelConfig()                # Da, Fi, Fi_mix, Re_hot and Kn by default
cfg.set("nH_c", 1e-2)              # cold-gas hydrogen density [cm^-3]
cfg.set("T_c", 1e4)                # cold-gas temperature [K]
cfg.set("Chi", 100.)               # density contrast rho_cold / rho_hot
cfg.set("L_c", 100 * pc)           # size of the cold structure [cm]
cfg.set("Mach", 1.)                # shear Mach number (hot-phase sound speed)

result = MultiphaseModel(cfg).run()

for name, value in result["dimensionless"]["value"].items():
    print(f"{name:12s} = {float(value):.3g}")

lengths = result["quantities"]     # named "<quantity>_<phase>"
print(f"critical condensation length l_crit  = {float(lengths['L_crit_cold']) / pc:.3g} pc")
print(f"shattering length            l_shatter = {float(lengths['L_shatter_cold']) / pc:.3g} pc")
print(f"Field length (cold gas)      l_Fi    = {float(lengths['L_Field_cold']) / pc:.3g} pc")
```

### Regime map

Give arrays to two parameters (of **different lengths**: two arrays of the
same length are read as a 1D profile) and choose the axes:

```python
import numpy as np
from astromultiphase import ModelConfig, MultiphaseModel
from astromultiphase.plotting import plot_map

cfg = ModelConfig(dim_to_plot=["Da", "Fi", "Fi_mix", "Re_hot", "Kn"])
cfg.set("nH_c", np.logspace(-3, 3, 200))   # [cm^-3]
cfg.set("Chi", np.logspace(1, 4, 201))
cfg.set("L_c", 10 * 3.086e18)              # 10 pc [cm]
cfg.set("x", "nH_c")
cfg.set("y", "Chi")

result = MultiphaseModel(cfg).run()
fig, ax = plot_map(result, cfg)
fig.savefig("regime_map.png", bbox_inches="tight", dpi=200)
```

## Main concepts

**Phases.** Every system has three components: the `cold` structure, the
`hot` ambient medium and the `mix`ing layer between them, assumed in pressure
equilibrium (T_mix = (T_c T_h)^1/2, rho_mix = (rho_c rho_h)^1/2).

**Cold-gas temperature and cooling.** Cooling and heating rates come from
CLOUDY tables (photo-ionisation equilibrium with the Haardt & Madau 2012 UV
background), at redshift `cfg.z` (default 2) and metallicity `cfg.Zmetal`
(default 0.1 Z_sun; tables from 10^-3 to 1 Z_sun). With `cfg.set("T_c", 0)`
the cold gas is placed at its equilibrium temperature: the warmest thermally
stable equilibrium between 10 K and 10^5.5 K. For z = 2 and Z = 0.1 Z_sun the
warm (~10^4 K) branch ends near n_H,c ≈ 200 cm^-3; above it only the cold
(~10^3 K) branch exists, so T_c drops there.

**Transport.** Thermal conduction (electrons) and viscosity (ions) follow
Spitzer/Braginskii, limited by saturation: k_eff = k_class / (1 + k_class/k_sat).
The saturation fraction `f_sat` (default 0.15) and the transport efficiency
`eps_cond` (default 1) are set with `cfg.set()`.

**Quantities.** Time scales and length scales are computed for the phases
they apply to, and stored as `"<quantity>_<phase>"`, e.g. `t_cool_mix`
(cooling time of the mixing layer) or `L_mfpi_hot` (ion mean free path in the
hot gas), in `result["quantities"]`.

**Dimensionless numbers** compare two quantities, e.g. the Damköhler number
`Da = t_adv_hot / t_cool_mix`. The available names are the keys of
`astromultiphase.dimensionless.DIMENSIONLESS_REGISTRY`; choose them with
`ModelConfig(dim_to_plot=[...])`.

**Adding your own.** New time scales and dimensionless numbers can be
registered in a few lines and are then computed and plotted like the
built-in ones:

```python
import numpy as np
from astromultiphase.physics.quantities import register_timescale
from astromultiphase.dimensionless import DimensionlessNumber, register_dimensionless

@register_timescale("t_sound_crossing", phases=("cold",))
def t_sound_crossing(L_c, cs):
    """Sound-crossing time of the cold structure [s]."""
    return L_c / cs

register_dimensionless(DimensionlessNumber(
    name="Cooling_vs_crossing",
    label=r"$t_{\rm cool}/t_{\rm sc}$",
    formula=lambda q: q["t_cool_mix"] / q["t_sound_crossing_cold"],
    lim=1,
))
```

A time-scale function may ask, by argument name, for `T`, `rho`, `nH`, `n`,
`ne`, `m0`, `cs`, `B` (all in the phase being computed), `L_c`, `Chi`,
`Mach`, `cfg` and `phase_name`.

## Examples

The `examples/` folder contains complete scripts:

| Script | Shows |
|---|---|
| `example_map.py` | regime map in the (n_H,c, chi) plane |
| `example_map_new_dim.py` | adding and modifying dimensionless numbers, map in the (L_c, n_H,c) plane |
| `example_map_new_timescale.py` | adding a time scale (cloud-crushing time) |
| `example_map_CR.py` | cosmic-ray heating |

`examples/paper_figures/` contains the scripts that produce every figure of
the paper. They write to a `figures/` folder at the repository root and need
`matplotlib-label-lines` (`pip install -e ".[figures]"`).

| Script | Paper figure |
|---|---|
| `fig2.py` | regime atlas in the (n_H,c, chi) plane, for several L_c |
| `fig3.py` | length scales vs n_H,c (cold, mixing layer, hot) |
| `fig4.py` | length scales vs chi |
| `fig5.py` | CGM model: density, shear velocity and Mach number profiles |
| `fig6.py` | length scales vs radius in a halo |
| `fig7.py` | length scales vs halo mass (inner and outer CGM) |
| `fig8.py` | regimes across cosmic time in the (z, M_h) plane |
| `figA1.py` | sensitivity to f_h, Z, M and eps_trans (Appendix A) |

`halo_utils.py` (halo and CGM model) and `Press_Schechter_utils.py` (halo
growth tracks) are helpers used by these scripts.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The suite (`tests/`) runs in about a second: installation and data files,
single-point, profile and map runs, the cooling equilibrium, and the physical
relations of the framework (phases, Damköhler numbers, scalings, saturated
conduction).

## Package structure

```
astromultiphase/
├── config.py           # ModelConfig: parameters and options
├── model.py            # MultiphaseModel: the computation pipeline
├── parameters.py       # parameter scans (single value, profile, map)
├── dimensionless.py    # dimensionless numbers and their registry
├── plotting.py         # plot_map and figure style
├── plotting_utils.py   # placement of contour labels
├── physics/
│   ├── phases.py           # cold, hot and mixing-layer properties (build_phases, mixing_layer)
│   ├── timescales.py       # registered time scales
│   ├── lengthscales.py     # registered length scales
│   ├── microphysics.py     # plasma and atomic rates
│   ├── cooling_utils.py    # cooling rates and thermal equilibrium
│   ├── quantities.py       # registration of time and length scales
│   ├── thermodynamics.py
│   └── constants.py
└── cooling_dat/        # CLOUDY cooling tables (PIE with the Haardt & Madau 2012 UV background, and CIE)
```

## Citation

If you use `astromultiphase`, please cite the in-coming paper (submitted, soon in arxiv, see
`CITATION.cff`).

## License

BSD 3-Clause License, see [`LICENSE`](LICENSE).

## Author

Nicolas Ledos — https://github.com/NikelausL
