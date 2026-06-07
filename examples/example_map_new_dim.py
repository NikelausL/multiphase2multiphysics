# -*- coding: utf-8 -*-
"""
Example of a map with a user-defined dimensionless number,
for cold gas in the CGM, 
accounting for shear-instabilities, radiative cooling and thermal conduction
"""
import numpy as np
from multiphase import ModelConfig, MultiphaseModel
from multiphase.plotting import plot_map

# ================================================================== #
# =========              INITIAL PARAMETERS                ========= #
# ================================================================== #
kpc_cgs = 3.086e18 * 1000  # cm
# Resolution
resolution = 500
# Dimensionless numbers to plot (Reynolds, Damkholer, Field (mixing layer), Field + user defined number "Da2"
dim_to_plot = ["Re_MHD","Da","Fi_mix","Fi","Da2"]

# ================================================================== #
# =========                CONFIGURATION                 ========= #
# ================================================================== #
# initialise model configuration
cfg = ModelConfig(dim_to_plot=dim_to_plot,resolution=resolution,)

# Set the multiphase parameters (only two should vary)
# cold gas number density (nH_c)
cfg.set("nH_c", np.logspace(-5.5, 2, resolution))
# cold gas temperature (T_c)
cfg.set("T_c", 1.e4)
# cold gas characteristic size (L_c)
cfg.set("L_c", np.logspace(-3, 1, resolution)*kpc_cgs)
cfg.params["L_c"].plot_fac= kpc_cgs
# density ratio between cold and hot gas (chi)
cfg.set("Chi", 100.)
# Mach number based on the hot phase sound speed
cfg.set("Mach", 1.)

# Optional axis control
cfg.set("x", "L_c")
cfg.set("y", "nH_c")

# ================================================================== #
# =========  CREATING USER-DEFINED DIMENSIONLESS NUM.      ========= #
# ================================================================== #
from multiphase.dimensionless import register_dimensionless, DimensionlessNumber
# Do not forget to add the number name in dim_to_plot
register_dimensionless(DimensionlessNumber(
            name="Da2",
            label=r"$\rm Da_2$",
            color="#2E86AB",
            lim=10,
            contour_dir=-1,
            keyword="Condensation++",
            lstyle = '-',
            formula=lambda ts: ts["t_sh_hot"] / ts["t_cool_mix"]
        ))

# ================================================================== #
# =========     MODIFYING EXISTING DIMENSIONLESS NUM.      ========= #
# ================================================================== #
from multiphase.dimensionless import DIMENSIONLESS_REGISTRY

DIMENSIONLESS_REGISTRY["Da"].lim = 2
DIMENSIONLESS_REGISTRY["Da"].color = "red"
DIMENSIONLESS_REGISTRY["Da"].formula=lambda ts: ts["t_KH_hot"] / ts["t_cool_mix"]

# ================================================================== #
# =========     USING THE PACKAGE AND CREATING THE MAP     ========= #
# ================================================================== #

model = MultiphaseModel(cfg)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)

imgname = '../figures/new_map'
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  