# -*- coding: utf-8 -*-
"""
Example of a deault map for cold gas in the CGM,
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
# Dimensionless numbers to plot (Reynolds, Damkholer, Field (mixing layer), Field)
dim_to_plot = ["Re_MHD","Da","Fi_mix","Fi",]

# ================================================================== #
# =========                CONFIGURATION                 ========= #
# ================================================================== #
# initialise model configuration
cfg = ModelConfig(dim_to_plot=dim_to_plot,resolution=resolution,)

# Set the multiphase parameters (only two should vary)
# cold gas number density (nH_c)
cfg.set("nH_c", np.logspace(-5.5, 2, 200))
# cold gas temperature (T_c)
cfg.set("T_c", 1.e4)
# cold gas characteristic size (L_c)
cfg.set("L_c", kpc_cgs)
# density ratio between cold and hot gas (chi)
cfg.set("Chi", np.logspace(1, 5.1, 200))
# Mach number based on the hot phase sound speed
cfg.set("Mach", 1.)

# Optional axis control
cfg.set("x", "nH_c")
cfg.set("y", "Chi")

# ================================================================== #
# =========     USING THE PACKAGE AND CREATING THE MAP     ========= #
# ================================================================== #

model = MultiphaseModel(cfg)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)

imgname = '../figures/new_map'
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  