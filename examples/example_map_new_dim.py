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
# =========              INITIALISE THE MAP                ========= #
# ================================================================== #
kpc_cgs = 3.086*1e18 * 1000     # cm                    1 kilo parsec
# Define the resolution of the map
resolution = 500
# Define the cold gas hydrogen number density range
nH = np.logspace(-3.5, 2, resolution)
# Set the cold gas temperature and the temperature ratio between hot and cold phase
# One of them has to vary, and one of them should be fixed
T  = 2.5e4 #np.logspace(3, 5, resolution)# 
Chi = np.logspace(1, 4.1, resolution) # 1e2

# Dimensionless number to plot
dim_to_plot = ["Da","Re_MHD","Kn","Fi","Fi_mix","Da2"]# Set additional parameters
cfg = ModelConfig(resolution=resolution,
                  Mach=1,
                  NL=2,
                  dim_to_plot=dim_to_plot,
                  #eps_cond=1e-2,
                  Lc=kpc_cgs,
                  )

# ================================================================== #
# =========  CREATING USER-DEFINED DIMENSIONLESS NUM.      ========= #
# ================================================================== #
from multiphase.dimensionless import register_dimensionless, DimensionlessNumber
# Do not forget to add the number name in dim_to_plot
register_dimensionless(DimensionlessNumber(
            name="Da2",
            label=r"$\rm Da$",
            color="#2E86AB",
            lim=10,
            contour_dir=-1,
            keyword="Condensation++",
            keyword_loc=1.7,
            z_order=3,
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
model = MultiphaseModel(cfg, nH,T,Chi)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)
imgname = '../figures/new_map'
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  