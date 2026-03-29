# -*- coding: utf-8 -*-
"""
Example of a deault map for cold gas in the CGM,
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
nH = np.logspace(-4.1, 2, resolution)
# Set the cold gas temperature and the temperature ratio between hot and cold phase
# One of them has to vary, and one of them should be fixed
T  = 1.5e4 #np.logspace(3, 5, resolution)# 
Chi = np.logspace(1, 4.1, resolution) # 1e2

# Dimensionless number to plot
#dim_to_plot = ["Da","Re_MHD","Kn","Fi","Fi_mix"]
dim_to_plot = ["Net_CR_str","Per_CR_str","Net_CR_e_Coulomb","Net_CR_pp"] 
dim_to_plot = ["Per_CR_str","Net_CR_pp","Net_CR_e_Coulomb","Net_CR_str",]


# Set additional parameters
cfg = ModelConfig(resolution=resolution,
                  Mach=1,
                  NL=2,
                  dim_to_plot=dim_to_plot,
                  E_CR_eV=1e11,
                  Lc=kpc_cgs,
                  )

# ================================================================== #
# =========   MODIFYING COLOR OF CR DIMENSIONLESS NUM.     ========= #
# ================================================================== #
from multiphase.dimensionless import DIMENSIONLESS_REGISTRY

DIMENSIONLESS_REGISTRY["Net_CR_str"].color = "#450920"
DIMENSIONLESS_REGISTRY["Net_CR_e_Coulomb"].color = "#A53860"
DIMENSIONLESS_REGISTRY["Net_CR_pp"].color = "#DA627D"
DIMENSIONLESS_REGISTRY["Net_CR_p_Coulomb"].color = "#FFA5AB"
DIMENSIONLESS_REGISTRY["Per_CR_str"].color = "#587B7F"



# ================================================================== #
# =========     USING THE PACKAGE AND CREATING THE MAP     ========= #
# ================================================================== #
model = MultiphaseModel(cfg, nH,T,Chi)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)
imgname = '../figures/new_map_CR_100GeV'
fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  