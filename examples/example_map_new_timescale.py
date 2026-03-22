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
dim_to_plot = ["Da","Re_MHD","Kn","Fi","Fi_mix"]# Set additional parameters
cfg = ModelConfig(resolution=resolution,
                  Mach=1,
                  NL=2,
                  dim_to_plot=dim_to_plot,
                  #eps_cond=1e-2,
                  Lc=kpc_cgs,
                  )

# ================================================================== #
# =========         CREATING USER-DEFINED TIMESCALE        ========= #
# ================================================================== #
from multiphase.physics.timescales import register_timescale, Timescale

@register_timescale("t_sh2", phases=("hot",))
def t_sh2(cs, L_c, Chi, cfg):
    """
    Shearing time [cgs]
    inputs:
        - cs_c : sound speed in the cold gas
        - L: cold gas characteristic scale
        - cfg.Mach: flow Mach number        
    outputs:
        - shearing time
    """
    
    Mtot = cfg.Mach*np.sqrt(Chi)/(np.sqrt(Chi)+1)
    alpha = 0.21*(0.8*np.exp(-3*Mtot)+0.2)    
    return L_c/(cfg.Mach * cs)/alpha * 10

register_timescale(Timescale(
            name = 't_sh2',
            phases=("hot",),
            func= t_sh2
        ))



# ================================================================== #
# =========     MODIFYING EXISTING DIMENSIONLESS NUM.      ========= #
# ================================================================== #
from multiphase.dimensionless import DIMENSIONLESS_REGISTRY

DIMENSIONLESS_REGISTRY["Da"].lim = 1
DIMENSIONLESS_REGISTRY["Da"].color = "red"
DIMENSIONLESS_REGISTRY["Da"].formula=lambda ts: ts["t_sh2_hot"] / ts["t_cool_mix"]


# ================================================================== #
# =========     USING THE PACKAGE AND CREATING THE MAP     ========= #
# ================================================================== #
model = MultiphaseModel(cfg, nH,T,Chi)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)
imgname = '../figures/new_map'
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf') 