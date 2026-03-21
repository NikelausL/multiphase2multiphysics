# -*- coding: utf-8 -*-
"""
Example for cold gas in the CGM,
accounting for shear-instabilities, radiative cooling and thermal conduction
"""
import numpy as np
from multiphase import ModelConfig, MultiphaseModel
from multiphase.plotting import plot_map

kpc_cgs = 3.086*1e18 * 1000     # cm                    1 kilo parsec

# Define the resolution of the map
resolution = 500
# Define the cold gas hydrogen number density range
nH = np.logspace(-3.5, 2, resolution)
# Set the cold gas temperature and the temperature ratio between hot and cold phase
# One of them has to vary, and one of them should be fixed
T  = np.logspace(3, 5, resolution)# 2.5e4 # np.logspace(3, 5, cfg.resolution)
Chi = 1e2 #np.logspace(1, 4.1, resolution) # 1e2

# Dimensionless number to plot
dim_to_plot = ["Da","Re_MHD","Re_A","Kn","Fi","Fi_mix"] 
dim_to_plot = ["Da","Re_MHD","Kn","Fi","Fi_mix"]

# Set additional parameters
cfg = ModelConfig(resolution=resolution,
                  Mach=1,
                  NL=2,
                  dim_to_plot=dim_to_plot,
                  #eps_cond=1e-2,
                  Lc=kpc_cgs,
                  )
model = MultiphaseModel(cfg, nH,T,Chi)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)
imgname = '../figures/new_map'
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  