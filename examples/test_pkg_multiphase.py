import numpy as np
import sys
from multiphase import ModelConfig, MultiphaseModel
from multiphase.plotting import plot_map

kpc_cgs = 3.086*1e18 * 1000     # cm                    1 kilo parsec


resolution = 500
nH = np.logspace(-3.5, 2, resolution)
T  = 1.5e4 # np.logspace(3, 5, cfg.resolution)
Chi = np.logspace(1, 3.1, resolution)

dim_to_plot = ["Da","Pe","Ka","Fi","Fi_mix","eta0","eta_i","Re","Kn"]
dim_to_plot = ["Pe","Ka","Re","Da","Kn","Fi","Fi_mix"]

dim_to_plot = ["Da","Pe","Ka","Fi","Fi_mix","eta0","eta_i","Re_MHD","Kn","Pe_mix"]


dim_to_plot = ["Da","Re_MHD","Re_A","Kn","Fi","Fi_mix","Pe"] #,"Ka"]

dim_to_plot = ["Net_pp_c","Net_pp_mix","Net_coulomb_c","Net_coulomb_mix",
               "Net_stream_c","Net_stream_c","Pe_CR_p","Re_CR_p","Pr_CR_p"]

dim_to_plot = ["Net_pp_c","Pr_CR_p","Net_coulomb_c","Net_pp_mix","Net_coulomb_mix",
               "Net_stream_c","Net_stream_mix","Pe_CR_p","Re_CR_p"] 

dim_to_plot = ["Re_CR_p","Net_stream_mix","Pe_CR_p","Net_coulomb_mix","Pr_CR_p","Net_pp_mix"] 



cfg = ModelConfig(resolution=resolution,Mach=1,NL=2,dim_to_plot=dim_to_plot,Lc=kpc_cgs,E_CR_eV=1e11)
model = MultiphaseModel(cfg, nH,T,Chi)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)
imgname = '../figures/multiphase_pkg_map_CR_100GeV'
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  
#fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  