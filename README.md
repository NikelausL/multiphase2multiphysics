# 🌌 Multiphase → Multiphysics

A Python package to explore the physical regimes of multiphase astrophysical media through timescale competition and dimensionless numbers.

This tool allows you to:
- Compute thermodynamic properties of **cold**, **hot**, and **mixing** phases  
- Evaluate relevant **timescales** (cooling, conduction, MHD, cosmic rays, etc.)  
- Compute the **dimensionless numbers** (Da, Pe, Kn, …)  
- Visualize regime maps 

---

## 📦 Installation (local)

Clone the repository:

```bash
git clone https://github.com/<your-username>/multiphase2multiphysics.git
cd multiphase2multiphysics
```
Install in editable mode locally (until pulishing a package):

```bash
git clone https://github.com/<your-username>/multiphase2multiphysics.git
cd multiphase2multiphysics
```

## 🚀 Quick Example

```python
import numpy as np
from multiphase import ModelConfig, MultiphaseModel
from multiphase.plotting import plot_map


nH = np.logspace(-3.5, 2, 100) # cold gas hydrogen number density range
T  = 2.5e4                     # cold gas temperature
Chi = np.logspace(1, 4.1, 100) # hot/cold gas temperature ratio

# Dimensionless number to plot
dim_to_plot = ["Da","Fi","Fi_mix"]

# Set additional parameters
kpc_cgs = 3.086*1e21           # 1 kilo parsec in cgs
cfg = ModelConfig(resolution=100,          
                  Mach=1,                 # Mach number defined from the hot phase sound speed
                  dim_to_plot=dim_to_plot,
                  Lc=kpc_cgs,             # Characteristic length of the cold structure
                  )

model = MultiphaseModel(cfg, nH,T,Chi)
grid, L_c, dim = model.run()

fig, ax = plot_map(grid, L_c, dim, cfg)
imgname = '../figures/new_map'
fig.savefig(imgname+".pdf",bbox_inches='tight',dpi=600,format='pdf')  
```

## 🧠 Package Structure
multiphase/ <br />
│<br />
├── physics/            # Core physics modules<br />
│   ├── thermodynamics.py <br />
│   ├── structure.py <br />
│   ├── timescales.py <br />
│   ├── microphysics.py <br />
│   └── cooling_utils.py <br />
│ <br />
├── cooling_dat/        # Tabulated cooling data <br />
│ <br />
├── config.py           # Model configuration <br />
├── model.py            # Main pipeline <br />
├── phases.py           # Phase construction (cold/hot/mix) <br />
├── parameters.py       # Parameter scans <br />
├── dimensionless.py    # Dimensionless numbers registry <br />
├── plotting.py         # Visualization tools <br />
└── presentation.mplstyle <br />

## ⚙️ Key Concepts
🔹 Phases <br />
The model considers three phases: cold, hot, mixing layer. <br />
Each phase has its own:
- density (rho)
- temperature (T)
- sound speed (cs)
- magnetic field (B)
- etc. <br />
🔹 Timescales <br />
The timescales are defined for a given set of phase. For example, the cooling time is defined for phases=('mix').  <br />
🔹 Dimensionless number <br />
Most dimensionless numbers are mostly defined as the ratio of two timescales.

## 👤 Author
Developed by Nicolas Ledos
GitHub: https://github.com/NikelausL/