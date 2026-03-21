from .physics import structure
from .parameters import ParameterScan
from .dimensionless import compute_dimensionless
from .physics.timescales import TIMESCALE_REGISTRY, compute_timescale
from .physics.phases import build_phases

import numpy as np
import inspect


class MultiphaseModel:
    def __init__(self, config, nH, T_c, Chi):
        self.cfg = config
        self.nH = nH
        self.T_c = T_c
        self.Chi = Chi        
        
    def run(self):
        # -------------------------------------------------
        # Build parameter grid
        # -------------------------------------------------
        scan = ParameterScan(
            nH_c=self.nH,
            T_c=self.T_c,
            Chi=self.Chi
        )

        grid = scan.build_grid()
        nH_c = grid["nH_c"]
        T_c  = grid["T_c"]
        Chi  = grid["Chi"]

        # -------------------------------------------------
        # Build thermodynamic phases
        # -------------------------------------------------
        phases = build_phases(nH_c, T_c, Chi, self.cfg)

        # -------------------------------------------------
        # Cloud structure scale (cold phase reference)
        # -------------------------------------------------
        cold = phases["cold"]
        Lj = structure.L_jeans(
            cold.rho,
            cold.cs
        )        
        
        if self.cfg.Lc== 0.0:
            L_c = Lj / self.cfg.NL
        else:
            L_c = self.cfg.Lc * np.ones_like(nH_c)

        # -------------------------------------------------
        # Mean free path and Knudsen number
        # -------------------------------------------------
        L_mfp = structure.L_mfp(
            cold.nH,
            cold.T,
            Chi,
            X=self.cfg.X
        )

        Kn = L_mfp / L_c * 100

        # -------------------------------------------------
        # Compute timescales
        # -------------------------------------------------
        
        times_cales = {}                    
                    
        for ts_name, entry in TIMESCALE_REGISTRY.items():
            func = entry["func"]
            valid_phases = entry["phases"]
        
            for phase_name, phase in phases.items():
                if phase_name not in valid_phases:
                    continue  # skip phases not intended for this timescale
                phase_args = {
                    "T": phase.T,
                    "rho": phase.rho,
                    "nH": phase.nH,
                    "n": phase.n,
                    "m0": phase.m0,
                    "cs": phase.cs,
                    "B": phase.B,
                    "L_c": L_c,
                    "Chi": Chi,
                    "cfg": self.cfg,
                    "phase_name": phase_name
                }
                value = compute_timescale(func, phase_args)
                key = f"{ts_name}_{phase_name}"
                times_cales[key] = value

        # -------------------------------------------------
        # Add non-phase quantities
        # -------------------------------------------------
        times_cales["Kn"] = Kn
        
        # -------------------------------------------------
        # Compute dimensionless numbers
        # -------------------------------------------------
        dim = compute_dimensionless(times_cales, dim_to_plot=self.cfg.dim_to_plot)

        return grid, L_c, dim
