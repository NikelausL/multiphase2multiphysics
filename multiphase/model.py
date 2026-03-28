from .physics import structure
from .parameters import ParameterScan
from .dimensionless import compute_dimensionless
from .physics.timescales import TIMESCALE_REGISTRY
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
        times_cales = compute_all_timescales(phases, L_c, Chi, self.cfg)
        times_cales["Kn"] = Kn
        
        # -------------------------------------------------
        # Compute dimensionless numbers
        # -------------------------------------------------
        dim = compute_dimensionless(times_cales,self.cfg)

        return grid, L_c, dim
    
def compute_all_timescales(phases, L_c, Chi, cfg):

    results = {}

    for ts_name, ts_obj in TIMESCALE_REGISTRY.items():
        for phase_name, phase in phases.items():

            if phase_name not in ts_obj.phases:
                continue

            context = {
                "T": phase.T,
                "rho": phase.rho,
                "nH": phase.nH,
                "n": phase.n,
                "ne": phase.n,
                "m0": phase.m0,
                "cs": phase.cs,
                "B": phase.B,
                "L_c": L_c,
                "Chi": Chi,
                "cfg": cfg,
                "phase_name": phase_name
            }

            try:
                results[f"{ts_name}_{phase_name}"] = ts_obj.compute(context)
            except Exception:
                continue

    return results
