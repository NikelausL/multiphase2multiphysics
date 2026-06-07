from .physics import structure
from .parameters import ParameterScan
from .dimensionless import compute_dimensionless
from .physics.timescales import TIMESCALE_REGISTRY
from .physics.phases import build_phases

import numpy as np


class MultiphaseModel:

    def __init__(self, config):
        self.cfg = config

    def run(self):

        # -------------------------------------------------
        # Extract parameters from config
        # -------------------------------------------------
        params = {
            name: p.value for name, p in self.cfg.params.items()
        }

        # -------------------------------------------------
        # Determine axes
        # -------------------------------------------------
        x_name, y_name = self.cfg.get_axis_parameters()

        # -------------------------------------------------
        # Build grid
        # -------------------------------------------------
        scan = ParameterScan(params, x_name, y_name)
        grid = scan.build_grid()

        # unpack commonly used variables
        nH_c = grid["nH_c"]
        T_c  = grid["T_c"]
        Chi  = grid["Chi"]
        L_c  = grid["L_c"]
        Mach = grid["Mach"]

        # -------------------------------------------------
        # Build thermodynamic phases
        # -------------------------------------------------
        phases = build_phases(nH_c, T_c, Chi, self.cfg)

        # -------------------------------------------------
        # Cloud structure scale
        # -------------------------------------------------
        cold = phases["cold"]
        Lc_value = self.cfg.get("L_c")
        if np.isscalar(Lc_value) and Lc_value == 0.0:
            # Compute L_c from Jeans length            
            Lj = structure.L_jeans(
                cold.rho,
                cold.cs
            )
            grid["L_c"] = Lj / self.cfg.get("NL")
        L_c = grid["L_c"]

        # -------------------------------------------------
        # Timescales
        # -------------------------------------------------
        times_cales = compute_all_timescales(phases, L_c, Chi,Mach, self.cfg)
        

        # -------------------------------------------------
        # Mean free path and Knudsen number
        # -------------------------------------------------
        hot = phases["hot"]
        L_mfpi = structure.L_mfpi(
            hot.nH,
            hot.T,
            X=self.cfg.X
        )

        Kn = L_mfpi / L_c * 10
        
        Cool = L_c / structure.L_cool(times_cales["t_cool_mix"],hot.cs)
        
        times_cales["Kn"] = Kn
        times_cales["Cool"] = Cool

        # -------------------------------------------------
        # Dimensionless numbers
        # -------------------------------------------------
        dim = compute_dimensionless(times_cales, self.cfg)

        return grid, L_c, dim


# ==========================================================
# Timescales helper
# ==========================================================
def compute_all_timescales(phases, L_c, Chi, Mach, cfg):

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
                "Mach": Mach,
                "cfg": cfg,
                "phase_name": phase_name
            }

            try:
                results[f"{ts_name}_{phase_name}"] = ts_obj.compute(context)
            except Exception as e:
                print(f"[WARNING] {ts_name}_{phase_name} failed: {e}")
                results[f"{ts_name}_{phase_name}"] = np.full_like(L_c, np.nan)

    return results
