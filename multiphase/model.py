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
            L_c = Lj / self.cfg.get("NL")
        else:
            L_c = grid["L_c"]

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
        # Timescales
        # -------------------------------------------------
        times_cales = compute_all_timescales(phases, L_c, Chi,Mach, self.cfg)
        times_cales["Kn"] = Kn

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
