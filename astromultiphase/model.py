import warnings
from .physics.lengthscales import L_jeans
from .parameters import ParameterScan
from .dimensionless import compute_dimensionless
#import multiphase.physics
from .physics.quantities import TIMESCALE_REGISTRY, LENGTH_REGISTRY
from .physics.phases import build_phases
from .physics.cooling_utils import T_eq

import numpy as np


class MultiphaseModel:
    """
    Computes the scales and dimensionless numbers of a configuration.

    >>> result = MultiphaseModel(cfg).run()
    """

    def __init__(self, config):
        self.cfg = config

    def run(self):
        """
        Build the phases and compute all registered quantities and the
        dimensionless numbers of cfg.dim_to_plot.

        Returns a dict:
            "parameters"    : input parameters on the scan grid (cgs units)
            "quantities"    : time [s] and length [cm] scales, keyed "<name>_<phase>",
                              e.g. "t_cool_mix", "L_crit_cold"
            "dimensionless" : {"value": {name: array}, "meta": {name: DimensionlessNumber}}
            "meta"          : scan kind ("scalar", "profile" or "grid"), shape and axes

        Quantities that raise an error are left out, with a RuntimeWarning
        listing them and the reason.
        """
        # -------------------------------------------------
        # Normalize scalar/profile/grid parameters
        # -------------------------------------------------
        params = self.cfg.get_parameter_values()
    
        scan = ParameterScan(params)
        grid = scan.build_grid()
    
        # Parameters used by the physics
        nH_c = grid["nH_c"]
        
        def has_zero(x):
            dim =x.ndim
            if dim ==0:
                return x==0.
            else:
                return np.size(x[x==0])>0
        
        if has_zero(grid["T_c"]): grid["T_c"] = T_eq(grid["nH_c"], z=self.cfg.z, Z=self.cfg.Zmetal)   
        T_c = grid["T_c"]
        Chi = grid["Chi"]
        L_c = grid["L_c"]
        Mach = grid["Mach"]
    
        # -------------------------------------------------
        # Thermodynamic phases
        # -------------------------------------------------
        phases = build_phases(nH_c, T_c, Chi, self.cfg)
    
        # -------------------------------------------------
        # Cloud structure scale
        # -------------------------------------------------
        # L_c = 0 has the established meaning:
        # derive it from the Jeans length.
        Lc_input = self.cfg.get("L_c")
    
        if np.ndim(Lc_input) == 0 and Lc_input == 0.0:
            cold = phases["cold"]
            L_c = L_jeans(cold.rho, cold.cs) / self.cfg.get("NL")
            grid["L_c"] = L_c
    
        # -------------------------------------------------
        # Physical quantities
        # -------------------------------------------------
        timescale_registry = TIMESCALE_REGISTRY
        length_registry = LENGTH_REGISTRY
        if self.cfg.Fast_calc:
            timescale_registry = {
                name: quantity
                for name, quantity in TIMESCALE_REGISTRY.items()
                if name not in self.cfg.fast_skip_timescales
            }
            length_registry = {
                name: quantity
                for name, quantity in LENGTH_REGISTRY.items()
                if name not in self.cfg.fast_skip_lengthscales
            }
        quantities = {}
        failures = {}   # quantities that raised an error: {key: "ErrorType: message"}
    
        for registry in (timescale_registry, length_registry):
            values, errors = compute_quantities(
                phases, registry, L_c, Chi, Mach, self.cfg
            )
            quantities.update(values)
            failures.update(errors)

        # A failing quantity is always a problem (wrong input or a bug):
        # report it instead of silently dropping it.
        if failures:
            details = "\n".join(f"  {key}: {error}" for key, error in failures.items())
            warnings.warn(
                f"{len(failures)} quantit{'y' if len(failures) == 1 else 'ies'} "
                f"could not be computed and will be missing:\n{details}",
                RuntimeWarning, stacklevel=2,
            )
    
        # -------------------------------------------------
        # Dimensionless quantities
        # -------------------------------------------------
        dimensionless = compute_dimensionless(quantities, self.cfg, failures)
    
        # -------------------------------------------------
        # One unified result object
        # -------------------------------------------------
        parameter_names = self.cfg.get_parameter_values().keys()
    
        return {
            "parameters": {
                name: grid[name]
                for name in parameter_names
                if name in grid
            },
            "quantities": quantities,
            "dimensionless": { "value" : dimensionless["value"],
                              "meta": dimensionless["meta"],},
            "meta": {
                "kind": grid["kind"],
                "shape": grid["shape"],
                "axes": grid["axes"],
                "varying": grid["varying"],
            },
        }


# ==========================================================
# Quantities helper
# ==========================================================
def compute_quantities(phases, registry, L_c, Chi, Mach, cfg):
    """
    Compute all quantities of a registry, for every phase they apply to.

    Returns
    -------
    results : dict
        {"<name>_<phase>": array}, e.g. "t_cool_mix".
    failures : dict
        {"<name>_<phase>": "ErrorType: message"} for the quantities that
        raised an error (they are absent from `results`).
    """

    results = {}
    failures = {}

    for q_name, q_obj in registry.items():

        for phase_name, phase in phases.items():

            if phase_name not in q_obj.phases:
                continue

            context = {
                "T": phase.T,
                "rho": phase.rho,
                "nH": phase.nH,
                "n": phase.n,
                "ne": phase.ne,
                "m0": phase.m0,
                "cs": phase.cs,
                "B": phase.B,
                "L_c": L_c,
                "Chi": Chi,
                "Mach": Mach,
                "cfg": cfg,
                "phase_name": phase_name
            }

            key = f"{q_name}_{phase_name}"
            try:
                results[key] = q_obj.compute(context)
            except Exception as error:
                failures[key] = f"{type(error).__name__}: {error}"

    return results, failures
