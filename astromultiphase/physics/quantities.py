import inspect
from dataclasses import dataclass
from typing import Callable, Tuple


# ==========================================================
# Base class
# ==========================================================

@dataclass
class PhysicalQuantity:
    """
    A registered physical quantity (time or length scale).

    func is computed for each phase in `phases`; its result is stored as
    "<name>_<phase>". label, color and lstyle are used for plots.
    """
    name: str
    func: Callable
    phases: Tuple[str, ...] = ("cold", "hot", "mix")
    label: str = ""
    color: str = "k"
    lstyle: str = "-"
    description: str = ""
    quantity_type: str = ""
    
    @property
    def unit(self):
        """Unit of the quantity (cgs)."""
        return ""    

    def compute(self, context):
        """
        Call the underlying function using only
        compatible arguments from context.
        """
        sig = inspect.signature(self.func)

        kwargs = {
            k: v
            for k, v in context.items()
            if k in sig.parameters
        }

        return self.func(**kwargs)


# ==========================================================
# Quantity types
# ==========================================================

@dataclass
class Timescale(PhysicalQuantity):
    """A registered time scale [s]."""
    quantity_type: str = "time"    
    @property
    def unit(self):
        return "s"
    
    pass


@dataclass
class LengthScale(PhysicalQuantity):
    """A registered length scale [cm]."""
    quantity_type: str = "length"
    
    @property
    def unit(self):
        return "cm"
    
    pass


# ==========================================================
# Registries
# ==========================================================

TIMESCALE_REGISTRY = {}
LENGTH_REGISTRY = {}


# ==========================================================
# Decorators
# ==========================================================

def register_timescale(name,phases=("cold","hot","mix"),**kwargs):
    """
    Decorator registering a time scale [s], computed for each phase in `phases`
    and stored as "<name>_<phase>" in result["quantities"].

    The function asks, by argument name, for any of:
        T, rho, nH, n, ne, m0, cs, B   properties of the phase being computed (cgs)
        L_c, Chi, Mach                 structure size, contrast, Mach number
        cfg, phase_name                the ModelConfig and "cold", "hot" or "mix"
    Extra keywords (label, color, lstyle, description) are used for plots.

    >>> @register_timescale("t_sound_crossing", phases=("cold",))
    ... def t_sound_crossing(L_c, cs):
    ...     return L_c / cs
    """

    def decorator(func):

        TIMESCALE_REGISTRY[name] = Timescale(
            name=name,
            func=func,
            phases=phases,
            **kwargs
        )

        return func

    return decorator


def register_lengthscale(name, phases=("cold", "hot", "mix"),**kwargs):
    """
    Decorator registering a length scale [cm]: same rules as register_timescale.
    """

    def decorator(func):

        LENGTH_REGISTRY[name] = LengthScale(
            name=name,
            func=func,
            phases=phases,
            **kwargs
        )

        return func

    return decorator
