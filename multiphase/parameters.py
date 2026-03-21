import numpy as np
from dataclasses import dataclass
from typing import Optional, Union

ArrayLike = Union[np.ndarray, list, tuple]

@dataclass
class ParameterScan:
    nH_c: ArrayLike
    T_c: Optional[ArrayLike] = None
    Chi: Optional[ArrayLike] = None

    def build_grid(self):
        nH_c = np.asarray(self.nH_c)

        is_T_array  = np.ndim(self.T_c)  == 1
        is_Chi_array = np.ndim(self.Chi) == 1

        if is_T_array and is_Chi_array:
            raise ValueError("Only one of Tc or Chi can be an array.")

        if not is_T_array and not is_Chi_array:
            raise ValueError("One of Tc or Chi must be an array.")

        if is_T_array:
            T_c = np.asarray(self.T_c)
            Chi = float(self.Chi)

            nH_2D = nH_c[:, None] * np.ones_like(T_c)[None, :]
            T_2D  = np.ones_like(nH_c)[:, None] * T_c[None, :]
            Chi_2D = Chi * np.ones_like(nH_2D)

            varied = "T"

        else:
            Chi = np.asarray(self.Chi)
            T_c  = float(self.T_c)

            nH_2D = nH_c[:, None] * np.ones_like(Chi)[None, :]
            Chi_2D = np.ones_like(nH_c)[:, None] * Chi[None, :]
            T_2D  = T_c * np.ones_like(nH_2D)

            varied = "Xi"

        return {
            "nH_c": nH_2D,
            "T_c": T_2D,
            "Chi": Chi_2D,
            "varied": varied
        }
