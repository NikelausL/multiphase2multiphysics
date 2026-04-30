import numpy as np
from dataclasses import dataclass

@dataclass
class ParameterScan:
    params: dict   # {"nH_c": ..., "T_c": ..., ...}
    x_name: str
    y_name: str

    def build_grid(self):
        arrays = {}
        scalars = {}

        # -----------------------------
        # Separate arrays vs scalars
        # -----------------------------
        for key, val in self.params.items():
            arr = np.asarray(val)

            if arr.ndim == 0:
                scalars[key] = float(arr)
            elif arr.ndim == 1:
                arrays[key] = arr
            else:
                raise ValueError(f"{key} must be scalar or 1D array")

        # -----------------------------
        # Validate axes
        # -----------------------------
        if self.x_name not in arrays or self.y_name not in arrays:
            raise ValueError(
                f"x='{self.x_name}' and y='{self.y_name}' must be varying parameters"
            )

        x_arr = arrays[self.x_name]
        y_arr = arrays[self.y_name]

        # -----------------------------
        # Build meshgrid
        # -----------------------------
        X, Y = np.meshgrid(x_arr, y_arr, indexing="ij")

        grid = {}

        # assign varying axes
        grid[self.x_name] = X
        grid[self.y_name] = Y

        # assign other parameters
        for key in self.params:
            if key == self.x_name or key == self.y_name:
                continue

            val = self.params[key]

            if key in scalars:
                grid[key] = scalars[key] * np.ones_like(X)
            else:
                raise ValueError(
                    f"Only two parameters can vary (got extra array: {key})"
                )

        grid["varied"] = (self.x_name, self.y_name)

        return grid