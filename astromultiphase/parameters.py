import numpy as np
from dataclasses import dataclass


@dataclass
class ParameterScan:
    """
    Normalize scalar and 1D input parameters into broadcast-compatible arrays.

    Inference rules
    ---------------
    - Scalars are broadcast over the inferred scan shape.
    - All arrays with one common length define a 1D profile.
    - Arrays with two distinct lengths define a 2D grid.
      Arrays of equal length vary along the same grid axis.
    """

    params: dict

    def build_grid(self):
        """
        Broadcast the parameters on the scan grid.
        Returns {name: array} plus "shape", "kind" ("scalar", "profile" or "grid"),
        "axes" (parameter on each axis) and "varying" (parameters given as arrays).
        """
        arrays = {}
        scalars = {}

        for name, value in self.params.items():
            if value is None:
                continue

            array = np.asarray(value)

            if array.ndim == 0:
                scalars[name] = array.item()
            elif array.ndim == 1:
                if array.size == 0:
                    raise ValueError(f"Parameter '{name}' cannot be empty.")
                arrays[name] = array
            else:
                raise ValueError(
                    f"Parameter '{name}' must be a scalar or a 1D array; "
                    f"received shape {array.shape}."
                )

        # Scalar model
        if not arrays:
            return {
                **{name: np.asarray(value) for name, value in scalars.items()},
                "shape": (),
                "kind": "scalar",
                "axes": (),
                "varying": (),
            }

        groups = {}
        for name, array in arrays.items():
            groups.setdefault(array.size, []).append(name)

        lengths = tuple(groups)

        # Shared 1D profile
        if len(lengths) == 1:
            size = lengths[0]
            shape = (size,)
            grid = {name: array for name, array in arrays.items()}
            grid.update({
                name: np.full(shape, value)
                for name, value in scalars.items()
            })

            return {
                **grid,
                "shape": shape,
                "kind": "profile",
                "axes": (groups[size][0],),
                "varying": tuple(arrays),
            }

        # Implicit 2D grid
        if len(lengths) == 2:
            size_x, size_y = lengths
            shape = (size_x, size_y)
            grid = {}

            for axis, size in enumerate((size_x, size_y)):
                for name in groups[size]:
                    reshape = [1, 1]
                    reshape[axis] = size
                    grid[name] = np.broadcast_to(
                        arrays[name].reshape(reshape),
                        shape,
                    )

            grid.update({
                name: np.full(shape, value)
                for name, value in scalars.items()
            })

            return {
                **grid,
                "shape": shape,
                "kind": "grid",
                "axes": (groups[size_x][0], groups[size_y][0]),
                "varying": tuple(arrays),
            }

        raise ValueError(
            "Implicit scans currently support at most two distinct array "
            f"resolutions; received {lengths}. Use matching lengths for a "
            "profile or two resolutions for a 2D grid."
        )