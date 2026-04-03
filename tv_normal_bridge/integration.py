"""Surface normal integration to depth via Frankot-Chellappa."""

import numpy as np
from ._frankot_chellappa import frankotchellappa


def normals_to_depth(normals, mask):
    """Integrate surface normals to depth via Frankot-Chellappa.

    Parameters
    ----------
    normals : (H, W, 3) — unit normal vectors (nx, ny, nz).
    mask : (H, W) bool — True for pixels with reliable normals.

    Returns
    -------
    depth : (H, W) — integrated depth (real-valued).
    """
    nx = normals[..., 0]
    ny = normals[..., 1]
    nz = normals[..., 2]

    # Surface gradients for Frankot-Chellappa (operates on image rows/cols):
    #   p = dz/dcol = -nx/nz  (x = column direction, rightward — matches nx)
    #   q = dz/drow = +ny/nz  (ny is defined with y UPWARD in camera frame,
    #       but rows increase DOWNWARD, so dz/drow = -dz/dy_up = +ny/nz)
    p = np.zeros_like(nx)
    q = np.zeros_like(ny)
    valid = mask & (np.abs(nz) > 1e-8)
    p[valid] = -nx[valid] / nz[valid]
    q[valid] = ny[valid] / nz[valid]

    # Frankot-Chellappa expects del_f_del_x (columns) and del_f_del_y (rows)
    depth = np.real(frankotchellappa(p, q, reflec_pad=True))
    return depth
