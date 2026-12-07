"""
Coordinate chain shared by the map-token DiT (dit_joint_models.set_coord_map)
and the differentiable collision penalty (collision.py):

  normalized xy in [-1,1]  --(shared GlobalNormalizer bounds)-->  world xy
  world xy                 --(maze_unit, offset)-->                canvas cell
  canvas cell              --(align_corners=False)-->              grid_sample uv

All affine, precomputed once; models store the result as buffers so
checkpoints carry it.
"""
import numpy as np

from . import maze_grids as MG


def norm_xy_to_uv_affine(obs_xy_min, obs_xy_max, canvas_hw):
    """
    Build the affine (scale, shift) mapping NORMALIZED trajectory xy (in
    [-1,1], per the shared GlobalNormalizer) to F.grid_sample uv coordinates
    over a [Hc, Wc] canvas feature map with align_corners=False.

    Derivation per axis (x -> u along width; y -> v along height):
        world  w  = n * (max-min)/2 + (max+min)/2
        cellf  c  = (w + OFFSET) / MAZE_UNIT          (cell centers at ints)
        pixel     : grid_sample(align_corners=False) puts pixel k's center at
                    u = 2*(k + 0.5)/size - 1
        =>     u  = 2*(c + 0.5)/size - 1
    Returns (scale[2], shift[2]) float32 arrays ordered (x/u, y/v) --
    the same ordering grid_sample expects in its last dimension.
    """
    Hc, Wc = int(canvas_hw[0]), int(canvas_hw[1])
    mn = np.asarray(obs_xy_min, np.float64)[:2]
    mx = np.asarray(obs_xy_max, np.float64)[:2]
    sizes = np.array([Wc, Hc], np.float64)          # x spans width, y height
    offs = np.array([MG.OFFSET_X, MG.OFFSET_Y], np.float64)

    half_range = (mx - mn) / 2.0
    mid = (mx + mn) / 2.0
    # n -> cellf:  c = (n*half + mid + off) / UNIT
    a_cell = half_range / MG.MAZE_UNIT
    b_cell = (mid + offs) / MG.MAZE_UNIT
    # cellf -> uv: u = (2/size)*c + (1/size - 1)
    scale = (2.0 / sizes) * a_cell
    shift = (2.0 / sizes) * (b_cell + 0.5) - 1.0
    return scale.astype(np.float32), shift.astype(np.float32)
