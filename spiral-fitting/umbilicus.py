import json
import numpy as np
import scipy.interpolate

# What the scroll centre does past the first and last control points. HOLD
# keeps the end point, as VC3D does (vc::geometry::umbilicusCenter).
# EXTRAPOLATE extends the last segment in a straight line; it is kept only to
# rebuild checkpoints fitted before HOLD, whose parameters are relative to
# that axis.
HOLD = 'hold'
EXTRAPOLATE = 'extrapolate'


def checkpoint_umbilicus_ends(checkpoint):
    """The rule a checkpoint's axis was built with."""
    ends = checkpoint.get('umbilicus_ends', EXTRAPOLATE)
    if ends not in (HOLD, EXTRAPOLATE):
        raise ValueError(f'checkpoint has an unknown umbilicus_ends {ends!r}')
    return ends


def read_thaumato_umbilicus(path):
    with open(path, 'rt') as fp:
        lines = fp.readlines()
    xyzs = np.asarray([
        tuple(map(int, line.strip().replace(' ', '').split(',')))
        for line in lines
    ])[:, [2, 0, 1]] - 500
    return xyzs[:, 2], xyzs[:, :2]


def thaumato_umbilicus_z_to_yx(filename, coordinate_scale=1.0, downsample_factor=None):
    if downsample_factor is not None:
        coordinate_scale = 1.0 / downsample_factor
    zs, xys = read_thaumato_umbilicus(filename)
    zs = zs.astype(np.float32) * coordinate_scale
    xys = xys.astype(np.float32)[:, ::-1] * coordinate_scale
    return scipy.interpolate.interp1d(zs, xys, axis=0, fill_value='extrapolate')  # z -> xy


def json_umbilicus_z_to_yx(filename, coordinate_scale=1.0, downsample_factor=None, ends=HOLD):
    if downsample_factor is not None:
        coordinate_scale = 1.0 / downsample_factor
    with open(filename, 'rt') as fp:
        data = json.load(fp)
    pts = sorted(data['control_points'], key=lambda p: p['z'])
    zs = np.asarray([p['z'] for p in pts], dtype=np.float32) * coordinate_scale
    yxs = np.asarray([(p['y'], p['x']) for p in pts], dtype=np.float32) * coordinate_scale
    if ends == EXTRAPOLATE:
        return scipy.interpolate.interp1d(zs, yxs, axis=0, fill_value='extrapolate')  # z -> yx
    if len(zs) == 1:
        # interp1d has no segment to interpolate on and returns NaN.
        zs, yxs = np.repeat(zs, 2) + np.float32([0, 1]), np.repeat(yxs, 2, axis=0)
    return scipy.interpolate.interp1d(
        zs, yxs, axis=0, bounds_error=False, fill_value=(yxs[0], yxs[-1]))  # z -> yx
