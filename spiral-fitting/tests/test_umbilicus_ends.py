"""The scroll centre past the first and last umbilicus control points: held,
as in VC3D, except for checkpoints fitted while it was extrapolated."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import find_inconsistent_windings as fiw
import fit_spiral
from checkpoint_io import model_state_sha256
from flatten_spiral_checkpoint import _build_model
from transforms import SpiralAndTransform
from umbilicus import EXTRAPOLATE, HOLD, json_umbilicus_z_to_yx

# (z, y, x), unsorted; both end segments lean.
POINTS = [(300, 60, 40), (100, 50, 50), (200, 50, 60)]

CONFIG = {
    'model_initial_dr_per_winding': 16.,
    'model_num_flow_integration_steps': 2,
    'model_flow_integration_solver': 'rk4',
    'model_flow_bounds_radius': 96,
    'model_flow_bounds_z_margin': 0,
    'model_flow_voxel_resolution': 16,
    'model_flow_field_type': 'cartesian',
    'model_num_flow_stages': 1,
    'model_linear_z_resolution': 48,
    'model_gap_expander_logit_resolution': 24,
    'model_gap_expander_num_windings': 6,
    'model_gap_expander_capacity_windings': 6,
    'model_gap_expander_min_gap': 1.0,
    'model_gap_expander_softplus_bias': 4.0,
    'model_gap_expander_lr_scale': 0.3,
    'output_first_winding': 1,
}


def _write(path, points=POINTS):
    path.write_text(json.dumps({
        'control_points': [dict(z=z, y=y, x=x) for z, y, x in points]}))
    return path


@pytest.fixture()
def umbilicus(tmp_path):
    return _write(tmp_path / 'umbilicus.json')


def test_centre_holds_the_end_points(umbilicus):
    centre = json_umbilicus_z_to_yx(umbilicus)
    np.testing.assert_array_equal(
        centre([-1000, 0, 99, 100, 300, 301, 5000]),
        [[50, 50]] * 4 + [[60, 40]] * 3)


def test_centre_between_control_points_is_unchanged(umbilicus):
    zs = np.linspace(100, 300, 777)
    np.testing.assert_array_equal(
        json_umbilicus_z_to_yx(umbilicus)(zs),
        json_umbilicus_z_to_yx(umbilicus, ends=EXTRAPOLATE)(zs))


def test_ends_follow_the_coordinate_scale(umbilicus):
    centre = json_umbilicus_z_to_yx(umbilicus, coordinate_scale=0.25)
    np.testing.assert_array_equal(
        centre([0, 25, 75, 500]), [[12.5, 12.5]] * 2 + [[15, 10]] * 2)


def test_one_control_point_is_the_centre_everywhere(tmp_path):
    centre = json_umbilicus_z_to_yx(_write(tmp_path / 'one.json', [(7, 3, 4)]))
    np.testing.assert_array_equal(centre([0, 7, 7.5, 900]), [[3, 4]] * 4)


def _context(path, z_begin, z_end, model_z=None):
    context = fit_spiral.FitContext.__new__(fit_spiral.FitContext)
    context.umbilicus_z_to_yx = (
        lambda ends=HOLD: json_umbilicus_z_to_yx(path, ends=ends))
    context.config = {'z_begin': z_begin, 'z_end': z_end}
    context.model_z_begin, context.model_z_end = model_z or (z_begin, z_end)
    context.device = torch.device('cpu')
    context.spiral_and_transform = SimpleNamespace(
        state_dict=lambda: {'p': torch.ones(3)})
    return context


@pytest.mark.parametrize('checkpoint, ends', [
    (None, HOLD), ({}, EXTRAPOLATE), ({'umbilicus_ends': HOLD}, HOLD)])
def test_a_resumed_fit_keeps_its_checkpoints_axis(umbilicus, checkpoint, ends):
    context = _context(umbilicus, 0, 400)
    context._build_umbilicus_axis(checkpoint)
    assert context.umbilicus_ends == ends
    assert context.umbilicus_ends_move_axis
    zs = np.arange(0, 400)
    np.testing.assert_array_equal(context.umbilicus_zyx[:, 0], zs)
    np.testing.assert_array_equal(
        context.umbilicus_zyx[:, 1:],
        json_umbilicus_z_to_yx(umbilicus, ends=ends)(zs).astype(np.float32))


def test_the_digest_changes_only_where_the_axis_does(umbilicus):
    def digest(z_range, checkpoint):
        context = _context(umbilicus, *z_range)
        context._build_umbilicus_axis(checkpoint)
        return context.model_state_digest()

    # What main stamped into checkpoints, so their previews are still found.
    def on_main(z_range):
        return model_state_sha256({'p': torch.ones(3)}, (), *z_range)

    assert digest((100, 301), None) == on_main((100, 301))
    assert digest((0, 400), {}) == on_main((0, 400))
    assert digest((0, 400), None) != on_main((0, 400))


def test_the_model_range_decides_whether_the_axis_moves(umbilicus):
    # A narrow run window inside a wider checkpoint: the saved checkpoint is
    # rebuilt over the wide range, which passes the ends.
    context = _context(umbilicus, 150, 250, model_z=(0, 400))
    context._build_umbilicus_axis({})
    assert context.umbilicus_ends_move_axis


def _model(path, ends, z_begin=0, z_end=400):
    zs = np.arange(z_begin, z_end)
    axis = np.concatenate(
        [zs[:, None], json_umbilicus_z_to_yx(path, ends=ends)(zs)], axis=-1)
    return SpiralAndTransform(
        flow_integration_steps=2, flow_integration_solver='rk4',
        flow_min_corner_zyx=torch.tensor([z_begin, -96, -96]),
        flow_max_corner_zyx=torch.tensor([z_end, 96, 96]),
        umbilicus_zyx=torch.from_numpy(axis.astype(np.float32)), config=CONFIG)


@pytest.mark.parametrize('fields, ends', [
    ({}, EXTRAPOLATE), ({'umbilicus_ends': HOLD}, HOLD),
    ({'umbilicus_ends': EXTRAPOLATE}, EXTRAPOLATE)])
def test_checkpoint_tools_rebuild_the_fitted_axis(umbilicus, monkeypatch, fields, ends):
    fitted = _model(umbilicus, ends)
    checkpoint = {'z_begin': 0, 'z_end': 400, 'spiral_outward_sense': 'CW',
                  'spiral_and_transform': fitted.state_dict(), **fields}
    points = torch.tensor([[5., 70., 80.], [200., 70., 80.], [395., 70., 80.]])
    expected = fitted.get_slice_to_spiral_transform()(points)

    flattened = _build_model(checkpoint, CONFIG, umbilicus, torch.device('cpu'))
    torch.testing.assert_close(
        flattened.get_slice_to_spiral_transform()(points), expected)

    monkeypatch.setattr(fiw, 'fit_device', lambda: torch.device('cpu'))
    context = SimpleNamespace(
        spiral_outward_sense='CW', umbilicus_z_to_yx=lambda ends=HOLD:
        json_umbilicus_z_to_yx(umbilicus, ends=ends))
    transform, _ = fiw.build_transform(checkpoint, CONFIG, context, 0, 400)
    torch.testing.assert_close(transform(points), expected)


def test_an_unknown_rule_is_refused(umbilicus):
    with pytest.raises(ValueError, match='umbilicus_ends'):
        _context(umbilicus, 0, 400)._build_umbilicus_axis({'umbilicus_ends': 'mirror'})
