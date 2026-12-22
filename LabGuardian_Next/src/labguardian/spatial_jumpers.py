"""Recover visible red jumper paths by comparing calibrated RGB projections."""

from collections import Counter, defaultdict
import re

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .contact_verifier import observed_frames, readers


SOURCE_KIND = 'spatial_rgb_jumper_mark'
RED = re.compile(r'\bred\b|红', re.IGNORECASE)


def _world_to_pixels(camera, world):
    projection = np.asarray(camera['projection'], dtype=np.float32).reshape(4, 4, order='F')
    pose = np.asarray(camera['cameraFromWorld'], dtype=np.float32).reshape(4, 4, order='F')
    clip = projection @ pose
    homogeneous = world @ clip[:3, :3].T + clip[:3, 3]
    depth = world @ clip[3, :3] + clip[3, 3]
    with np.errstate(divide='ignore', invalid='ignore'):
        screen = homogeneous[:, :2] / depth[:, None]
    return (1 + screen * [1, -1]) * np.asarray([camera['width'], camera['height']]) / 2


def _crop_pixels(frame, world, red, blockers):
    xy = _world_to_pixels(frame.view['camera'], world)
    height, width = red.shape
    valid = (xy[:, 0] >= 0) & (xy[:, 0] <= width - 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= height - 1)
    values = np.zeros(len(xy), dtype=bool)
    excluded = np.zeros(len(xy), dtype=bool)
    x, y = np.rint(xy[valid]).astype(int).T
    values[valid] = red[y, x]
    excluded[valid] = blockers[y, x]
    return xy, values, excluded


def _wire_grid(holes, unit):
    low, high = np.min(holes, axis=0), np.max(holes, axis=0)
    step = .105 * unit
    xs = np.arange(low[0] - .6 * unit, high[0] + .7 * unit, step, dtype=np.float32)
    ys = np.arange(low[1] + .15 * unit, high[1] + 5.2 * unit, step, dtype=np.float32)
    zs = np.arange(low[2] - 1.1 * unit, high[2] + .65 * unit, step, dtype=np.float32)
    dimensions = (len(xs), len(ys), len(zs))
    return np.column_stack([dimension.ravel() for dimension in np.meshgrid(xs, ys, zs, indexing='ij')]), dimensions


def _seats_near_the_board(world, names, holes, unit):
    lower = world[world[:, 1] <= np.min(holes[:, 1]) + .49 * unit]
    if not len(lower):
        return {}
    distance, nearby = cKDTree(holes[:, ::2]).query(lower[:, ::2])
    picked = defaultdict(list)
    for spot, index, gap in zip(lower, nearby, distance, strict=True):
        if gap <= .34 * unit:
            picked[names[index]].append(spot)
    baselines = {name: np.asarray(points) for name, points in picked.items() if len(points) >= 8}
    return {name: points for name, points in baselines.items()
            if len(np.unique(points[:, 1])) >= 3 and min(points[:, 1]) <= np.min(holes[:, 1]) + .28 * unit}


def _visible_marks(points, projected, flags, first, second):
    direction = second[::2] - first[::2]
    fraction = ((points[:, ::2] - first[::2]) @ direction) / (direction @ direction)
    marks = []
    for center in (.2, .4, .6, .8):
        selected = projected[flags & (abs(fraction - center) <= .065)]
        if not len(selected):
            continue
        median = np.median(selected, axis=0)
        marks.append(selected[np.argmin(np.linalg.norm(selected - median, axis=1))].round(2).tolist())
    return marks


def _trace_red_jumpers(images, frames, kernels, unit):
    names = [row['hole_id'] for row in images.holes]
    holes = np.asarray([[row['center'][key] for key in 'xyz'] for row in images.holes], dtype=np.float32)
    world, dimensions = _wire_grid(holes, unit)
    observed, blocked, projections = {}, {}, {}
    for obs, frame in frames.items():
        rgb = frame.rgb
        red = kernels['trace_evidence'].wire_color(rgb, 'red')
        darker = np.max(rgb, axis=2) < .46
        other_color = kernels['trace_evidence'].wire_color(rgb, 'blue')
        blocked_pixels = ndimage.binary_erosion(darker | other_color, iterations=1)
        projections[obs], observed[obs], blocked[obs] = _crop_pixels(frame, world, red, blocked_pixels)
    votes = np.count_nonzero(list(observed.values()), axis=0)
    consistent = np.logical_and.reduce([observed[obs] | blocked[obs] for obs in frames])
    labels, _ = ndimage.label(((votes >= 2) & consistent).reshape(dimensions), structure=np.ones((3, 3, 3), bool))
    index_grid = np.arange(len(world)).reshape(dimensions)
    by_hole = dict(zip(names, holes, strict=True))
    tracks = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        if max(span.stop - span.start for span in box) < 16:
            continue
        indexes = index_grid[box][labels[box] == index]
        shape = world[indexes]
        if len(shape) < 90 or np.max(shape[:, 1]) < np.min(holes[:, 1]) + .72 * unit:
            continue
        seats = _seats_near_the_board(shape, names, holes, unit)
        if len(seats) != 2:
            continue
        pair = sorted(seats)
        limits = [by_hole[name] for name in pair]
        if np.linalg.norm(limits[0] - limits[1]) < 1.4 * unit:
            continue
        all_views = votes[indexes] == len(frames)
        marks = {obs: _visible_marks(shape, projections[obs][indexes], all_views, *limits)
                 for obs in frames}
        if sum(len(points) >= 2 for points in marks.values()) < 2:
            continue
        tracks.append({'holes': pair, 'body': marks, 'size': len(shape),
                       'three_view_voxels': int(np.count_nonzero(votes[indexes] == 3)),
                       'core_world': shape[all_views],
                       'landings_world': {hole: np.median(points, axis=0).round(3).tolist()
                                          for hole, points in seats.items()},
                       'projected_pixels': {obs: projections[obs][indexes][observed[obs][indexes]] for obs in frames}})
    return tracks


def verify_spatial_red_jumpers(state, deliveries, planner, *, accepted_cores=None, propose_only=False):
    """Require a uniquely linked RGB path, a retained hole, and two low approaches."""
    wires = {}
    for obj in state.current['instances']:
        text = ' '.join(obj.get(field, '') for field in ('description', 'notes') if isinstance(obj.get(field), str))
        pins = obj['pins']
        if (obj['category'] == 'wire' and RED.search(text) and len(pins) == 2
                and not any(pin.get('external') or pin.get('connection_state') == 'open' for pin in pins)
                and any(pin.get('hole') for pin in pins)):
            wires[obj['id']] = pins
    if not wires:
        return {}

    kernels, _ = readers()
    frames = observed_frames(state.images, deliveries, kernels['trace_evidence'].Frame)
    if len(frames) != 3:
        return {}
    tracks = _trace_red_jumpers(state.images, frames, kernels, planner.world_pitch)
    claims, diagnostics = defaultdict(list), {}
    ownership = Counter(hole for track in tracks for hole in track['holes'])
    for track in tracks:
        trace_points = {obs: cKDTree(points) for obs, points in track['projected_pixels'].items() if len(points)}
        support = defaultdict(set)
        for source in state.sources:
            ident, obs = source['object'], source.get('observation')
            if ident not in wires or obs not in trace_points:
                continue
            marks = source.get('body_points_native', [])
            if len(marks) < 2:
                continue
            pitch = planner.pitches[source['view_id']]
            distances = trace_points[obs].query(marks)[0]
            hits = np.asarray(marks)[distances <= .49 * pitch]
            if len(hits) >= 2 and np.max(np.ptp(hits, axis=0)) >= .8 * pitch:
                support[ident].add(obs)
        if len(support) != 1:
            continue
        ident, supported = next(iter(support.items()))
        retained = {pin['hole'] for pin in wires[ident] if pin.get('hole')}
        if len(supported) < 2 or not retained <= set(track['holes']):
            continue
        if any(ownership[hole] != 1 for hole in track['holes']):
            continue
        claims[ident].append((track, supported))

    for ident, selected in claims.items():
        if len(selected) != 1:
            continue
        track, supported = selected[0]
        pins = wires[ident]
        retained = {pin['hole'] for pin in pins if pin.get('hole')}
        missing = set(track['holes']) - retained
        if propose_only:
            diagnostics[ident] = {key: value for key, value in track.items() if key not in {'projected_pixels', 'core_world'}}
            diagnostics[ident].update(status='proposed', source_observations=sorted(supported),
                                      candidate_holes=sorted(track['holes']))
            continue
        edits = [{'op': 'set_contact', 'object_id': ident, 'label': pin['label'],
                  'position': {'type': 'hole', 'hole_id': sorted(missing)[0]}}
                 for pin in pins if not pin.get('hole')]
        writeback = state.revise(edits, require_atomic=True) if edits else []
        accepted = not writeback or all(row['status'] == 'applied' for row in writeback)
        diagnostics[ident] = {key: value for key, value in track.items() if key not in {'projected_pixels', 'core_world'}}
        diagnostics[ident].update(status='applied' if accepted and edits else 'reconfirmed' if accepted else 'withheld',
                                  source_observations=sorted(supported), revisions=writeback)
        if not accepted:
            continue
        if accepted_cores is not None:
            accepted_cores[ident] = ('red', track['core_world'])
        for obs, points in track['body'].items():
            if len(points) >= 2:
                state.sources.append({'id': f'spatial_{ident}_{obs}', 'object': ident, 'observation': obs,
                                      'view_id': frames[obs].metadata['view_id'], 'kind': SOURCE_KIND,
                                      'body_points_native': points})
        positions = {pin['label']: pin['hole'] if pin.get('hole') else next(iter(missing)) for pin in pins}
        state.verified_contacts.setdefault(ident, {}).update(positions)
    return diagnostics
