"""Use an observed TO-92 face and independent metal seats for the two outside leads."""

import numpy as np
from scipy.ndimage import find_objects, label

from .contact_verifier import paired_mouth_observation
from .geometry import project


def _project(frame, xyz):
    return np.asarray(project(dict(zip('xyz', xyz)), frame.view['camera']))


def _body_mask(top, planner, marks, pitch):
    bands = [band for view, point in marks.items()
             for band in planner.bands(view, top.metadata['view_id'], [point], height_steps=np.linspace(0, 2.5, 12))
             if len(band)]
    if len(bands) != len(marks):
        return None
    return _local_body_mask(top, bands, pitch)


def _local_body_mask(top, bands, pitch, *, housing_shade=None):
    projected = np.concatenate(bands)
    left, upper = np.maximum(0, np.floor(projected.min(axis=0) - 2.2 * pitch)).astype(int)
    right, lower = np.minimum(top.rgb.shape[1::-1], np.ceil(projected.max(axis=0) + 2.2 * pitch)).astype(int)
    if right <= left or lower <= upper:
        return None
    rgb = top.rgb[upper:lower, left:right]
    shade = rgb.mean(axis=2)
    neutral = (shade <= .36) & (np.ptp(rgb, axis=2) <= .11)
    if housing_shade is not None:
        neutral &= np.abs(shade - housing_shade) <= .034
    labels, _ = label(neutral)
    shapes = []
    for index, section in enumerate(find_objects(labels), 1):
        y, x = section
        if not (.9 * pitch <= x.stop - x.start <= 3.4 * pitch and .9 * pitch <= y.stop - y.start <= 3.4 * pitch):
            continue
        yy, xx = np.nonzero(labels[section] == index)
        if not (1.3 * pitch ** 2 <= len(xx) <= 5 * pitch ** 2):
            continue
        points = np.column_stack((xx + x.start + left, yy + y.start + upper))
        if all(np.min(np.linalg.norm(band - points.mean(axis=0), axis=1)) <= .55 * pitch for band in bands):
            shapes.append(points)
    return shapes[0] if len(shapes) == 1 else None


def _flat_face(points, top, plane, reader, pitch):
    center = points.mean(axis=0)
    world = reader.ray_at_height(top, center, plane)
    axes = [reader.unit(_project(top, world + axis) - center) for axis in (np.array([1, 0, 0]), np.array([0, 0, 1]))]
    scores = []
    for outward in (*axes, *[-axis for axis in axes]):
        distances = np.einsum('ij,j->i', points, outward)
        edge = points[distances >= distances.max() - .065 * pitch]
        width = float(np.ptp(np.einsum('ij,j->i', edge, [-outward[1], outward[0]])))
        scores.append((width, outward, edge.mean(axis=0)))
    scores.sort(key=lambda item: item[0], reverse=True)
    width, normal, chord = scores[0]
    if width < .9 * pitch or width - scores[1][0] < .45 * pitch:
        return None
    world_normal = reader.unit(reader.ray_at_height(top, center + normal * pitch, plane) - world)
    return center, normal, chord, world, world_normal


def side_silhouette(top, mask, frame, planner, reader):
    """Locate the same raised package using its projected size in this camera."""
    anchor = mask.mean(axis=0)
    view = frame.metadata['view_id']
    bands = planner.bands(planner.top, view, [anchor], height_steps=np.linspace(.55, 3.8, 24))
    if not bands or not len(bands[0]):
        return None
    origin = reader.ray_at_height(top, anchor, 1.65)
    onsite = _project(frame, origin)
    projected = [np.linalg.norm(_project(frame, origin + step) - onsite) for step in np.eye(3)]
    # The board's foreshortened row spacing is not the pixel height of a raised package.
    package_pitch = np.sqrt(max(projected[0], projected[2]) * projected[1])
    return _local_body_mask(frame, bands, package_pitch)


def relocate_to92_silhouette(top, mask, frame, planner, reader):
    points = side_silhouette(top, mask, frame, planner, reader)
    return points.mean(axis=0).tolist() if points is not None else None


def outer_contact_proof(obj, sources, frames, planner, images, kernels, *, prefer_top_anchor=False):
    """Return evidence for E and C only, preserving any hidden base contact as unknown."""
    if obj['category'] != 'npn' or str(obj.get('model_id', '')).upper() != '2N3904':
        return None
    pins = {pin['label']: pin for pin in obj['pins']}
    if not {'emitter', 'collector', 'base'} <= pins.keys() or any(
            pins[role].get('connection_state') == 'open' or pins[role].get('external')
            for role in ('emitter', 'collector')):
        return None
    if all(pins[role].get('hole') for role in ('emitter', 'collector')):
        return None
    reader = kernels['trace_evidence']
    top = next((frame for frame in frames.values() if frame.metadata['view_id'] == planner.top), None)
    sides = [frame for frame in frames.values() if kernels['wire_join'].board_tilt(frame) <= .95]
    if top is None or len(sides) < 2:
        return None
    def consensus_mark(view):
        points = [source['body_points_native'][0] for source in sources
                  if source['view_id'] == view and source.get('body_points_native')]
        if points and max(np.linalg.norm(np.asarray(point) - points[0]) for point in points) <= .40 * planner.pitches[view]:
            return np.median(points, axis=0)
        return None

    pitch = planner.pitches[planner.top]
    overhead = consensus_mark(planner.top) if prefer_top_anchor else None
    body_views = {}
    if overhead is not None:
        mask = _local_body_mask(top, [np.array([overhead])], pitch)
        if mask is None:
            return None
        for frame in sides:
            view = frame.metadata['view_id']
            center = relocate_to92_silhouette(top, mask, frame, planner, reader)
            if center is None:
                return None
            body_views[view] = center
    else:
        marks = {frame.metadata['view_id']: consensus_mark(frame.metadata['view_id']) for frame in sides}
        if any(mark is None for mark in marks.values()):
            return None
        mask = _body_mask(top, planner, marks, pitch)
    if mask is None:
        return None
    world_holes = {row['hole_id']: np.asarray([row['center'][key] for key in 'xyz']) for row in images.holes}
    plane = float(np.median([point[1] for point in world_holes.values()]))
    face = _flat_face(mask, top, plane, reader, pitch)
    if face is None:
        return None
    center, normal, chord, world, world_normal = face
    face_scores = {frame.observation: float(np.dot(reader.unit(np.asarray(frame.view['camera']['worldFromCamera'][12:15])
                                             * [1, 0, 1] - world * [1, 0, 1]), world_normal)) for frame in sides}
    front = max(sides, key=lambda frame: face_scores[frame.observation])
    if face_scores[front.observation] <= .6 or min(face_scores.values()) >= -.6:
        return None
    tangent = np.array([-normal[1], normal[0]])
    lateral_extent = np.ptp(mask @ tangent) / 2
    choices = {side: [] for side in (-1, 1)}
    for hole, point in top.holes.items():
        delta = point - center
        offset = float(delta @ tangent)
        if (abs(delta @ normal) > .50 * pitch or not .65 * lateral_extent <= abs(offset) <= 1.55 * lateral_extent
                or any(hole not in frame.holes for frame in sides)):
            continue
        seat = paired_mouth_observation(hole, sides, world_holes, plane, images, kernels['find_wires'])
        if seat:
            choices[1 if offset > 0 else -1].append(seat)
    if any(len(seats) != 1 for seats in choices.values()):
        return None
    left, right = sorted((seats[0] for seats in choices.values()), key=lambda seat: front.holes[seat['hole']][0])
    # Both outer contacts must be across the same centerline, never diagonal neighbours.
    if abs((top.holes[right['hole']] - top.holes[left['hole']]) @ normal) > .22 * pitch:
        return None
    positioned = {'emitter': left, 'collector': right}
    if any(pins[role].get('hole') not in (None, seat['hole']) for role, seat in positioned.items()):
        return None
    return {'body_center_native': center.tolist(), 'flat_chord_native': chord.tolist(),
            **({'reidentified_body_in_oblique_views': body_views} if body_views else {}),
            'top_view': top.metadata['view_id'], 'front_view': front.metadata['view_id'],
            'outer_contacts': positioned}


def _own_straight_shaft(frame, seat, direction, plane):
    """Check a thin neutral ridge from near the mouth to the housing underside."""
    pitch = frame.local_pitch(_project(frame, seat))
    heights = np.linspace(.21, 1.65, 19)
    positions = [_project(frame, seat + [0, plane + height - seat[1], 0]) for height in heights]
    start = positions[0]
    axis = _project(frame, seat + direction) - _project(frame, seat)
    axis_length = np.linalg.norm(axis)
    if axis_length <= 1e-8:
        return None
    axis /= axis_length
    offsets = np.array([-.14, -.10, -.065, 0, .065, .10, .14]) * pitch
    samples = frame.sample((np.asarray(positions)[:, None, :] + offsets[None, :, None] * axis).reshape(-1, 2))
    rgb = samples.reshape(len(positions), len(offsets), 3)
    shade = rgb.mean(axis=2)
    # A shiny core has a darker flank on each side. A broad molding surface,
    # an empty board rim or a crossing colored jacket does not form this ridge.
    flanks = np.column_stack((shade[:, :3].min(axis=1), shade[:, 4:].min(axis=1)))
    contrast = shade[:, 3, None] - flanks
    ridge = ((contrast.min(axis=1) >= .03) & (contrast.max(axis=1) >= .085)
             & (shade[:, 3] >= .47) & (np.ptp(rgb[:, 3], axis=1) <= .15))
    housing = (shade.max(axis=1) < .36) & (np.ptp(rgb, axis=2).max(axis=1) <= .11)
    transitions = np.flatnonzero(housing[:-2] & housing[1:-1] & housing[2:])
    if not len(transitions):
        return None
    edge = transitions[0]
    if edge < 7 or not ridge[:3].any() or not ridge[max(0, edge - 3):edge].any():
        return None
    visible = np.flatnonzero(ridge[:edge])
    if len(visible) < .70 * edge or (len(visible) > 1 and np.diff(visible).max() > 3):
        return None
    return {'lower_shaft_native': start.tolist(), 'housing_edge_native': positions[edge].tolist(),
            'shaft_samples_native': [positions[i].tolist() for i in visible],
            'housing_edge_height_pitches': round(float(heights[edge]), 3)}


def base_contact_proof(obj, verified, frames, planner, images, kernels):
    """Measure the base only with two seated views and its own visible shaft."""
    if obj['category'] != 'npn' or str(obj.get('model_id', '')).upper() != '2N3904':
        return None
    pins = {pin['label']: pin for pin in obj['pins']}
    base = pins.get('base', {})
    if base.get('hole') or base.get('external') or base.get('connection_state', 'unknown') != 'unknown':
        return None
    outside = [verified.get(role) for role in ('emitter', 'collector')]
    if None in outside or len(set(outside)) != 2 or outside != [pins[role].get('hole') for role in ('emitter', 'collector')]:
        return None
    top = next((frame for frame in frames.values() if frame.metadata['view_id'] == planner.top), None)
    if top is None or any(hole not in top.holes for hole in outside):
        return None
    world_holes = {row['hole_id']: np.asarray([row['center'][key] for key in 'xyz']) for row in images.holes}
    left, right = (world_holes[hole] for hole in outside)
    center = (left + right) / 2
    width = np.linalg.norm(right - left)
    direction = (right - left) / width
    plane = float(center[1])
    midpoint = _project(top, center)
    pitch = top.local_pitch(midpoint)
    body = _local_body_mask(top, [np.asarray([midpoint])], pitch)
    if body is None or _flat_face(body, top, plane, kernels['trace_evidence'], pitch) is None:
        return None
    sides = [frame for frame in frames.values() if kernels['wire_join'].board_tilt(frame) <= .95]
    if len(sides) < 2:
        return None
    readings = []
    for hole, position in world_holes.items():
        relative = position - center
        if (hole in outside or abs(relative @ direction) > .40 * width
                or np.linalg.norm(relative) > 1.05 * width
                or any(hole not in frame.holes for frame in sides)):
            continue
        seat = paired_mouth_observation(hole, sides, world_holes, plane, images, kernels['find_wires'])
        if not seat:
            continue
        shafts = {frame.observation: shaft for frame in sides if frame.observation in seat['points']
                  and (shaft := _own_straight_shaft(frame, position, direction, plane))
                  and np.linalg.norm(np.asarray(shaft['lower_shaft_native']) - seat['points'][frame.observation])
                  <= .45 * frame.local_pitch(seat['points'][frame.observation])}
        readings.append({'hole': hole, 'seen_seat': seat, 'shaft_witnesses': shafts})
    fully_supported = [row for row in readings if len(row['shaft_witnesses']) >= 2]
    if len(fully_supported) != 1:
        return None
    selected, = fully_supported
    return {'central_contact': {'base': selected['seen_seat']}, 'retained_outer_contacts': outside,
            'body_center_native': body.mean(axis=0).tolist(), 'tested_seats': readings}
