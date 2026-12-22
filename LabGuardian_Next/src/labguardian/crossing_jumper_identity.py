"""Confirm blue and yellow crossing jumper identities without changing contacts."""

from collections import defaultdict
from math import dist
import re

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .focus import FocusPlanner
from .visual_prompting import extract_wire_colors


SUPPORTED = {'blue', 'yellow'}


def _jacket_core(planner, view, color):
    tracks = planner.tracks(view, color)
    if not tracks:
        return None
    points = np.concatenate([track.tree.data for track in tracks]).astype(int)
    mask = np.zeros(planner.hsv[view].shape[:2], dtype=bool)
    mask[points[:, 1], points[:, 0]] = True
    widths = distance_transform_edt(mask)[points[:, 1], points[:, 0]]
    core = widths >= 2.2
    return (cKDTree(points[core]), widths[core]) if np.any(core) else None


def _center(tree, widths, point, pitch):
    gap, index = tree.query(point)
    if gap > .55 * pitch:
        return None
    near = tree.query_ball_point(tree.data[index], .18 * pitch)
    best = min(near, key=lambda idx: (-widths[idx], dist(point, tree.data[idx])))
    return tree.data[best]


def _path_coverage(tree, guide, pitch):
    samples = np.concatenate([np.linspace(a, b, max(2, int(dist(a, b) / (.15 * pitch))))
                              for a, b in zip(guide, guide[1:])])
    return float(np.mean(tree.query(samples)[0] <= .55 * pitch))


def _peer_marks(planner, top, view, points, tree, pitch):
    bands = planner.bands(top, view, points, height_steps=np.linspace(0, 3.5, 71))
    matches = []
    for band in bands:
        if not len(band):
            return []
        distances, indexes = tree.query(band)
        nearest = int(np.argmin(distances))
        if distances[nearest] > .28 * pitch:
            return []
        matches.append({'point_native': tree.data[indexes[nearest]].tolist(),
                        'ray_distance_px': round(float(distances[nearest]), 3)})
    positions = [entry['point_native'] for entry in matches]
    return matches if positions and max(dist(a, b) for a in positions for b in positions) >= pitch else []


def _crossing_wire(obj, board):
    if obj['category'] != 'wire' or len(obj['pins']) != 2:
        return None
    holes = [pin.get('hole') for pin in obj['pins']]
    if any(pin.get('external') or pin.get('connection_state') != 'board_contact' for pin in obj['pins']):
        return None
    if any(hole not in board for hole in holes):
        return None
    rows = {hole[0] for hole in holes}
    if rows.isdisjoint('abcde') or rows.isdisjoint('fghij'):
        return None
    desc = obj.get('description')
    colors = extract_wire_colors(desc, allowed={'red', 'orange', 'yellow', 'green', 'blue', 'cyan', 'violet', 'black'}) if isinstance(desc, str) else set()
    if len(colors) != 1 or not colors <= SUPPORTED:
        return None
    return colors.pop(), holes


def _evidence(ident, holes, color, claim, planner, originals, projected, cores):
    record = {'color': color, 'recorded_holes': holes, 'status': 'withheld', 'sources': []}
    top = planner.top
    pitch = planner.pitches[top]
    if top not in cores or any(hole not in projected[top] for hole in holes):
        return {**record, 'reason': 'missing_top_view_pixels_or_board_projection'}
    tree, widths = cores[top]
    points = [_center(tree, widths, mark, pitch) for mark in claim['body_points_native']]
    if any(point is None for point in points):
        return {**record, 'reason': 'no_nearby_colored_insulation'}
    snapped = np.asarray(points)
    a, b = np.asarray([projected[top][hole] for hole in holes])
    axis = b - a
    if not np.any(axis):
        return {**record, 'reason': 'overlapping_projected_holes'}
    along = (snapped - a) @ axis / (axis @ axis)
    guide = np.vstack([a, snapped[np.argsort(along)], b])
    coverage = _path_coverage(tree, guide, pitch)
    record.update(top_route_fraction=coverage, top_marks_native=snapped.tolist())
    if np.ptp(along) < .18 or min(along) < -.08 or max(along) > 1.08 or coverage < .75:
        return {**record, 'reason': 'insufficient_body_route_support'}
    approaches = {view: t.query([projected[view][hole] for hole in holes])[0].round(3).tolist()
                  for view, (t, _) in cores.items() if all(hole in projected[view] for hole in holes)}
    record['recorded_hole_color_distance_px'] = approaches
    if max(approaches[top]) > .25 * pitch:
        return {**record, 'reason': 'recorded_hole_outside_colored_approach'}
    peers = {}
    for view, distances in approaches.items():
        other_pitch = planner.pitches[view]
        if view != top and max(distances) <= .35 * other_pitch:
            matched = _peer_marks(planner, top, view, snapped, cores[view][0], other_pitch)
            if matched:
                peers[view] = matched
    if not peers:
        return {**record, 'reason': 'no_oblique_body_corroboration'}
    marks = {top: snapped.tolist(), **{view: [row['point_native'] for row in rows] for view, rows in peers.items()}}
    return {**record, 'status': 'confirmed', 'peer_pixels': peers, 'sources': [
        {'id': f'crossing_{ident}_{view}', 'object': ident, 'view_id': view, 'observation': originals[view],
         'kind': 'rgb_supported_wire_mark', 'basis': 'cross_slot_jacket_identity',
         'body_points_native': points, 'source_mark': claim['id']}
        for view, points in marks.items()]}


def _same_marks(left, right, pitch):
    a = np.asarray(left.get('body_points_native', []))
    b = np.asarray(right.get('body_points_native', []))
    if len(a) < 2 or len(b) < 2:
        return False
    distances, indices = cKDTree(b).query(a)
    return len(set(indices[distances <= .25 * pitch])) >= 2


def confirm_crossing_jumpers(scene, claims, images, frames, existing=()):
    """Recover missing identity sources from jointly supported observations of the insulation."""
    anchored = {mark['object'] for mark in existing}
    options = {obj['id']: match for obj in scene['instances'] if obj['id'] not in anchored
               if (match := _crossing_wire(obj, images.board))}
    if not options:
        return {}
    originals = {frame['view_id']: obs for obs, frame in frames.items()
                 if frame['rect_native'] == [0, 0, images.views[frame['view_id']]['width'],
                                             images.views[frame['view_id']]['height']]
                 and frame['source_sha256'] == images.sources[frame['view_id']][1]}
    if len(originals) < 2:
        return {}
    planner = FocusPlanner(images)
    relevant = defaultdict(list)
    for row in claims:
        if (row.get('view_id') == planner.top and row.get('observation') == originals.get(planner.top)
                and len(row.get('body_points_native', [])) >= 2):
            relevant[row['object']].append(row)
    projected = {view: {row['hole_id']: row['xy'] for row in rows} for view, rows in images.projected.items()}
    palette, proofs = {}, {}
    for ident, (color, holes) in options.items():
        candidates = relevant[ident]
        if len(candidates) != 1:
            proofs[ident] = {'color': color, 'recorded_holes': holes, 'status': 'withheld', 'sources': [],
                             'reason': 'no_unique_top_view_mark'}
            continue
        if color not in palette:
            palette[color] = {view: core for view in originals if (core := _jacket_core(planner, view, color))}
        proofs[ident] = _evidence(ident, holes, color, candidates[0], planner, originals, projected, palette[color])
    marks = [*existing, *(source for proof in proofs.values() for source in proof['sources'])]
    for ident, proof in proofs.items():
        rivals = sorted({other['object'] for source in proof['sources'] for other in marks
                         if other['object'] != ident and other['view_id'] == source['view_id']
                         and _same_marks(source, other, planner.pitches[source['view_id']])})
        if rivals:
            proof.update(status='withheld', sources=[], reason='competing_jumper_identity', rivals=rivals)
    return proofs
