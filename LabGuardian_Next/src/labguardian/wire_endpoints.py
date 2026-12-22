"""Generate local terminal proposals from RGB paths on registered external leads."""

from collections import defaultdict

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .contact_verifier import paired_mouth_observation, public_target
from .geometry import project


def _border_seed(mask, marks, pitch):
    """Find a single image margin reached by both visible jacket marks."""
    if not mask.any():
        return None
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    pixels = cKDTree(np.column_stack(np.nonzero(mask)[::-1]))
    distance, neighbors = pixels.query(marks)
    col, row = pixels.data[neighbors].astype(int).T
    claims = labels[row, col]
    if distance.max() > .36 * pitch or len(set(claims)) != 1:
        return None
    y, x = np.nonzero(labels == claims[0])
    h, w = mask.shape
    ends = [np.column_stack((x[edge], y[edge])) for edge in (x <= 3, x >= w - 4, y <= 3, y >= h - 4)
            if edge.any()]
    if len(ends) != 1:
        return None
    edge, = ends
    center = np.median(edge, axis=0)
    return edge[np.linalg.norm(edge - center, axis=1).argmin()]


def _terminal_geometry(frame, cap, hole, holes, planner):
    """Measure how well a traced cap lines up with the calibrated aperture below it."""
    pitch = planner.pitches[frame.metadata['view_id']]
    mouth = frame.holes[hole]
    others = sorted(np.linalg.norm(np.asarray(list(frame.holes.values())) - cap, axis=1))[:2]
    vertical = [project(dict(zip('xyz', holes[hole] + [0, height * planner.world_pitch, 0])),
                        frame.view['camera']) for height in (0, .15, .3, .45, .6)]
    return {'mouth_offset_pitches': round(float(np.linalg.norm(cap - mouth) / pitch), 3),
            'next_mouth_gap_pitches': round(float((others[1] - others[0]) / pitch), 3),
            'vertical_offset_pitches': round(float(min(np.linalg.norm(cap - xy) for xy in vertical
                                                       if xy is not None) / pitch), 3)}


def wire_review_proposal(obj, sources, frames, holes, images, planner, modules, *, assume_board_inserted=False,
                         retain_terminal_evidence=False, cross_check_public_entries=False, retain_measurements=False):
    """Show jacket-end hypotheses, distinguishing an actual metal measurement."""
    record = public_target(obj, images.known, sources, frames)
    if record is None:
        return {'status': 'external_entry_unregistered'}
    target = record['target']
    anchors = {row['observation']: row for row in target['public_visual_anchors']}
    color_names = {row['insulation_color'] for row in anchors.values()}
    if len(color_names) != 1:
        return {'status': 'inconsistent_entry_appearance'}
    color, = color_names
    external, = set(target['locked_roles'].values())
    reader, verifier = modules['trace_evidence'], modules['find_wires']
    observed = defaultdict(list)
    terminals = defaultdict(dict)
    direct_views = set()

    def remember(frame, hole, route, quality, direct_anchor, seat=None):
        if not retain_terminal_evidence:
            return
        pitch = planner.pitches[frame.metadata['view_id']]
        cap = np.asarray(route[-1], dtype=float)
        geo = _terminal_geometry(frame, cap, hole, holes, planner)
        length = float(np.linalg.norm(np.diff(route, axis=0), axis=1).sum() / pitch)
        aligned = (direct_anchor and quality >= .94 and length >= 4
                   and geo['mouth_offset_pitches'] <= .42 and geo['next_mouth_gap_pitches'] >= .32
                   and geo['vertical_offset_pitches'] <= .24)
        report = {**geo, 'cap_native': cap.tolist(), 'view': frame.metadata['view_id'],
                  'trace_length_pitches': round(length, 2), 'direct_public_anchor': direct_anchor,
                  'kind': 'metal_endpoint' if seat else 'aligned_jacket' if aligned else 'jacket_end'}
        if retain_measurements and seat:
            report['metal_native'] = seat['native_endpoint']
            # Verify the aperture at calibrated board height, without claiming
            # that the other camera traced this particular cable.
            pair = paired_mouth_observation(hole, list(frames.values()), holes, planner.board_y, images,
                                            verifier, required_camera=frame.observation)
            if pair:
                report['paired_mouth'] = pair
        previous = terminals[hole].get(frame.observation)
        if previous is None or ('metal_endpoint', 'aligned_jacket', 'jacket_end').index(report['kind']) < (
                'metal_endpoint', 'aligned_jacket', 'jacket_end').index(previous['kind']):
            terminals[hole][frame.observation] = report

    for source in sources:
        marks = source.get('body_points_native')
        if not marks or len(marks) < 2 or source['observation'] not in frames:
            continue
        frame = frames[source['observation']]
        pitch = planner.pitches[frame.metadata['view_id']]
        mask = reader.wire_color(frame.rgb, color)
        if mask is None:
            continue
        anchor = anchors.get(frame.observation)
        direct_anchor = anchor is not None
        if anchor is None:
            seed = _border_seed(mask, marks, pitch)
            if seed is None:
                continue
            anchor = {'observation': frame.observation, 'point_display': frame.display(seed),
                      'external': external, 'insulation_color': color}
        routes = [route for _, route in reader.wire_paths(frame, anchor)
                  if max(cKDTree(route).query(marks)[0]) <= .55 * pitch]
        if not routes:
            continue
        longest = max(map(len, routes))
        for route in routes:
            if len(route) < .94 * longest:
                continue
            tip = route[-1].astype(float)
            index, = frame.neighbouring_holes(tip, 1)
            if np.linalg.norm(frame.xy[index] - tip) > .70 * pitch:
                continue
            seat = None
            if not assume_board_inserted or retain_terminal_evidence:
                seat, _ = verifier.metal_seat(frame, tip, holes, images)
            hole = frame.names[index]
            tail = route[-max(28, round(3 * pitch)):]
            tail = tail[np.linspace(0, len(tail) - 1, min(31, len(tail))).round().astype(int)]
            observed[hole].append((frame.observation, len(route), tail.tolist(), seat if not assume_board_inserted else None))
            remember(frame, hole, route, len(route) / longest, direct_anchor, seat)
            if direct_anchor:
                direct_views.add(frame.observation)

    if assume_board_inserted and (not observed or cross_check_public_entries):
        # A public entry is a usable seed even when the opening did not locate
        # the cable. Keep the trace as a proposal, without assigning ownership
        # at a crossing or treating a stopped color segment as a contact.
        for obs, anchor in anchors.items():
            if obs in direct_views:
                continue
            frame = frames[obs]
            pitch = planner.pitches[frame.metadata['view_id']]
            routes = reader.wire_paths(frame, anchor)
            longest = max((len(path) for _, path in routes), default=1)
            for _, path in routes:
                tip = path[-1]
                index, = frame.neighbouring_holes(tip, 1)
                if np.linalg.norm(frame.xy[index] - tip) <= .70 * pitch:
                    tail = path[-max(28, round(3 * pitch)):]
                    hole = frame.names[index]
                    observed[hole].append((obs, len(path), tail.tolist(), None))
                    seat, _ = verifier.metal_seat(frame, tip, holes, images) if retain_terminal_evidence else (None, {})
                    remember(frame, hole, path, len(path) / longest, True, seat)

    candidates, has_metal = [], any(row[3] for reports in observed.values() for row in reports)
    for hole, reports in observed.items():
        if has_metal and not any(row[3] for row in reports):
            continue
        traces, points = {}, {}
        for obs, _, path, seat in sorted(reports, key=lambda row: -row[1]):
            traces.setdefault(obs, path)
            if seat:
                points[obs] = seat['native_endpoint']
        candidates.append({'hole': hole, 'native_paths': traces, 'points': points,
                           **({'terminal_evidence': list(terminals[hole].values())} if retain_terminal_evidence else {})})
    if not candidates or len(candidates) > 3:
        # Limit overlay clutter separately from the evidence available to inference.
        return {'status': 'wire_endpoint_unresolved', 'insulation_color': color,
                **({'measurements': candidates} if retain_measurements else {})}
    if retain_measurements:
        has_metal = any(hit['kind'] == 'metal_endpoint' for hits in terminals.values() for hit in hits.values())
    return {'status': 'metal_seat_proposed' if has_metal else 'jacket_end_only', 'pair': candidates,
            'insulation_color': color}
