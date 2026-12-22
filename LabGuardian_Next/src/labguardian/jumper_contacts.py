"""Cross-view jacket matching and board-level verification of both jumper ends."""
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from .geometry import project


COLORS = {'red', 'orange', 'yellow', 'green', 'blue'}


def observed_jumper_menus(frames, detector):
    """Group candidate alternatives that share a native RGB track."""
    views = {}
    for frame in frames.values():
        height, width = frame.rgb.shape[:2]
        name = frame.metadata['view_id']
        views[name] = SimpleNamespace(view=name, width=width, height=height, rgb=frame.rgb, projected=frame.holes,
                                      pitch=lambda hole, frame=frame: frame.local_pitch(frame.holes[hole]))
    candidates = detector.jumper_candidates(views)
    sharing = {}
    for item in candidates:
        tracks = set(item['source_track_ids'])
        merged = set().union(tracks, *(sharing[track] for track in tracks if track in sharing))
        for track in merged:
            sharing[track] = merged
    groups = defaultdict(list)
    for item in candidates:
        group = tuple(sorted(sharing[item['source_track_ids'][0]]))
        groups[group].append(item)
    menus = []
    for index, group in enumerate(groups.values(), 1):
        witnesses = {}
        for item in group:
            for witness in item['witnesses']:
                witnesses.setdefault(witness['track_id'], witness)
        views = {witness['view_id'] for witness in witnesses.values()}
        menus.append({'id': f'rgb_wire_{index:02d}', 'witnesses': list(witnesses.values()),
                      'ambiguous_views': len(views) != len(witnesses), 'status': group[0]['status']})
    return menus


def distal_tail(frame, path, cap, center_tail, distance):
    """Recenter the ordered native suffix on its observed insulation."""
    points = np.asarray(path, dtype=float).copy()
    points[-1] = cap
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    pitch = frame.local_pitch(cap)
    if length[-1] < 1.35 * pitch:
        return None, None
    span = min(length[-1], 2.7 * pitch)
    grid = np.linspace(length[-1] - span, length[-1], 50)
    dense = np.column_stack([np.interp(grid, length, xy) for xy in points.T]).round().astype(int)
    tail = center_tail(dense, frame, distance)
    tail[-1] = cap
    return tail, dense


def aligned_full_track(frame, witness, target, companion, plane, kernels):
    """Match the whole ordered jacket without aligning by nominal holes."""
    join, trace, tracks = kernels['wire_join'], kernels['trace_evidence'], kernels['neutral_tracks']
    path = np.asarray(witness['trace_samples_native'])
    other = np.asarray(companion['trace_samples_native'])
    caps = witness['tip_estimates_native']
    forward = tracks.projection_bands(frame, target, path, plane)
    options = []
    for points, tips in ((other, companion['tip_estimates_native']), (other[::-1], companion['tip_estimates_native'][::-1])):
        worlds = [join.intersect_rays(frame, target, a, b) for a, b in zip(caps, tips, strict=True)]
        if not all(-.20 <= world[1] - plane <= 1.5 and all(
            np.linalg.norm(trace.projected(view.view['camera'], world) - xy) <= .20 * view.local_pitch(xy)
            for view, xy in ((frame, a), (target, b))) for world, a, b in zip(worlds, caps, tips, strict=True)):
            continue
        backward = tracks.projection_bands(target, frame, points, plane)
        distances = tracks.projection_rank(target, forward, points), tracks.projection_rank(frame, backward, path)
        if None not in distances:
            options.append([(tip, world) for tip, world in zip(tips, worlds, strict=True)])
    return options[0] if len(options) == 1 else None


def corroborating_caps(witness, frame, companions, names, plane, kernels):
    ends = [{}, {}]
    for other in companions:
        view = other['view_id']
        if view == witness['view_id'] or other['color_family'] != witness['color_family']:
            continue
        target = names[view]
        aligned = aligned_full_track(frame, witness, target, other, plane, kernels)
        if aligned is not None:
            for result, item in zip(ends, aligned, strict=True):
                result[target.observation] = item
    return ends


def measure_end(frame, path, cap, color, frames, holes, plane, images, kernels, distance, corroboration):
    wires, solver = kernels['find_wires'], kernels['wire_join']
    tail, dense = distal_tail(frame, path, cap, wires.center_tail, distance)
    if tail is None:
        return {'status': 'insufficient_ordered_source_trace'}
    paired, _, audit = wires.route_observations(frames, frames, frame, tail, dense, color, holes, plane, images)
    receipts = []
    for item in paired:
        observed = item['observations']
        if all(np.linalg.norm(np.asarray(detail['native_endpoint']) - detail['jacket_tip_native'])
               <= .40 * frames[obs].local_pitch(detail['native_endpoint']) for obs, detail in observed.items()):
            receipts.append({'hole': item['hole'], 'kind': 'paired_metal_at_matched_caps',
                             'points': {obs: detail['native_endpoint'] for obs, detail in observed.items()}})
    for obs, data in audit['jacket_matches'].items():
        target = frames[obs]
        if data.get('reason') or 'matched_tip_native' not in data or solver.board_tilt(target) > .95:
            continue
        matched = np.asarray(data['matched_tip_native'])
        world = solver.intersect_rays(frame, target, tail[-1], matched)
        if not 0 < world[1] - plane <= 1.5:
            continue
        point, report = solver.follow_bare_lead(target, matched, world, plane)
        if point is not None:
            hole = images.locate(target.metadata, target.display(point))['hole']
            if hole:
                receipts.append({'hole': hole, 'kind': 'continuous_bare_lead_after_paired_cap',
                                 'points': {obs: point.tolist()}, 'bare_path_native': report['bare_path_native']})
        else:
            data['bare_lead_rejection'] = report.get('reason')
    for obs, (other_cap, world) in corroboration.items():
        target = frames[obs]
        if solver.board_tilt(target) > .95:
            continue
        point, report = (solver.follow_bare_lead(target, np.asarray(other_cap), world, plane)
                         if world[1] > plane else (None, {}))
        if point is not None:
            hole = images.locate(target.metadata, target.display(point))['hole']
            if hole:
                receipts.append({'hole': hole, 'kind': 'continuous_bare_lead_after_full_track_match',
                                 'points': {obs: point.tolist()}, 'bare_path_native': report['bare_path_native']})
        if world[1] - plane <= .55:
            seat, _ = wires.metal_seat(target, np.asarray(other_cap), holes, images)
            if seat is not None:
                hole = seat['localized_hole']
                if np.linalg.norm((world - holes[hole])[[0, 2]]) <= .28:
                    receipts.append({'hole': hole, 'kind': 'metal_at_calibrated_low_jacket_cap',
                                     'points': {obs: seat['native_endpoint']}, 'cap_world': world.tolist()})
    choices = {row['hole'] for row in receipts}
    return {'status': 'verified' if len(choices) == 1 else 'ambiguous' if choices else 'no_insertion_proof',
            'hole': next(iter(choices)) if len(choices) == 1 else None,
            'caps': {frame.observation: cap, **{obs: row['matched_tip_native'] for obs, row in audit['jacket_matches'].items()
                     if 'matched_tip_native' in row and not row.get('reason')}},
            'whole_jacket_caps': {obs: {'tip_native': point, 'cap_world': world.tolist()}
                                  for obs, (point, world) in corroboration.items()},
            'source_tail_native': tail.tolist(), 'evidence': receipts, 'matches': audit}


def measure_tracks(menus, frames, images, kernels):
    """Read only observed frame pixels and calibration, without taking hole hypotheses."""
    names = {frame.metadata['view_id']: frame for frame in frames.values()}
    holes = {row['hole_id']: np.asarray([row['center'][axis] for axis in 'xyz']) for row in images.holes}
    plane = float(np.median([point[1] for point in holes.values()]))
    masks, traces = {}, []
    for menu in menus:
        row = {'id': menu['id'], 'candidate_status': menu['status'], 'ends': [], 'pair': None}
        chromatic = [w for w in menu['witnesses'] if w['color_family'] in COLORS and w['view_id'] in names]
        if chromatic and not menu['ambiguous_views']:
            witness = min(chromatic, key=lambda w: (w['view_id'] != 'v01', -w['component_tube_fraction'], w['view_id']))
            frame, color = names[witness['view_id']], witness['color_family']
            key = frame.observation, color
            if key not in masks:
                masks[key] = distance_transform_edt(kernels['trace_evidence'].wire_color(frame.rgb, color))
            path, tips = witness['trace_samples_native'], witness['tip_estimates_native']
            caps = corroborating_caps(witness, frame, chromatic, names, plane, kernels)
            ends = [measure_end(frame, route, tip, color, frames, holes, plane, images, kernels, masks[key], evidence)
                    for route, tip, evidence in ((path[::-1], tips[0], caps[0]), (path, tips[1], caps[1]))]
            known = [end.get('hole') for end in ends]
            ids = [value for value in known if value]
            row.update(source=frame.observation, color=color, ends=ends,
                       pair=sorted(ids) if len(set(ids)) == 2 else None)
        else:
            row['reason'] = 'ambiguous_source_tracks' if menu['ambiguous_views'] else 'no_supported_chromatic_source'
        traces.append(row)
    counts = Counter(hole for row in traces for hole in {end['hole'] for end in row['ends'] if end.get('hole')})
    for row in traces:
        row['disjoint_pair'] = row['pair'] if row['pair'] and all(counts[hole] == 1 for hole in row['pair']) else None
    return traces


def _component_hue(planner, view, track):
    x, y = track.tree.data.astype(int).T
    return float(np.median(planner.hsv[view][y, x, 0]))


def _same_hue_tracks(planner, view, root, color):
    hue = _component_hue(planner, view, root)
    return [track for track in planner.tracks(view, color) if abs(_component_hue(planner, view, track) - hue) <= 3]


def distal_jacket_fragment(planner, view, bounds, color, known_mouth):
    """Locate a plausible continuation for a review crop without confirming a contact."""
    root = next((track for track in planner.tracks(view, color) if track.bounds == tuple(bounds)), None)
    if root is None:
        return None
    pixels = root.tree.data
    pitch = planner.pitches[view]
    axis = int(np.argmax(np.ptp(pixels, axis=0)))
    ends = pixels[:, axis].min(), pixels[:, axis].max()
    distances = [abs(known_mouth[axis] - end) for end in ends]
    if min(distances) > 1.4 * pitch or abs(distances[0] - distances[1]) <= pitch:
        return None
    sign = 1 if distances[0] < distances[1] else -1
    limit = max(sign * pixels[:, axis])
    tip = cKDTree(pixels[sign * pixels[:, axis] >= limit - .55 * pitch])
    possible = []
    for track in _same_hue_tracks(planner, view, root, color):
        if track is root or max(sign * track.tree.data[:, axis]) <= limit + .30 * pitch:
            continue
        distance = tip.query(track.tree.data)[0].min()
        if .18 * pitch < distance <= 1.25 * pitch:
            possible.append(track.bounds)
    if len(possible) != 1:
        return None
    left, top, right, bottom = possible[0]
    return [[left - pitch, top - pitch], [right + pitch, bottom + pitch]]


def _terminal_pixels(root, close_tracks, pitch):
    """Join a short segmentation gap only at the two ends of the matched jacket."""
    body = root.tree.data
    axis = int(np.argmax(np.ptp(body, axis=0)))
    for sign in (-1, 1):
        limit = max(sign * body[:, axis])
        end = body[sign * body[:, axis] >= limit - .55 * pitch]
        nearby = cKDTree(end)
        extensions = []
        for piece in close_tracks:
            if piece is root:
                continue
            pixels = piece.tree.data
            if max(sign * pixels[:, axis]) <= limit + .25 * pitch:
                continue
            distances, _ = nearby.query(pixels[sign * pixels[:, axis] >= limit - .25 * pitch])
            if len(distances) and min(distances) <= .18 * pitch:
                extensions.append(pixels)
        if len(extensions) > 1:
            yield None
        elif extensions:
            pixels, = extensions
            far = max(sign * pixels[:, axis])
            yield pixels[sign * pixels[:, axis] >= far - .55 * pitch]
        else:
            yield end


def _seats_at_ends(frame, root, same_hue, holes, images, reader):
    pitch = frame.local_pitch(root.tree.data.mean(axis=0))
    result = []
    for pixels in _terminal_pixels(root, same_hue, pitch):
        seats = []
        if pixels is not None:
            distance, near = cKDTree(pixels).query(frame.xy)
            for index in np.flatnonzero(distance < .45 * pitch):
                cap = pixels[near[index]]
                observation, _ = reader.metal_seat(frame, cap, holes, images)
                if observation and observation['localized_hole'] == frame.names[index]:
                    seats.append(observation)
        result.append(seats)
    return result


def _paired_seats(primary, observation, alternative, tracks, holes, plane, images, reader):
    hole = observation['localized_hole']
    mouth = alternative.holes[hole]
    pitch = alternative.local_pitch(mouth)
    options = []
    for track in tracks:
        distance, index = track.tree.query(mouth)
        if distance > .45 * pitch:
            continue
        other, _ = reader.metal_seat(alternative, track.tree.data[index], holes, images)
        if other and other['localized_hole'] == hole:
            proof = reader.calibrated_seat_pair(primary, observation, alternative, other, holes, plane)
            if proof['accepted']:
                options.append((other, proof))
    if len(options) != 1:
        return None
    (other, proof), = options
    scans = {primary.observation: observation, alternative.observation: other}
    return {'status': 'verified', 'hole': hole,
            'caps': {obs: seat['jacket_tip_native'] for obs, seat in scans.items()},
            'evidence': [{'hole': hole, 'kind': 'matching_jacket_end_and_two_apertures',
                          'points': {obs: seat['native_endpoint'] for obs, seat in scans.items()}, 'calibration': proof}]}


def _forward_pixels(track, approach, pitch):
    pixels = track.tree.data
    axis = int(np.argmax(np.ptp(pixels, axis=0)))
    center = np.mean(pixels, axis=0)
    side = 1 if approach[axis] < center[axis] else -1
    reach = side * pixels[:, axis]
    return pixels[reach >= reach.max() - .45 * pitch]


def _bridged_fragments(planner, view, root, approach, color, alternative, peer, rivals):
    """Cross only short, visibly occluded gaps with corroborating jacket pixels in another image."""
    hue = _component_hue(planner, view, root)
    pieces = [track for track in planner.tracks(view, color)
              if track is not root and abs(_component_hue(planner, view, track) - hue) <= 6]
    alternates = [track for track in planner.tracks(alternative, color) if track is not peer]
    hsv, pitch = planner.hsv[view], planner.pitches[view]
    peer_pitch = planner.pitches[alternative]
    current, bridges = root, []
    while pieces:
        end = _forward_pixels(current, approach, pitch)
        edge = cKDTree(end)
        options = []
        for piece in pieces:
            pixels = piece.tree.data
            distances, nearest = edge.query(pixels)
            index = int(distances.argmin())
            gap = float(distances[index])
            if not .18 * pitch < gap <= .90 * pitch:
                continue
            start, finish = end[nearest[index]], pixels[index]
            if np.dot(start - approach, finish - start) <= 0:
                continue
            # The missing segment must coincide with a differently colored foreground object.
            between = np.linspace(start, finish, round(gap) + 1)[1:-1].round().astype(int)
            x, y = between.T
            h, s, v = hsv[y, x].astype(float).T
            delta = np.abs(h - hue)
            foreground = (s >= 56) & (v >= 68) & (np.minimum(delta, 256 - delta) >= 14)
            if len(foreground) < 3 or np.mean(foreground) < .70:
                continue
            if any(min(piece.tree.query(points)[0]) <= .38 * pitch for points in rivals if points):
                continue
            bands = [band for band in planner.bands(view, alternative, piece.samples,
                                                    height_steps=(.35, .55, .75, 1, 1.25, 1.5, 1.75, 2)) if len(band)]
            if len(bands) < 4:
                continue

            def support(track):
                return float(np.mean([track.tree.query(band)[0].min() <= .40 * peer_pitch for band in bands]))

            strength = support(peer)
            if strength >= .70 and all(support(track) < .50 for track in alternates):
                options.append((piece, finish, {'gap_native': [start.tolist(), finish.tolist()],
                                               'foreground_coverage': round(float(np.mean(foreground)), 3),
                                               'paired_jacket_support': round(strength, 3),
                                               'fragment_bounds': list(piece.bounds)}))
        if not options:
            break
        if len(options) != 1:
            return None
        (current, approach, bridge), = options
        bridges.append(bridge)
        pieces = [piece for piece in pieces if piece is not current]
    if not bridges:
        return None
    return _forward_pixels(current, approach, pitch), bridges


def _metal_below_jacket(frame, cap, seat, holes, plane):
    tip = np.asarray(seat['native_endpoint'])
    shaft = tip - cap
    length = float(np.linalg.norm(shaft))
    pitch = frame.local_pitch(tip)
    if not 3 <= length <= .42 * pitch:
        return False
    hole = holes[seat['localized_hole']]
    camera = frame.view['camera']
    up = np.array(project(dict(zip('xyz', [hole[0], plane + .55, hole[2]])), camera)) - frame.holes[seat['localized_hole']]
    if not np.linalg.norm(up) or np.dot(shaft, up) / (length * np.linalg.norm(up)) > -.85:
        return False
    samples = frame.sample(np.linspace(cap, tip, round(length) + 1)[1:])
    brightness = samples.mean(axis=1)
    metal = (np.ptp(samples, axis=1) <= .16) & (brightness >= .33) & (brightness <= .83)
    return bool(np.all(metal))


def _seat_after_occlusion(view, root, other_view, peer, retained_hole, frame, holes, plane, images,
                          reader, color, planner, rivals):
    trail = _bridged_fragments(planner, view, root, frame.holes[retained_hole], color, other_view, peer, rivals)
    if trail is None:
        return []
    pixels, bridges = trail
    distances, nearest = cKDTree(pixels).query(frame.xy)
    matched = []
    for index in np.flatnonzero(distances < .45 * planner.pitches[view]):
        if frame.names[index] == retained_hole:
            continue
        cap = pixels[nearest[index]]
        seat, _ = reader.metal_seat(frame, cap, holes, images)
        if seat and seat['localized_hole'] == frame.names[index] and _metal_below_jacket(frame, cap, seat, holes, plane):
            matched.append({'status': 'verified', 'hole': seat['localized_hole'],
                            'caps': {frame.observation: seat['jacket_tip_native']},
                            'evidence': [{'hole': seat['localized_hole'], 'kind': 'visible_seat_after_corroborated_occlusions',
                                          'points': {frame.observation: seat['native_endpoint']},
                                          'paired_jacket_view': other_view, 'occlusion_bridges': bridges}]})
    return matched


def verify_split_jacket_seats(obj, marks, color, planner, frames, images, kernels, *, occluded_rivals=None):
    """Use both oblique views to seat the ends of a wire already grounded by its jacket."""
    pins = obj['pins']
    retained = [pin['hole'] for pin in pins if pin.get('hole')]
    if (obj['category'] != 'wire' or color not in COLORS or len(retained) != 1
            or {pin['label'] for pin in pins} != {'1', '2'}
            or any(pin.get('external') or pin.get('connection_state', 'unknown') not in {'board_contact', 'unknown'}
                   for pin in pins)):
        return None
    oblique = {frame.metadata['view_id']: frame for frame in frames.values()
               if kernels['wire_join'].board_tilt(frame) <= .95}
    tracks = {}
    for view, frame in oblique.items():
        bounds = {tuple(mark['track_rect_native']) for mark in marks if mark['view_id'] == view}
        options = [track for track in planner.tracks(view, color) if track.bounds in bounds]
        if len(options) == 1:
            root, = options
            tracks[view] = root, _same_hue_tracks(planner, view, root, color)
    if len(tracks) < 2:
        return None
    holes = {row['hole_id']: np.asarray([row['center'][key] for key in 'xyz']) for row in images.holes}
    plane = float(np.median([point[1] for point in holes.values()]))
    reader = kernels['find_wires']
    pairs = {}
    known_ends = {}
    for view, (root, same_hue) in tracks.items():
        frame = oblique[view]
        readings = _seats_at_ends(frame, root, same_hue, holes, images, reader)
        verified = []
        for seats in readings:
            by_hole = {}
            for other_view in tracks.keys() - {view}:
                for observation in seats:
                    paired = _paired_seats(frame, observation, oblique[other_view], tracks[other_view][1],
                                           holes, plane, images, reader)
                    if paired:
                        by_hole.setdefault(paired['hole'], paired)
            verified.append(by_hole)
            if retained[0] in by_hole:
                known_ends[view] = by_hole[retained[0]]
        for left, right in ((a, b) for a in verified[0].values() for b in verified[1].values()):
            pair = tuple(sorted((left['hole'], right['hole'])))
            if pair[0] != pair[1] and retained[0] in pair:
                pairs.setdefault(pair, [left, right])
    if not pairs and occluded_rivals is not None:
        for view, preserved in known_ends.items():
            for alternative in sorted(tracks.keys() - {view}):
                for located in _seat_after_occlusion(view, tracks[view][0], alternative, tracks[alternative][0],
                                                     retained[0], oblique[view], holes, plane, images, reader, color,
                                                     planner, occluded_rivals.get(view, [])):
                    pair = tuple(sorted((retained[0], located['hole'])))
                    pairs.setdefault(pair, [preserved, located])
    if len(pairs) != 1:
        return None
    pair, = pairs
    return {'disjoint_pair': list(pair), 'ends': pairs[pair]}
