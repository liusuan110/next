"""Verify two-terminal contacts along calibrated, bent bare-metal leads."""

from collections import Counter, defaultdict
from itertools import combinations, product

import numpy as np
from scipy import ndimage

from .contact_verifier import observed_frames, readers
from .resistor_sources import match_body
from .spatial_jumpers import _world_to_pixels


DISK_DESCRIPTORS = ('disc', 'disk', 'ceramic', '圆片', '瓷片')
SHAFT_SAMPLES = 29
RIDGE_THRESHOLD = .028


def _disk_pixels(frame, seed, pitch):
    x, y = np.rint(seed).astype(int)
    half = round(1.3 * pitch)
    left, top = max(0, x - half), max(0, y - half)
    red, green, blue = np.moveaxis(frame.rgb[top:y + half + 1, left:x + half + 1], -1, 0)
    amber = ((red - blue > .21) & (green - blue > .11) & (red > green + .065)
             & (red > .40) & (green > .28) & (green >= red * .51))
    labels, _ = ndimage.label(amber)
    candidates = []
    for index, (rows, cols) in enumerate(ndimage.find_objects(labels), 1):
        yy, xx = np.nonzero(labels[rows, cols] == index)
        points = np.column_stack((xx + cols.start + left, yy + rows.start + top))
        distance = np.linalg.norm(points.mean(axis=0) - seed)
        if (.12 * pitch ** 2 <= len(points) <= 3.5 * pitch ** 2 and distance <= .58 * pitch
                and np.ptp(points, axis=0).max() <= 2.5 * pitch):
            candidates.append((distance, points))
    return min(candidates, key=lambda item: item[0])[1] if candidates else None


def _disk_pose(marks, frames, top, planner, modules, *, overhead_box=None):
    reader = modules['trace_evidence']
    shapes = {obs: pixels for obs, seed in marks.items()
              if (pixels := _disk_pixels(frames[obs], seed, planner.pitches[frames[obs].metadata['view_id']])) is not None}
    if len(shapes) < 2 or (top not in shapes and overhead_box is None):
        return None
    centers = {obs: pixels.mean(axis=0) for obs, pixels in shapes.items()}
    fits = []
    for a, b in combinations(centers, 2):
        world = modules['wire_join'].intersect_rays(frames[a], frames[b], centers[a], centers[b])
        errors = [np.linalg.norm(reader.projected(frames[obs].view['camera'], world) - point)
                  / planner.pitches[frames[obs].metadata['view_id']] for obs, point in centers.items()]
        if .25 < (world[1] - planner.board_y) / planner.world_pitch < 3. and max(errors) < .34:
            fits.append((np.mean(errors), world))
    if not fits:
        return None
    world = min(fits, key=lambda item: item[0])[1]
    if top not in shapes:
        frame = frames[top]
        pitch = planner.pitches[planner.top]
        seed = reader.projected(frame.view['camera'], world)
        if seed is None or not np.isfinite(seed).all():
            return None
        x0, y0, x1, y1 = overhead_box
        x, y = seed
        if not (x0 - .75 * pitch <= x <= x1 + .75 * pitch and y0 - .75 * pitch <= y <= y1 + .75 * pitch):
            return None
        shape = _disk_pixels(frame, seed, pitch)
        if shape is None or np.linalg.norm(shape.mean(axis=0) - seed) > .34 * pitch:
            return None
        shapes[top] = shape
        centers[top] = shape.mean(axis=0)
    pixels = shapes[top] - centers[top]
    _, _, directions = np.linalg.svd(pixels, full_matrices=False)
    along, across = directions
    if np.ptp(pixels @ along) < 1.55 * np.ptp(pixels @ across):
        return None
    spread = .35 * planner.pitches[planner.top]
    ends = [reader.ray_at_height(frames[top], centers[top] + sign * spread * along, world[1])[[0, 2]]
            for sign in (-1, 1)]
    axis = ends[1] - ends[0]
    return world, axis / np.linalg.norm(axis), centers


def _pose(obj, sources, frames, top, planner, modules, *, allow_projected_overhead_seed=False):
    marks = {row['observation']: np.mean(row['body_points_native'], axis=0) for row in sources
             if row.get('body_points_native') and row.get('observation') in frames}
    if len(marks) < 2:
        return None
    if obj['category'] == 'capacitor':
        box = None
        if allow_projected_overhead_seed:
            box = next((row['rect_native'] for row in sources if row.get('view_id') == planner.top), None)
        return _disk_pose(marks, frames, top, planner, modules, overhead_box=box)
    if top not in marks:
        return None
    body = match_body(frames, modules['trace_evidence'], top, marks[top], planner.board_y)
    if not body:
        return None
    centers = body['centers']
    witnessed = centers.keys() & marks.keys()
    if len(witnessed) < 2 or any(np.linalg.norm(centers[obs] - marks[obs])
                                > .80 * planner.pitches[frames[obs].metadata['view_id']] for obs in witnessed):
        return None
    return body['world'], body['axis'], centers


def _curves(body, aperture, unit, *, disk):
    horizontal = (aperture - body)[[0, 2]]
    direction = horizontal / np.linalg.norm(horizontal)
    transverse = np.array([-direction[1], direction[0]])
    starts = (.42, .60) if disk else (.85, 1.08, 1.24)
    heights = (-.24, -.09, .08) if disk else (-.18, 0, .17)
    root_offset, root_height, turn_height, turn_offset, lateral = np.array(list(product(
        starts, heights, (.15, .31, .46, .65, .88, 1.21), (0, .15, .30, .50), (-.14, 0, .14)))).T
    roots = np.repeat(body[None, :], len(root_offset), axis=0)
    roots[:, [0, 2]] += direction * root_offset[:, None] * unit
    roots[:, 1] += root_height * unit
    turns = np.repeat(aperture[None, :], len(root_offset), axis=0)
    turns[:, [0, 2]] -= direction * turn_offset[:, None] * unit
    turns[:, 1] += turn_height * unit
    shaft_steps = np.linspace(0, 1, SHAFT_SAMPLES)[None, :, None]
    shafts = (1 - shaft_steps) * roots[:, None, :] + shaft_steps * turns[:, None, :]
    shafts[:, :, [0, 2]] += np.sin(np.pi * shaft_steps) * transverse * lateral[:, None, None] * unit
    descent_steps = np.linspace(.10, 1, 12)[None, :, None]
    descents = (1 - descent_steps) * turns[:, None, :] + descent_steps * aperture[None, None, :]
    return np.concatenate((shafts, descents), axis=1)


def _ridge_strength(frame, paths, pitch):
    # Compare the same projected 3-D track with two image flanks.
    xy = _world_to_pixels(frame.view['camera'], paths.reshape(-1, 3)).reshape((*paths.shape[:2], 2))
    direction = np.gradient(xy, axis=1)
    normal = direction[:, :, [1, 0]] * [-1., 1.]
    normal /= np.maximum(.1, np.linalg.norm(normal, axis=2, keepdims=True))
    flank = max(1.1, pitch * .095) * normal
    pixels = frame.sample(xy.reshape(-1, 2)).reshape((*paths.shape[:2], 3))
    gray = pixels.mean(axis=2)
    left = frame.sample((xy - flank).reshape(-1, 2)).reshape(pixels.shape).mean(axis=2)
    right = frame.sample((xy + flank).reshape(-1, 2)).reshape(pixels.shape).mean(axis=2)
    strength = np.maximum(np.minimum(gray - left, gray - right), .66 * np.minimum(left - gray, right - gray))
    return np.maximum(strength, 0) * (np.ptp(pixels, axis=2) < .15) * (gray > .32) * (gray < .97)


def _score_path_bank(signal, oblique, *, retain_weak=False):
    measured = np.clip(signal, 0., .16)
    seen = signal >= RIDGE_THRESHOLD
    votes = seen[:, :, :SHAFT_SAMPLES].sum(axis=0)
    root = (votes[:, 4:15] > 0).mean(axis=1)
    shaft = (votes > 0).mean(axis=1)
    distal = (votes[:, 19:] > 0).mean(axis=1)
    descent = seen[oblique, :, SHAFT_SAMPLES:-2].mean(axis=2).max(axis=0)
    multi = (votes > 1).mean(axis=1)
    distal_multi = (votes[:, 19:] > 1).mean(axis=1)
    shaft_strength = measured[:, :, :SHAFT_SAMPLES].max(axis=0).mean(axis=1)
    descent_strength = measured[oblique, :, SHAFT_SAMPLES:-2].mean(axis=2).max(axis=0)
    rating = root + shaft + distal + .90 * descent + 1.30 * multi + distal_multi
    rating += .94 * shaft_strength + .90 * descent_strength
    best = int(rating.argmax())
    qualified = (root[best] >= .58 and shaft[best] >= .72 and distal[best] >= .65
                 and multi[best] >= .24 and distal_multi[best] >= .19)
    if not qualified and not retain_weak:
        return None
    return best, {'score': float(rating[best]), 'shaft': float(shaft[best]), 'distal': float(distal[best]),
                  'shaft_multiview': float(multi[best]), 'distal_multiview': float(distal_multi[best]),
                  'descent': float(descent[best]), **({'qualified': bool(qualified)} if retain_weak else {})}


def _observed_mouth(hole, path, frames, holes, images, top, planner, reader, *, project_only=False):
    direction = (path[-1] - path[0]) * [1., 0., 1.]
    direction /= np.linalg.norm(direction)
    extension = path[-1] + np.linspace(.18, .84, 12)[:, None] * direction * planner.world_pitch
    extension[:, 1] = path[SHAFT_SAMPLES - 1, 1]
    fraction = {obs: float((_ridge_strength(frame, extension[None, :, :],
                                          planner.pitches[frame.metadata['view_id']])[0] > RIDGE_THRESHOLD).mean())
                for obs, frame in frames.items()}
    # A continuous overhead shaft carries on past a projected intermediate hole.
    if fraction[top] >= .34 or project_only:
        return {}, fraction
    seats = {}
    for obs, frame in frames.items():
        if hole in frame.holes and fraction[obs] < .55:
            measure, _ = reader.metal_seat(frame, frame.holes[hole], holes, images)
            if measure is not None and measure['localized_hole'] == hole:
                seats[obs] = measure['native_endpoint']
    return seats, fraction


def passive_pair(obj, sources, frames, holes, images, planner, modules, *, allow_projected_overhead_seed=False,
                 assume_board_inserted=False, retain_alternatives=False):
    """Search both sides independently of the previously recorded hole choices."""
    top = next((obs for obs, frame in frames.items() if frame.metadata['view_id'] == planner.top), None)
    if len(frames) < 3 or top is None:
        return {'status': 'insufficient_calibrated_views'}
    pose = _pose(obj, sources, frames, top, planner, modules,
                 allow_projected_overhead_seed=allow_projected_overhead_seed)
    if pose is None:
        return {'status': 'body_pose_unresolved'}
    body, axis, centers = pose
    axis *= 1 if axis[0] >= 0 else -1
    across = np.array([-axis[1], axis[0]])
    oblique = [index for index, obs in enumerate(frames) if obs != top]
    candidates = defaultdict(list)
    alternatives = defaultdict(list)
    for hole, world in holes.items():
        offset = (world - body)[[0, 2]] / planner.world_pitch
        along = float(offset @ axis)
        if not 1.20 < abs(along) <= 6.75 or abs(offset @ across) > .72:
            continue
        curves = _curves(body, world, planner.world_pitch, disk=obj['category'] == 'capacitor')
        signal = np.stack([_ridge_strength(frame, curves, planner.pitches[frame.metadata['view_id']])
                           for frame in frames.values()])
        scored = _score_path_bank(signal, oblique, retain_weak=retain_alternatives)
        if scored is None:
            continue
        best, metrics = scored
        points, continuation = _observed_mouth(hole, curves[best], frames, holes, images, top,
                                               planner, modules['find_wires'], project_only=assume_board_inserted)
        eligible = metrics.get('qualified', True) and (bool(points) or (assume_board_inserted and continuation[top] < .34))
        if eligible or retain_alternatives:
            candidate = {'hole': hole, 'points': points, **metrics,
                'rank': metrics['score'] + .25 * len(points), 'continuation': continuation,
                'world_path': curves[best].round(3).tolist()}
            if assume_board_inserted:
                coverage = (signal[:, best, :SHAFT_SAMPLES] >= RIDGE_THRESHOLD).mean(axis=1)
                candidate['path_observations'] = [obs for obs, share in zip(frames, coverage, strict=True) if share >= .5]
                candidate['shaft_samples'] = {}
                for index, (obs, frame) in enumerate(frames.items()):
                    supported = np.flatnonzero(signal[index, best] >= RIDGE_THRESHOLD)[::5]
                    if len(supported):
                        pixels = _world_to_pixels(frame.view['camera'], curves[best, supported])
                        candidate['shaft_samples'][obs] = [xy.tolist() for xy in pixels if frame.contains(xy)]
            side = -1 if along < 0 else 1
            if retain_alternatives:
                seen = signal[:, best] >= RIDGE_THRESHOLD
                candidate['direction_world'] = ((world - body) / planner.world_pitch).round(3).tolist()
                candidate['per_view'] = {
                    frame.metadata['view_id']: {
                        'shaft': round(float(seen[i, :SHAFT_SAMPLES].mean()), 3),
                        'distal': round(float(seen[i, 19:SHAFT_SAMPLES].mean()), 3),
                        'descent': round(float(seen[i, SHAFT_SAMPLES:-2].mean()), 3),
                        'continuation': round(continuation[obs], 3),
                        'metal_past_hole': continuation[obs] >= .34,
                        'visibility': 'weak_or_occluded' if seen[i, 19:SHAFT_SAMPLES].mean() < .4 else 'shaft_visible',
                    } for i, (obs, frame) in enumerate(frames.items())}
                alternatives[side].append(candidate)
            if eligible:
                candidates[side].append(candidate)
    ranked = [sorted(candidates[side], key=lambda row: -row['rank']) for side in (-1, 1)]
    proof = {'body_world': body.tolist(), 'body_native': {obs: xy.tolist() for obs, xy in centers.items()},
             'sides': [[{key: value for key, value in row.items() if key != 'world_path'} for row in group]
                       for group in ranked]}
    if retain_alternatives:
        proof['axis_world_xz'] = axis.tolist()
        proof['ends'] = []
        for side, qualified in zip((-1, 1), ranked, strict=True):
            ordered = sorted(alternatives[side], key=lambda row: (-row['rank'], row['hole']))
            unique = bool(qualified) and (len(qualified) == 1 or qualified[0]['rank'] - qualified[1]['rank'] >= .31)
            top_candidates = ordered[:3]
            views = [frame.metadata['view_id'] for obs, frame in frames.items() if obs != top]
            def complement(view):
                scores = [row['per_view'][view] for row in top_candidates]
                return max((s['distal'] + s['descent'] for s in scores), default=0)
            proof['ends'].append({'direction': side, 'geometry_status': 'single_supported' if unique else
                                  'ambiguous' if ordered else 'no_path', 'candidates': ordered,
                                  'recommended_views': sorted(views, key=lambda view: (-complement(view), view))})
    if any(not group or (len(group) > 1 and group[0]['rank'] - group[1]['rank'] < .31) for group in ranked):
        return {**proof, 'status': 'both_leads_not_unique'}
    return {**proof, 'status': 'lead_paths_projected' if assume_board_inserted else 'supported',
            'pair': [group[0] for group in ranked]}


def _roles(pins, pair, board):
    """Use the independently confirmed opposite contact to keep endpoint identity."""
    evidence = {row['hole']: row for row in pair}
    retained = {pin['label']: pin['hole'] for pin in pins if pin.get('hole') in evidence}
    if retained:
        remaining_roles = sorted(pin['label'] for pin in pins if pin['label'] not in retained)
        remaining_holes = sorted(evidence.keys() - set(retained.values()))
        if len(remaining_roles) != len(remaining_holes):
            return {}
        contacts = {**retained, **dict(zip(remaining_roles, remaining_holes, strict=True))}
        for pin in pins:
            old = pin.get('hole')
            new = contacts[pin['label']]
            if old is None or new == old or board[new] == board[old]:
                continue
            # A change of conductive group requires the old site to fail the
            # mouth check and the new one to have an oblique measured mouth.
            if len(retained) != 1 or not evidence[new]['oblique_mouth']:
                return {}
        return contacts
    if all(not pin.get('hole') for pin in pins):
        return dict(zip(sorted(pin['label'] for pin in pins), (row['hole'] for row in pair), strict=True))
    return {}


def supports_passive_lead_geometry(obj):
    descr = ' '.join(str(obj.get(field, '')) for field in ('description', 'visual_notes')).casefold()
    disk = (obj['category'] == 'capacitor' and any(word in descr for word in DISK_DESCRIPTORS)
            and not obj.get('polarized') and not (obj.get('params') or {}).get('polarized'))
    return len(obj['pins']) == 2 and (obj['category'] == 'resistor' or disk)


def verify_passive_leads(state, deliveries, planner, *, propose_only=False):
    """Commit supported passive pairs without moving a verified or occupied contact."""
    targets = []
    for obj in state.current['instances']:
        if (supports_passive_lead_geometry(obj)
                and all(pin.get('connection_state') in ('unknown', 'board_contact') for pin in obj['pins'])
                and len(state.verified_contacts.get(obj['id'], {})) < 2):
            targets.append(obj)
    if not targets:
        return {}
    modules, _ = readers()
    frames = observed_frames(state.images, deliveries, modules['trace_evidence'].Frame)
    holes = {row['hole_id']: np.array([row['center'][axis] for axis in 'xyz'], dtype=float)
             for row in state.images.holes if row['hole_id'][0] in 'abcdefghij'}
    occupants = defaultdict(set)
    for obj in state.current['instances']:
        for pin in obj['pins']:
            if pin.get('hole'):
                occupants[pin['hole']].add(obj['id'])
    proofs, changes = {}, {}
    for obj in targets:
        ident, pins = obj['id'], obj['pins']
        proof = passive_pair(obj, [row for row in state.sources if row['object'] == ident],
                             frames, holes, state.images, planner, modules)
        proofs[ident] = proof
        if proof['status'] != 'supported':
            continue
        pair = proof['pair']
        for row in pair:
            row['oblique_mouth'] = any(frames[obs].metadata['view_id'] != planner.top for obs in row['points'])
        known = {pin['hole'] for pin in pins if pin.get('hole')}
        chosen = {row['hole'] for row in pair}
        proved_mouths = {row['hole'] for group in proof['sides'] for row in group}
        contacts = _roles(pins, pair, state.images.board)
        if (known - chosen) & proved_mouths or not contacts:
            proof['status'] = 'reported_contact_or_role_unresolved'
            continue
        if any(contacts.get(role) != hole for role, hole in state.verified_contacts.get(ident, {}).items()):
            proof['status'] = 'conflicts_with_verified_contact'
            continue
        if any(occupants[hole] - {ident} for hole in chosen):
            proof['status'] = 'aperture_already_claimed'
            continue
        changes[ident] = contacts
    claims = Counter(hole for pins in changes.values() for hole in pins.values())
    old = {obj['id']: {pin['label']: pin.get('hole') for pin in obj['pins']} for obj in targets}
    for ident, contacts in changes.items():
        proof = proofs[ident]
        if any(claims[hole] > 1 for hole in contacts.values()):
            proof['status'] = 'competing_passive_claims'
            continue
        if propose_only:
            side_holes = {role: sorted({row['hole'] for group in proof['sides'] for row in group[:3]})
                          for role in contacts}
            proof.update(status='proposed', contacts=contacts, before=old[ident], candidate_holes=side_holes)
            continue
        edits = [{'op': 'set_contact', 'object_id': ident, 'label': role, 'position': {'type': 'hole', 'hole_id': hole}}
                 for role, hole in contacts.items() if old[ident][role] != hole]
        if edits:
            proof['revisions'] = state.revise(edits, require_atomic=True)
            if not proof['revisions'] or any(row['status'] != 'applied' for row in proof['revisions']):
                proof['status'] = 'withheld'
                continue
        state.verified_contacts.setdefault(ident, {}).update(contacts)
        proof.update(status='applied' if edits else 'reconfirmed', contacts=contacts, before=old[ident])
    return proofs
