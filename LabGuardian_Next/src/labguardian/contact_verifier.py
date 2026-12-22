"""Adapt previously delivered RGB to the frozen multi-view contact readers."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from .files import sha256 as file_digest
from .geometry import project
from .resistor_sources import body_identifier, body_rect, recover_resistor_sources


EXPERIMENTS = Path(__file__).resolve().parents[2] / 'experiments'
MODULES = {
    'trace_evidence': 'e2_trace_preflight_20261207',
    'wire_join': 'e2_automatic_wire_join_20261207',
    'find_wires': 'e2_independent_contacts_20261207',
    'find_resistor': 'e2_independent_contacts_20261207',
    'neutral_tracks': 'paper_ground_recovery_20261207',
    'rail_seats': 'paper_ground_recovery_20261207',
    'crossing_tracks': 'paper_shared_crossing_20261207',
    'reverse_support': 'paper_shared_crossing_20261207',
    'oblique_tips': 'paper_cross_view_ownership_20261207',
    'global_strokes': 'paper_cross_view_ownership_20261207',
    'resistor': 'paper_contact_validation_20261207',
}
JUMPER_MODULES = {'jumper_recovery': 'e1_identity_bottleneck_20261206', 'wire_trace': 'e1_development_contacts_20261206'}
PAIR_REASONS = {'joint_crossing_assignment_with_calibrated_seats',
                'calibrated_aperture_and_supported_joint_orientation'}
RESISTOR_SHAFT = 'same_role_shaft_matched_and_oblique_seat_supported'
RESISTOR_OCCLUDED_SEAT = 'matched_proximal_shaft_across_observed_occluder_to_two_view_metal_seat'


@lru_cache(maxsize=2)
def readers(*, jumpers=False):
    """Load just the reusable RGB kernels, without any experimental runner or scorer."""
    original = sys.path.copy()
    selected = {**MODULES, **JUMPER_MODULES} if jumpers else MODULES
    paths = {name: EXPERIMENTS / folder / f'{name}.py' for name, folder in selected.items()}
    try:
        sys.path[:0] = list(dict.fromkeys(str(path.parent) for path in paths.values()))
        modules = {}
        for name, path in paths.items():
            module = import_module(name)
            if Path(module.__file__).resolve() != path.resolve():
                raise ValueError(f'contact reader uses an unexpected source module: {name}')
            modules[name] = module
        return modules, {name: file_digest(path) for name, path in paths.items()}
    finally:
        sys.path[:] = original


def observed_frames(images, deliveries, frame_type):
    """Use the content of registered original deliveries, excluding ruler pixels."""
    frames = {}
    for delivery in deliveries:
        meta = delivery.frame
        camera = images.views[meta['view_id']]
        width, height = camera['width'], camera['height']
        if meta['rect_native'] != [0, 0, width, height] or meta['display_scale'] != 1:
            continue
        if meta['source_sha256'] != images.sources[meta['view_id']][1]:
            raise ValueError('delivered original has a different calibration source')
        if file_digest(delivery.path) != delivery.digest:
            raise ValueError('delivered original was modified')
        with Image.open(delivery.path) as image:
            native = image.convert('RGB').crop(meta['content_rect_display'])
            if native.size != (width, height) or sha256(native.tobytes()).hexdigest() != delivery.content_digest:
                raise ValueError('unexpected source pixels in a delivered original')
            rgb = np.asarray(native, dtype=np.float32) / 255
        obs = meta['observation']
        left, top = meta['content_rect_display'][:2]
        reader_meta = {**meta, 'display_to_native': {'offset': [-left, -top], 'scale': [1, 1]}}
        projected = {item['hole_id']: np.asarray(item['xy']) for item in images.projected[meta['view_id']]}
        frames[obs] = frame_type(obs, camera, reader_meta, meta['source_sha256'], delivery.digest, rgb, projected)
    return frames


def paired_mouth_observation(hole, cameras, world_holes, plane, images, reader, *, required_camera=None, blocked_regions=None):
    """Require two independent metal observations at the same calibrated mouth."""
    measurements = {}
    for frame in cameras:
        # A calibrated hole may be outside this view. It cannot witness a seat.
        if hole not in frame.holes:
            continue
        mouth = frame.holes[hole]
        x, _, z = world_holes[hole]
        raised = project({'x': x, 'y': plane + .36, 'z': z}, frame.view['camera'])
        for cap in (mouth, raised):
            if cap is None:
                continue
            seat, _ = reader.metal_seat(frame, np.asarray(cap), world_holes, images)
            if not seat or seat['localized_hole'] != hole:
                continue
            px, py = seat['native_endpoint']
            if any(left <= px <= right and upper <= py <= lower for left, upper, right, lower in
                   (blocked_regions or {}).get(frame.observation, ())):
                continue
            measurements.setdefault(frame.observation, []).append(seat)
    for a, b in combinations(cameras, 2):
        if required_camera is not None and required_camera not in (a.observation, b.observation):
            continue
        for pa in measurements.get(a.observation, ()):
            for pb in measurements.get(b.observation, ()):
                proof = reader.calibrated_seat_pair(a, pa, b, pb, world_holes, plane)
                if proof['accepted']:
                    return {'hole': hole, 'points': {a.observation: pa['native_endpoint'], b.observation: pb['native_endpoint']},
                            'calibration': proof}
    return None


def public_target(obj, known, sources, frames, *, body_marks_only=False):
    """Bind instrument entries or model-supplied body boxes, without exposing hole hypotheses."""
    ident, kind = obj['id'], obj['category']
    roles = {pin['label']: pin['external'] for pin in obj['pins'] if pin.get('external')}
    labels = [pin['label'] for pin in obj['pins']]
    anchors = []
    for obs, frame in frames.items():
        view = frame.metadata['view_id']
        if kind == 'wire' and len(roles) == 1 and len(labels) == 2:
            for entry in known.get('external_identity_evidence', []):
                point = entry.get('anchor_native')
                if (entry.get('object_id') == ident and entry.get('external') in roles.values()
                        and entry.get('view_id') == view and point and frame.contains(point)):
                    anchors.append({'observation': obs, 'point_display': frame.display(point),
                                    'external': entry['external'], 'insulation_color': entry['recorded_insulation_color']})
        elif kind == 'resistor' and len(labels) == 2 and not roles:
            centers = []
            authored = False
            for source in sources:
                if source['object'] == ident and source['view_id'] == view:
                    if body_marks_only:
                        marks = source.get('body_points_native')
                        if source.get('observation') != obs or not marks:
                            continue
                        center = np.asarray(marks[0], dtype=float)
                    else:
                        rect = np.asarray(source['rect_native'], dtype=float).reshape(2, 2)
                        center = np.asarray(source.get('point_native', rect.mean(axis=0)))
                    if frame.contains(center):
                        centers.append(center)
                        authored |= source.get('kind') != 'recovered_resistor_body'
            if centers and all(np.linalg.norm(p - centers[0]) <= .65 * frame.local_pitch(centers[0]) for p in centers):
                anchors.append({'observation': obs, 'point_display': frame.display(centers[0]),
                                'kind': 'delivered_object_body_region' if authored else 'recovered_resistor_body'})
    if not anchors:
        return None
    target = {'category': kind, 'id': ident, 'labels': labels, 'locked_roles': roles, 'public_visual_anchors': anchors}
    measured_bodies = {source['body_id'] for source in sources if source['object'] == ident
                       and source.get('binding_basis') == 'shared_measured_entry'}
    if kind == 'resistor' and len(measured_bodies) == 1:
        target['bound_body_id'] = next(iter(measured_bodies))
    return {'id': ident, 'family': 'passive' if kind == 'resistor' else 'instrument_lead', 'target': target}


def matching_shafts(contact, diagnostics, frames, seats):
    if contact['reason'] != RESISTOR_SHAFT:
        return {}
    hole = contact['hole']
    site = next((row for row in diagnostics.get('sites_with_detected_shaft', ())
                 if row['hole'] == hole and row['role'] == contact['role']), None)
    if not site:
        return {}
    corroboration = {}
    for obs in seats:
        proof = contact['observations'][obs]
        if not proof.get('oblique'):
            continue
        source_id = f'{obs}/lead/passive/{hole}'
        for match in proof.get('shaft_matches', ()):
            if (match['hole'] != hole or source_id not in match['trace_ids']
                    or match['median_rgb_sample_gap_in_pitches'] > .25
                    or match['fraction_within_quarter_pitch'] < .75):
                continue
            for trace in match['trace_ids']:
                companion = trace.split('/', 1)[0]
                if companion not in frames or frames[companion].metadata['view_id'] == frames[obs].metadata['view_id']:
                    continue
                detail = site['observations'].get(companion, {})
                path = [point for point, supported in zip(detail.get('shaft_native_path', ()),
                                                         detail.get('shaft_native_samples_supported', ()))
                        if supported and frames[companion].contains(point)]
                if len(path) >= 4:
                    corroboration[companion] = path
    return corroboration


def valid_contacts(result, frames, images, *, passive=False, marked_proof=False):
    for contact in result['contacts']:
        hole = contact.get('hole')
        if hole not in images.board:
            continue
        seats = {}
        for obs, evidence in contact.get('observations', {}).items():
            point = evidence.get('native_endpoint')
            if obs not in frames or point is None or not frames[obs].contains(point):
                continue
            frame = frames[obs]
            if images.locate(frame.metadata, frame.display(point))['hole'] == hole:
                seats[obs] = evidence
        shafts = matching_shafts(contact, result['diagnostics'], frames, seats) if passive else {}
        camera_count = len({frames[obs].metadata['view_id'] for obs in seats})
        if marked_proof:
            if contact['reason'] != RESISTOR_OCCLUDED_SEAT:
                continue
            shafts = {obs: points for obs, points in contact['proximal_shaft_native'].items()
                      if obs in frames and len(points) >= 4 and all(frames[obs].contains(point) for point in points)}
            if camera_count < 2 or len({frames[obs].metadata['view_id'] for obs in shafts}) < 2:
                continue
        if camera_count >= 2 or (seats and shafts):
            yield {**contact, 'observations': seats, 'shaft_witnesses': shafts}


def resistor_roles(contacts, old_pins, diagnostics, frames, *, retained_contact_identity=False):
    """A resistor is symmetric, but a previously recorded end must keep its role."""
    if not contacts or len({c['hole'] for c in contacts}) != len(contacts):
        return []
    accepted = {pin['label']: pin['hole'] for pin in old_pins if pin.get('hole')}
    if retained_contact_identity:
        labels = {pin['label'] for pin in old_pins}
        exact = {item['role']: role for item in contacts for role, hole in accepted.items() if item['hole'] == hole}
        if len(exact) == 1:
            detector_role, = labels - exact.keys()
            role, = labels - set(exact.values())
            exact[detector_role] = role
        if exact and len(exact) == len(set(exact.values())):
            return [{**item, 'role': exact[item['role']]} for item in contacts]
        return []
    if not accepted and all(pin.get('connection_state') != 'open' for pin in old_pins):
        return contacts
    geometry = diagnostics.get('role_geometry')
    if not accepted or not geometry or geometry['observation'] not in frames:
        return []
    frame = frames[geometry['observation']]
    center, axis = np.asarray(geometry['center_native']), np.asarray(geometry['unit_axis_native'])
    pitch = frame.local_pitch(center)
    labels = [pin['label'] for pin in old_pins]
    mapping = {}
    for role, hole in accepted.items():
        if hole not in frame.holes:
            return []
        vector = (frame.holes[hole] - center) / pitch
        along, across = float(vector @ axis), float(vector @ [-axis[1], axis[0]])
        if abs(along) < .68 or abs(across) > 1.0:
            return []
        detector_role = labels[0 if along < 0 else 1]
        if detector_role in mapping:
            return []
        mapping[detector_role] = role
    if len(mapping) == 1:
        unmatched_detector, = set(labels) - mapping.keys()
        unmatched_label, = set(labels) - set(mapping.values())
        mapping[unmatched_detector] = unmatched_label
    return [{**item, 'role': mapping[item['role']]} for item in contacts]


def terminal_jacket(path, endpoint, pitch):
    if not path:
        return []
    points = np.asarray(path, dtype=float)
    distances = np.linalg.norm(points - endpoint, axis=1) / pitch
    closest = int(distances.argmin())
    if distances[closest] > .65:
        return []
    outside = np.flatnonzero(distances > 2.4)
    left = outside[outside < closest].max(initial=-1) + 1
    right = outside[outside > closest].min(initial=len(points))
    return points[left:right].tolist()


def support_cues(results, frames, review, *, wires=()):
    support = defaultdict(dict)
    for ident, row in results.items():
        for level, strength in (('proposals', .35), ('contacts', .95)):
            certified = level == 'contacts'
            for contact in row[level]:
                role, hole = contact['role'], contact['hole']
                evidence = dict(contact['observations'])
                for obs, shaft in contact.get('shaft_witnesses', {}).items():
                    evidence.setdefault(obs, {'shaft_native_path': shaft})
                for obs, proof in evidence.items():
                    endpoint = proof.get('native_endpoint')
                    path = (proof.get('native_jacket_path') or proof.get('native_local_stem') or
                            proof.get('shaft_native_path') or proof.get('native_path') or [])
                    if obs not in frames or (endpoint is None and not path):
                        continue
                    frame = frames[obs]
                    view = frame.metadata['view_id']
                    point = np.asarray(endpoint if endpoint is not None else path[-1])
                    pitch = frame.local_pitch(point)
                    wire_terminal = certified and ident in wires and endpoint is not None
                    if wire_terminal:
                        path = terminal_jacket(proof.get('native_local_stem') or path, point, pitch)
                    points = np.vstack((point, np.asarray(path).reshape(-1, 2)))
                    lo = np.maximum(0, np.floor(points.min(axis=0) - 1.4 * pitch)).astype(int)
                    hi = np.minimum(frame.luma.shape[::-1], np.ceil(points.max(axis=0) + 1.4 * pitch)).astype(int)
                    prev = support[ident].get(view)
                    rect = [*lo.tolist(), *hi.tolist()]
                    kind = 'paired_entry' if certified else 'observed_lead'
                    value = prev if prev and prev['kind'] == kind else {
                        'kind': kind, 'strength': 0., 'rect_native': rect, 'roles': [], 'review_roles': []}
                    view_strength = strength if endpoint is not None or not certified else strength - .05
                    value['strength'] = max(value['strength'], view_strength)
                    value['rect_native'] = enclose(value['rect_native'], rect)
                    if role not in value['roles']:
                        value['roles'].append(role)
                    if certified:
                        regions = value.setdefault('role_regions_native', {})
                        regions[role] = enclose(regions.get(role, rect), rect)
                        holes = value.setdefault('role_holes', {}).setdefault(role, [])
                        if hole not in holes:
                            holes.append(hole)
                        kinds = value.setdefault('entry_kinds', {})
                        if endpoint is None:
                            kinds.setdefault(role, 'shaft_corroboration')
                        else:
                            kinds[role] = 'observed_entry'
                            value.setdefault('entry_points_native', {}).setdefault(role, endpoint)
                            if wire_terminal and len(path) >= 4 and np.linalg.norm(np.ptp(path, axis=0)) >= .30 * pitch:
                                jackets = value.setdefault('terminal_jacket_roles', [])
                                if role not in jackets:
                                    jackets.append(role)
                        if (ident, role, hole) in review and role not in value['review_roles']:
                            value['review_roles'].append(role)
                    support[ident][view] = value
    return dict(support)


def enclose(first, second):
    return [min(first[0], second[0]), min(first[1], second[1]),
            max(first[2], second[2]), max(first[3], second[3])]


def opposite_mouth_views(body, retained, frames, holes, plane, images, metal):
    """Locate a review region from two aperture measurements without assigning the lead."""
    center, axis = body['world'][[0, 2]], body['axis']
    anchor = float((holes[retained][[0, 2]] - center) @ axis)
    normal = np.array([-axis[1], axis[0]])
    locations = []
    for hole, point in sorted(holes.items()):
        delta = point[[0, 2]] - center
        distance = float(delta @ axis)
        if distance * anchor >= 0 or abs(anchor + distance) > 1.5 or abs(float(delta @ normal)) > .75:
            continue
        seats = {}
        for obs in body['centers']:
            frame = frames[obs]
            if hole in frame.holes and frame.contains(frame.holes[hole]):
                seat, _ = metal.metal_seat(frame, frame.holes[hole], holes, images)
                if seat is not None and seat['localized_hole'] == hole:
                    seats[obs] = seat
        observations = {obs for first, second in combinations(seats, 2)
                        if metal.calibrated_seat_pair(frames[first], seats[first], frames[second], seats[second],
                                                      holes, plane)['accepted'] for obs in (first, second)}
        if observations:
            locations.append({obs: seats[obs]['native_endpoint'] for obs in sorted(observations)})
    if len(locations) != 1:
        return {}
    return {frames[obs].metadata['view_id']: {
                'point_native': point,
                'rect_native': enclose(body_rect(frames[obs], body['centers'][obs]), body_rect(frames[obs], point))}
            for obs, point in locations[0].items()}


def neutral_resistor_contacts(body, frames, holes, plane, images, modules, *, complementary_seats=False):
    """Read the two sides of an observed body with no opening labels or holes."""
    anchors = [{'observation': obs, 'point_display': frames[obs].display(point)}
               for obs, point in sorted(body['centers'].items())]
    target = {'category': 'resistor', 'labels': ['p1', 'p2'], 'public_visual_anchors': anchors}
    model = modules['resistor'].find({'id': body_identifier(body), 'target': target}, frames, holes, plane, images)
    center = body['world'][[0, 2]]
    axis = body['axis'] * (1 if body['axis'][0] >= 0 else -1)
    normal = np.array([-axis[1], axis[0]])
    observations = {obs: (point, modules['trace_evidence'].body_match(frames[obs], point))
                    for obs, point in body['centers'].items()}
    fit = {'world': body['world'], 'matches': {obs: item for obs, item in observations.items() if item[1] is not None}}
    views = []
    for hole, point in sorted(holes.items()):
        offset = point[[0, 2]] - center
        distance = float(offset @ axis)
        if 1.05 <= abs(distance) <= 7 and abs(float(offset @ normal)) <= .75:
            role = 'left' if distance < 0 else 'right'
            site = modules['find_resistor']._score_site(role, hole, frames, holes, plane, fit, images)
            if site is not None:
                views.append(site)
    world_search = {'contacts': [{**site, 'observations': site['verified_observations']} for site in views
                                  if site['verified_observations']],
                    'diagnostics': {'sites_with_detected_shaft': views}}
    proof = {}
    for result in (model, world_search):
        for claim in valid_contacts(result, frames, images, passive=True):
            along = float((holes[claim['hole']][[0, 2]] - center) @ axis)
            if abs(along) < 1.05:
                continue
            role = 'left' if along < 0 else 'right'
            key = role, claim['hole']
            if key not in proof or len(claim['observations']) > len(proof[key]['observations']):
                proof[key] = {**claim, 'role': role}
    if complementary_seats:
        for site in views:
            key = site['role'], site['hole']
            if key not in proof and (claim := complementary_resistor_seat(site, frames, holes, plane, images, body, modules)):
                proof[key] = claim
    return list(proof.values())


def complementary_resistor_seat(site, frames, holes, plane, images, body, modules):
    """Combine a visible part of the descent, a second shaft, and two measured apertures."""
    hole = site['hole']
    for obs, descent in site['candidate_observations'].items():
        trace = f'{obs}/lead/passive/{hole}'
        companions = set()
        for match in site['cross_view_checks']:
            if (trace not in match['trace_ids'] or match['median_rgb_sample_gap_in_pitches'] > .25
                    or match['fraction_within_quarter_pitch'] < .75):
                continue
            companions.update(peer for item in match['trace_ids'] if (peer := item.split('/', 1)[0]) != obs
                              and frames[peer].metadata['view_id'] != frames[obs].metadata['view_id']
                              and site['observations'][peer]['shaft_support'] >= .60)
        path = np.asarray(descent['native_path'])
        if not companions or len(path) < 4:
            continue
        frame = frames[obs]
        endpoint = np.asarray(descent['native_endpoint'])
        pitch = frame.local_pitch(endpoint)
        start = modules['trace_evidence'].projected(frame.view['camera'], holes[hole] + [0, body['world'][1] - plane, 0])
        vertical = frame.holes[hole] - start
        length = float(np.linalg.norm(vertical))
        if length <= .16 * pitch or np.linalg.norm(path[-1] - path[0]) < .16 * pitch:
            continue
        positions = (path - start) @ vertical / length ** 2
        lateral = np.linalg.norm(path - (start + positions[:, None] * vertical), axis=1)
        if positions[0] < 0 or positions[-1] > 1.15 or np.any(np.diff(positions) <= 0) or max(lateral) > .24 * pitch:
            continue
        seats, pairs = modules['resistor'].seat_evidence(frames, holes, plane, images, hole, obs, endpoint)
        if not pairs:
            continue
        observations = {view: seats[view] for view in pairs[0]['observations']}
        observations[obs] = {**observations[obs], 'native_path': descent['native_path']}
        return {'hole': hole, 'role': site['role'], 'observations': observations, 'shaft_witnesses': {},
                'reason': 'ordered_shaft_descent_and_two_registered_mouths',
                'paired_seat_proof': pairs[0], 'shaft_contact_views': sorted(companions | {obs}),
                'descent_points': len(path), 'maximum_lateral_error_pitches': round(float(max(lateral) / pitch), 4)}
    return None


def same_group_resistor_pair(pins, claims, board):
    """Find a unique label assignment that preserves every recorded electrical group."""
    if (len(pins) != 2 or len(claims) != 2 or {claim['role'] for claim in claims} != {'left', 'right'}
            or len({claim['hole'] for claim in claims}) != 2 or not any(pin.get('hole') for pin in pins)):
        return None
    if any(pin.get('external') or pin['connection_state'] not in {'board_contact', 'unknown'} for pin in pins):
        return None
    if any(claim['hole'] not in board for claim in claims):
        return None
    assignments = []
    for ordering in (claims, claims[::-1]):
        matched = list(zip(pins, ordering, strict=True))
        if all(not pin.get('hole') or board.get(pin['hole']) == board[claim['hole']] for pin, claim in matched):
            exact = sum(pin.get('hole') == claim['hole'] for pin, claim in matched)
            assignments.append((exact, {pin['label']: claim for pin, claim in matched}))
    assignments.sort(key=lambda item: -item[0])
    if not assignments or len(assignments) > 1 and assignments[0][0] == assignments[1][0]:
        return None
    return assignments[0][1]


def _black_wire_results(records, frames, holes, plane, images, modules):
    track = modules['neutral_tracks'].track
    paths = {record['id']: track(record, frames, holes, plane,
                                competitors=tuple(other for other in records if other is not record)) for record in records}
    previous = modules['rail_seats'].verify_group(records, frames, holes, plane, images, paths)
    joint = modules['crossing_tracks'].verify_shared_crossing(records, frames, holes, plane, images, paths) or previous
    ownership = modules['global_strokes'].verify_global_ownership(records, frames, holes, plane, images, paths, joint)
    return ownership if ownership is not None else joint


def _single_black_wire_alternative(records, outcomes, objects, frames, holes, plane, images, modules):
    """Try the independent jacket matcher for a single unresolved, publicly anchored lead."""
    if len(records) != 1:
        return None
    record, = records
    ident = record['id']
    public_black = {entry.get('object_id') for entry in images.known.get('external_identity_evidence', [])
                    if entry.get('recorded_insulation_color') == 'black'}
    previous = outcomes[ident]
    if public_black != {ident} or previous['contacts'] or previous['diagnostics'].get('reason') != 'no_paired_anchored_contact_support':
        return None
    board_pin, = (pin for pin in objects[ident]['pins'] if not pin.get('external'))
    if board_pin.get('hole') or board_pin.get('connection_state', 'unknown') != 'unknown':
        return None
    alternative = modules['find_wires'].find(record, frames, holes, plane, images)
    checked = list(valid_contacts(alternative, frames, images))
    receipt = {'object_id': ident, 'reason': alternative['diagnostics']['reason'], 'observed_images': list(frames),
               'source_routes': len(alternative['diagnostics'].get('route_checks', ())),
               'status': 'insufficient_independent_evidence'}
    if len(checked) != 1:
        return receipt
    claim, = checked
    rivals = [row for row in previous['proposals'] if row['hole'] != claim['hole']]
    corroborated_rivals = {row['hole'] for row in rivals if len(row['observations']) > 1}
    if corroborated_rivals:
        return {**receipt, 'status': 'withheld_competing_aperture', 'candidate': claim['hole'],
                'competing_apertures': sorted(corroborated_rivals)}
    # Keep isolated earlier metal detections in the audit. They cannot
    # overturn two geometrically agreeing seats on a matched jacket.
    outcomes[ident] = {**alternative, 'contacts': [claim]}
    return {**receipt, 'status': 'independently_corroborated', 'candidate': claim['hole'],
            'observations': list(claim['observations']), 'one_view_apertures': sorted({row['hole'] for row in rivals})}


def review_instrument_views(records, frames, measure, checked_contacts, incompatible):
    """Test two registered views before asking the wire verifier to use a third."""
    entries = {row['id']: {anchor['observation'] for anchor in row['target']['public_visual_anchors']}
               for row in records}
    source = max(frames, key=lambda view: sum(view in observations for observations in entries.values()))
    partner = max((view for view in frames if view != source),
                  key=lambda view: sum(source not in views and view in views for views in entries.values()))
    initial = {view: frames[view] for view in frames if view in (source, partner)}
    initial_names = set(initial)
    missing = sorted(ident for ident, views in entries.items() if not initial_names.intersection(views))
    status = {'initial_images': list(initial), 'initial_missing_entries': missing}
    if not missing:
        restricted = [{**row, 'target': {**row['target'], 'public_visual_anchors': [
            anchor for anchor in row['target']['public_visual_anchors'] if anchor['observation'] in initial]}}
            for row in records]
        pair = measure(restricted, initial)
        physical = {ident: list(checked_contacts(result, initial)) for ident, result in pair.items()}
        partial = {ident: claims[0] for ident, claims in physical.items() if len(claims) == 1}
        conflicts = sorted(ident for ident, claim in partial.items() if incompatible(ident, claim))
        distinct = len({claim['hole'] for claim in partial.values()}) == len(partial)
        status.update(initial_contacts={ident: claim['hole'] for ident, claim in partial.items()},
                      initial_conflicts=conflicts, initial_contacts_distinct=distinct)
        if partial.keys() == entries.keys() and distinct and not conflicts:
            return pair, {**status, 'reviewed_images': list(initial), 'reason': 'all_instrument_ends_confirmed_in_two_views'}
    # No provisional pair claim reaches the scene. A newly seen entrance can
    # change the ownership of the same trace or explain an apparent crossing.
    reason = 'additional_entry_required' if missing else 'contact_or_ownership_unresolved_in_two_views'
    return measure(records, frames), {**status, 'reviewed_images': list(frames), 'reason': reason}


def infer_contacts(scene, sources, images, deliveries, *, discover_resistor_sources=False, bind_resistors_by_contact=False,
                   adaptive_instrument_views=False, verify_marked_resistors=False):
    """Propose independently measured contacts. The caller decides which edits to apply."""
    if len({item.frame['view_id'] for item in deliveries}) < 2:
        return [], {}, {'status': 'not_enough_delivered_views'}
    modules, source_hashes = readers()
    frames = observed_frames(images, deliveries, modules['trace_evidence'].Frame)
    if len(frames) < 2:
        return [], {}, {'status': 'not_enough_delivered_originals'}
    holes = {hole['hole_id']: np.asarray([hole['center'][axis] for axis in ('x', 'y', 'z')]) for hole in images.holes}
    plane = float(np.median([point[1] for point in holes.values()]))
    discovered, bodies, regions = ([], [], [])
    neutral, measured_bodies = {}, {}

    def read_resistor_contacts(body):
        key = body_identifier(body)
        neutral[key] = neutral_resistor_contacts(body, frames, holes, plane, images, modules)
        measured_bodies[key] = body
        return neutral[key]

    if discover_resistor_sources:
        read_contacts = read_resistor_contacts if bind_resistors_by_contact else None
        discovered, bodies, regions = recover_resistor_sources(scene, sources, frames, holes, plane,
                                                               modules['trace_evidence'], read_contacts=read_contacts)
    candidates_sources = [source for source in sources if source.get('kind') != 'legacy_body_region'] + discovered
    records = [record for obj in scene['instances']
               if (record := public_target(obj, images.known, candidates_sources, frames))]
    black = [record for record in records if record['family'] == 'instrument_lead'
             and all(anchor['insulation_color'] == 'black' for anchor in record['target']['public_visual_anchors'])]
    objects = {obj['id']: obj for obj in scene['instances']}
    occupied = defaultdict(set)
    for obj in objects.values():
        for pin in obj['pins']:
            if pin.get('hole'):
                occupied[pin['hole']].add((obj['id'], pin['label']))
    results = {}
    instrument_review = None
    black_alternative = None
    if black:
        def measure(group, viewed):
            return _black_wire_results(group, viewed, holes, plane, images, modules)

        if adaptive_instrument_views and len(frames) > 2:
            def incompatible(ident, claim):
                role, hole = claim['role'], claim['hole']
                pin = next(pin for pin in objects[ident]['pins'] if pin['label'] == role)
                return bool((pin.get('hole') and pin['hole'] != hole) or
                            pin.get('connection_state', 'unknown') not in {'unknown', 'board_contact'} or
                            occupied[hole] - {(ident, role)})

            results, instrument_review = review_instrument_views(
                black, frames, measure, lambda result, viewed: valid_contacts(result, viewed, images), incompatible)
        else:
            results = measure(black, frames)
        black_alternative = _single_black_wire_alternative(black, results, objects, frames, holes, plane, images, modules)
    binding = {entry['object_id']: entry for entry in bodies}
    resistor_pairs = []
    for record in records:
        ident = record['id']
        if ident in results:
            continue
        link = binding.get(ident, {})
        basis = link.get('binding_basis')
        if basis in {'shared_measured_entry', 'body_confirmed_in_opening_regions'}:
            contacts = neutral.get(link['body_id'], [])
            roles = link['role_map']
            if basis == 'body_confirmed_in_opening_regions' and not roles and link['body_id'] in measured_bodies:
                # A claimed pin outside the measured axis cannot label just one contact.
                # A full pair may instead preserve its recorded electrical group.
                contacts = neutral_resistor_contacts(measured_bodies[link['body_id']], frames, holes, plane, images,
                                                      modules, complementary_seats=True)
                pins = objects[ident]['pins']
                if pair := same_group_resistor_pair(pins, contacts, images.board):
                    resistor_pairs.append({'object_id': ident, 'body_id': link['body_id'], 'contacts': pair,
                                           'before': {pin['label']: pin.get('hole') for pin in pins}})
            results[ident] = {'contacts': [], 'proposals': [], 'diagnostics': {'reason': basis},
                              'bound_contacts': [{**item, 'role': roles[item['role']]} for item in contacts if item['role'] in roles]}
        else:
            module = 'resistor' if record['family'] == 'passive' else 'find_wires'
            results[ident] = modules[module].find(record, frames, holes, plane, images)

    eligible = []
    traces = []
    certified = defaultdict(list)
    review_roles = set()
    marked_proofs = {}
    recovered = {record['id'] for record in records if all(anchor.get('kind') == 'recovered_resistor_body'
                 for anchor in record['target']['public_visual_anchors'])}
    measured = {record['id'] for record in records if record['target'].get('bound_body_id')}
    for ident, result in results.items():
        obj = objects[ident]
        pins = {pin['label']: pin for pin in obj['pins']}
        passive = obj['category'] == 'resistor'
        candidates = result.get('bound_contacts')
        if candidates is None:
            candidates = list(valid_contacts(result, frames, images, passive=passive))
            if passive:
                candidates = resistor_roles(candidates, obj['pins'], result['diagnostics'], frames,
                                            retained_contact_identity=ident in measured)
        if verify_marked_resistors and passive and not candidates and any(pin.get('hole') for pin in obj['pins']):
            marked = public_target(obj, images.known, sources, frames, body_marks_only=True)
            if marked and len(marked['target']['public_visual_anchors']) >= 2:
                marked_result = modules['resistor'].find(marked, frames, holes, plane, images)
                marked_contacts = list(valid_contacts(marked_result, frames, images, marked_proof=True))
                bound = resistor_roles(marked_contacts, obj['pins'], marked_result['diagnostics'], frames)
                candidates = [item for item in bound if pins[item['role']].get('hole')]
                if candidates:
                    marked_proofs[ident] = {item['role']: {'hole': item['hole'], 'check': item['proof'],
                                                          'observations': item['observations']}
                                           for item in candidates}
        if ident in recovered:
            retained = [item for item in candidates if pins[item['role']].get('hole') == item['hole']
                        and occupied[item['hole']] == {(ident, item['role'])}]
            if ident in binding:
                binding[ident]['status'] = 'retained_contact_confirmed' if retained else 'proposed_link_without_confirmed_contact'
                binding[ident]['confirmed_old_roles'] = [item['role'] for item in retained]
            if not retained:
                result['proposals'] = [*result['proposals'], *candidates]
                candidates = []
        for item in candidates:
            mechanism = result['diagnostics'].get('reason')
            if mechanism in PAIR_REASONS:
                item = {**item, 'reason': mechanism}
            pin = pins[item['role']]
            owners = occupied[item['hole']]
            unknown = pin.get('connection_state', 'unknown') == 'unknown' and not pin.get('hole') and not pin.get('external')
            usable = unknown and not owners
            match = pin.get('hole') == item['hole'] and owners == {(ident, item['role'])}
            conflict = bool(pin.get('hole') and pin['hole'] != item['hole'])
            if conflict:
                review_roles.add((ident, item['role'], item['hole']))
            certified[ident].append(item)
            traces.append({'object_id': ident, 'role': item['role'], 'hole': item['hole'], 'reason': item['reason'],
                           'recorded_hole': pin.get('hole'), 'observations': {obs: evidence['native_endpoint']
                               for obs, evidence in item['observations'].items() if evidence.get('native_endpoint') is not None},
                           'resistor_shaft_witnesses': item['shaft_witnesses'],
                           'status': 'supported_same' if match else 'eligible' if usable else
                           'review_recorded_hole' if conflict else 'withheld_existing_or_occupied'})
            if usable:
                eligible.append((ident, item))
    by_hole = defaultdict(list)
    for ident, item in eligible:
        by_hole[item['hole']].append((ident, item))
    by_role = defaultdict(list)
    for ident, item in eligible:
        by_role[ident, item['role']].append(item)
    valid = [(ident, item) for ident, item in eligible if len(by_hole[item['hole']]) == len(by_role[ident, item['role']]) == 1]
    paired = [(row['object_id'], row['role']) for row in traces if row['reason'] in PAIR_REASONS
              and row['status'] != 'supported_same']
    valid_keys = {(ident, item['role']) for ident, item in valid}
    if paired and not set(paired) <= valid_keys:
        valid = [(ident, item) for ident, item in valid if item['reason'] not in PAIR_REASONS]
    eligible_keys = {(ident, item['role'], item['hole']) for ident, item in valid}
    for row in traces:
        if row['status'] == 'eligible' and (row['object_id'], row['role'], row['hole']) not in eligible_keys:
            row['status'] = 'withheld_ambiguous_assignment'
    edits = [{'op': 'set_contact', 'object_id': ident, 'label': item['role'],
              'position': {'type': 'hole', 'hole_id': item['hole']}} for ident, item in valid]
    verified_results = {ident: {**value, 'contacts': certified[ident]} for ident, value in results.items()}
    joint_ids = sorted({ident for ident, item in valid if item['reason'] in PAIR_REASONS})
    audit = {'status': 'evaluated', 'reader_sha256': source_hashes,
        'observed_images': list(frames), 'target_count': len(records), 'contacts': traces,
        'joint_object_ids': joint_ids,
        'target_outcomes': {ident: row['diagnostics'].get('reason') for ident, row in results.items()}}
    if marked_proofs:
        audit['marked_resistor_proofs'] = marked_proofs
    if instrument_review is not None:
        audit['instrument_view_review'] = instrument_review
    if black_alternative is not None:
        audit['single_black_wire_alternative'] = black_alternative
    if resistor_pairs:
        audit['region_resistor_pairs'] = resistor_pairs
    if discover_resistor_sources:
        linked = {item['object_id'] for item in bodies if item['status'] in
                  {'retained_contact_confirmed', 'body_confirmed_in_opening_regions'}}
        audit.update(resistor_source_discovery=bodies, resistor_source_proposals=discovered,
                     resistor_body_sources=[source for source in discovered if source['object'] in linked],
                     unbound_resistor_bodies=[region for region in regions if region['tentative_object_id'] not in linked])
    if bind_resistors_by_contact:
        measured_regions = [{'body_id': region['body_id'], 'view_ids': sorted(region['views']),
                             'measured_contacts': region['measured_contacts']} for region in regions]
        pending = []
        for region in regions:
            ident = region['tentative_object_id']
            link = binding.get(ident, {})
            if link.get('status') == 'body_confirmed_in_opening_regions':
                prior_pins = objects[ident]['pins']
                if not link['role_map'] or any(not pin.get('hole') for pin in prior_pins):
                    pending.append(named_resistor_region(region, ident, prior_pins, frames))
                continue
            if len(region['measured_contacts']) != 1 or link.get('status') != 'retained_contact_confirmed' \
                    or link.get('binding_basis') != 'shared_measured_entry':
                continue
            retained, = region['measured_contacts']
            opposite = 'right' if retained['neutral_role'] == 'left' else 'left'
            views = opposite_mouth_views(measured_bodies[region['body_id']], retained['hole'],
                                         frames, holes, plane, images, modules['find_wires'])
            pending.append({**region, 'object_id': ident, 'missing_role': link['role_map'][opposite],
                            'unassigned_mouth_views': views})
        audit['resistor_contact_reviews'] = pending
        audit['contact_first_resistor_identity'] = {
            'observed_bodies': measured_regions,
            'matches': [entry for entry in bodies if entry.get('binding_basis') == 'shared_measured_entry'],
            'rejected': [{'object_id': entry['object_id'], 'reason': entry['status']} for entry in bodies
                         if entry.get('binding_basis') != 'shared_measured_entry']}
    wires = {ident for ident, obj in objects.items() if obj['category'] == 'wire'}
    return edits, support_cues(verified_results, frames, review_roles, wires=wires), audit


def named_resistor_region(region, ident, pins, frames):
    """Keep the confirmed body and the approach to its candidate apertures in the crop."""
    measured = {claim['hole'] for claim in region['measured_contacts']}
    relevant = measured | {pin['hole'] for pin in pins if pin.get('hole')}
    entry_views = {frames[obs].metadata['view_id'] for claim in region['measured_contacts'] for obs in claim['observations']}
    views = {}
    for frame in frames.values():
        view = frame.metadata['view_id']
        if view not in region['views']:
            continue
        shape = region['views'][view]
        left, top, right, bottom = shape['rect_native']
        points = [frame.holes[hole] for hole in sorted(relevant) if hole in frame.holes]
        if points:
            padding = .75 * frame.local_pitch(shape['point_native'])
            low = np.floor(np.min(points, axis=0) - padding).astype(int)
            high = np.ceil(np.max(points, axis=0) + padding).astype(int)
            left, top = max(0, min(left, low[0])), max(0, min(top, low[1]))
            width, height = frame.luma.shape[::-1]
            right, bottom = min(width, max(right, high[0])), min(height, max(bottom, high[1]))
        views[view] = {**shape, 'rect_native': list(map(int, (left, top, right, bottom)))}
    return {**region, 'object_id': ident, 'views': views, 'entry_views': sorted(entry_views),
            'bound_contact_roles': [pin['label'] for pin in pins if pin['connection_state'] in {'unknown', 'board_contact'}]}
