"""Attach physically verified jumper pairs to native inventory marks."""

from collections import defaultdict
from math import dist
import re

import numpy as np

from .compiler import prepare_unoriented_scene
from .state import INPUT_ERRORS, indexed_entries
from .visual_prompting import extract_wire_colors


ALLOWED_COLORS = {'red', 'orange', 'yellow', 'green', 'blue', 'cyan', 'violet', 'black'}


def body_mark_support(frame, trace, points):
    """Require distinct marks along a measured jacket, independent of its proposed holes."""
    path = np.asarray(trace, dtype=float)
    samples = np.asarray([point for point in points if frame.contains(point)], dtype=float)
    if len(path) < 2 or len(samples) < 2:
        return []
    line = path[1:] - path[:-1]
    lengths = np.linalg.norm(line, axis=1)
    deltas = samples[:, None] - path[:-1]
    position = np.clip((deltas * line).sum(axis=2) / np.maximum(lengths ** 2, 1.e-9), 0., 1.)
    distances = np.linalg.norm(deltas - position[:, :, None] * line, axis=2)
    nearest = distances.argmin(axis=1)
    pitch = frame.local_pitch(samples.mean(axis=0))
    supported = distances[np.arange(len(samples)), nearest] <= .50 * pitch
    if np.count_nonzero(supported) < 2:
        return []
    along = np.r_[0., lengths.cumsum()][nearest] + position[np.arange(len(samples)), nearest] * lengths[nearest]
    return samples[supported].tolist() if np.ptp(along[supported]) >= .60 * pitch else []


def associate_inventory(inventory, menus, frames):
    """Require a mutually unique match even when a rival track lacks confirmed contacts."""
    choices, claimants = defaultdict(dict), defaultdict(set)
    for obj in inventory:
        colors = extract_wire_colors(obj['description'], allowed=ALLOWED_COLORS)
        marks = defaultdict(list)
        for anchor in obj['anchors']:
            marks[anchor['view']].append(anchor['body_points'])
        for menu in menus:
            witnesses = {}
            for track in menu['witnesses']:
                view = track['view_id']
                if view not in marks or view not in frames or (colors and track['color_family'] not in colors):
                    continue
                for points in marks[view]:
                    supported = body_mark_support(frames[view], track['trace_samples_native'], points)
                    if supported:
                        witnesses.setdefault(view, []).extend(supported)
            if witnesses:
                choices[obj['id']][menu['id']] = witnesses
                claimants[menu['id']].add(obj['id'])
    matches = {}
    for obj in inventory:
        ident = obj['id']
        options = choices[ident]
        if len(options) == 1:
            menu, = options
            if claimants[menu] == {ident}:
                matches[ident] = {'track_id': menu, 'native_body_marks': options[menu]}
    return matches, {obj['id']: sorted(choices[obj['id']]) for obj in inventory}


def inventory_from_sources(scene, sources):
    anchors = defaultdict(list)
    for source in sources:
        if source.get('body_points_native'):
            anchors[source['object']].append({'view': source['view_id'], 'body_points': source['body_points_native']})
    return [{'id': obj['id'], 'description': ' '.join(obj[key] for key in ('description', 'notes')
             if isinstance(obj.get(key), str)), 'anchors': anchors[obj['id']]}
            for obj in scene['instances'] if obj['id'] in anchors and obj['category'] == 'wire'
            and {pin['label'] for pin in obj['pins']} == {'1', '2'}
            and all(not pin.get('external') and pin.get('connection_state', 'unknown') in {'board_contact', 'unknown'}
                    for pin in obj['pins'])]


def pending_jumper_names(scene, sources):
    already_marked = {source['object'] for source in sources if source.get('body_points_native')}
    names = defaultdict(list)
    for obj in scene['instances']:
        ident = obj['id']
        if (ident in already_marked or obj['category'] != 'wire' or {pin['label'] for pin in obj['pins']} != {'1', '2'}
                or any(pin.get('hole') or pin.get('external') or pin.get('connection_state', 'unknown') != 'unknown'
                       for pin in obj['pins'])):
            continue
        text = ' '.join(str(obj.get(key) or '') for key in ('id', 'description', 'notes'))
        colors = extract_wire_colors(text, allowed=ALLOWED_COLORS)
        if len(colors) == 1:
            color, = colors
            names[color].append(ident)
    return names


def jumper_identity_routes(names, scene, frames, menus, traces, board, history, crop):
    """List views showing verified physical jumpers whose inventory name is unresolved."""
    occupied = {pin['hole'] for obj in scene['instances'] for pin in obj['pins'] if pin.get('hole')}
    looked = {action.get('track_id') for action in history}
    candidates = []
    for menu in menus:
        ident = menu['id']
        trace = traces[ident]
        pair = trace['disjoint_pair']
        related = names.get(trace.get('color'), [])
        if ident in looked or not pair or not related or set(pair) & occupied or board[pair[0]] == board[pair[1]]:
            continue
        for witness in menu['witnesses']:
            view = witness['view_id']
            if view not in frames or witness['color_family'] != trace['color']:
                continue
            obs = frames[view].observation
            endpoint_points = [proof['points'][obs] for end in trace['ends'] if end['status'] == 'verified'
                               for proof in end['evidence'] if obs in proof['points']]
            visible_ends = sum(any(obs in proof['points'] for proof in end['evidence']) for end in trace['ends'])
            rect = crop(view, [*witness['trace_samples_native'], *endpoint_points])
            if not rect or not visible_ends:
                continue
            score = (visible_ends, witness['component_tube_fraction'], -(rect[2] - rect[0]) * (rect[3] - rect[1]))
            action = {'view': view, 'rect': rect, 'track_id': ident,
                      'question': (f'Identify this {trace["color"]} board jumper from its own visible insulation. '
                                   'Choose its original inventory name only if the wire can be distinguished. '
                                   'Return body_sources with at least two separate points on its insulation in this crop. '
                                   'Leave the identity unresolved if competing wires cannot be distinguished. Return no contact edits.')}
            candidates.append((score, {'route': 'jumper_identity', 'action': action, 'inventory_candidates': sorted(related),
                                       'target_roles': [], 'requires_shared_fallback': False,
                                       'reason': 'two_measured_jumper_contacts_identity_unresolved',
                                       'visible_verified_ends': visible_ends,
                                       'score_components': {
                                           'component_tube_fraction': round(float(witness['component_tube_fraction']), 4),
                                           'native_crop_pixels': (rect[2] - rect[0]) * (rect[3] - rect[1]),
                                       }}))
    return [route for _, route in sorted(candidates, key=lambda item: item[0], reverse=True)]


def choose_jumper_identity(*args, **kwargs):
    return next(iter(jumper_identity_routes(*args, **kwargs)), None)


def measured_end_points(trace, hole, frames, registered):
    return [(obs, xy) for end in trace['ends'] if end.get('hole') == hole and end['status'] == 'verified'
            for proof in end['evidence'] if proof['hole'] == hole for obs, xy in proof['points'].items()
            if obs in frames and obs in registered]


def project_unassigned_jumpers(scene, sources, traces, frames, registered, images):
    """Project verified conductors without assigning them to an unresolved inventory name."""
    board = images.board
    eligible_names = pending_jumper_names(scene, sources)
    prepared, _ = prepare_unoriented_scene(scene, board)
    occupied = {pin['hole'] for obj in prepared['instances'] for pin in obj['pins'] if pin.get('hole')}
    by_color, claimants = defaultdict(list), defaultdict(set)
    for trace in traces.values():
        pair = trace['disjoint_pair']
        if (not pair or len(set(pair)) != 2 or any(hole not in board for hole in pair) or set(pair) & occupied
                or board[pair[0]] == board[pair[1]] or not eligible_names.get(trace.get('color'))):
            continue
        shaft_views = [set(end.get('whole_jacket_caps', {})) for end in trace['ends'] if end['status'] == 'verified']
        if len(shaft_views) != 2:
            continue
        companion = (shaft_views[0] & shaft_views[1] & registered.keys()) - {trace.get('source')}
        if not companion:
            continue
        evidence = {}
        for hole in pair:
            points = measured_end_points(trace, hole, frames, registered)
            evidence[hole] = [{'observation': obs, 'point_native': xy} for obs, xy in points
                              if images.locate(registered[obs], frames[obs].display(xy))['hole'] == hole]
        if not all(evidence.values()):
            continue
        for hole in pair:
            claimants[hole].add(trace['id'])
        by_color[trace['color']].append({'track': trace['id'], 'color': trace['color'], 'pair': pair,
                                       'observations': evidence, 'whole_jacket_companions': sorted(companion)})

    entries, wires = [], []
    used_ids = {obj['id'] for obj in scene['instances']}
    for color, found in sorted(by_color.items()):
        if len(found) > len(eligible_names[color]):
            continue
        for item in found:
            if any(len(claimants[hole]) != 1 for hole in item['pair']):
                continue
            ident = f'physical_jumper_{item["track"]}'
            while ident in used_ids:
                ident += '_'
            used_ids.add(ident)
            entries.append({**item, 'overlay_id': ident, 'inventory_candidates': sorted(eligible_names[color])})
            wires.append({'id': ident, 'category': 'wire', 'pins': [
                {'label': str(index), 'hole': hole, 'external': None, 'connection_state': 'board_contact'}
                for index, hole in enumerate(item['pair'], 1)]})
    return {**scene, 'instances': [*scene['instances'], *wires]}, entries


def jumper_role_holes(ident, trace, frames, sources):
    """Resolve named roles against the two ends of this particular measured jacket."""
    marks = [source for source in sources if source['object'] == ident and source.get('lead_points_native')]
    if not marks:
        return {}
    options = defaultdict(set)
    requested = set()
    ends = trace['ends']
    for source in marks:
        frame = next((item for item in frames.values() if item.metadata['view_id'] == source['view_id']), None)
        for role, point in source['lead_points_native'].items():
            if role not in {'1', '2'}:
                continue
            requested.add(role)
            if frame is None:
                continue
            caps = [end['caps'].get(frame.observation) for end in ends]
            if not all(cap is not None for cap in caps):
                continue
            pitch = frame.local_pitch(point)
            distances = sorted((dist(point, cap), end['hole']) for cap, end in zip(caps, ends))
            (nearest, hole), (other, _) = distances
            if nearest <= 1.5 * pitch and other - nearest >= .45 * pitch:
                options[role].add(hole)
    if any(len(options[role]) != 1 for role in requested):
        return None
    labeled = {role: next(iter(options[role])) for role in requested}
    return labeled if len(set(labeled.values())) == len(labeled) else None


def apply_certified_jumper(state, ident, trace, frames, *, sources=()):
    """Use calibrated evidence and commit the complete edit atomically."""
    pair = trace.get('disjoint_pair') or []
    obj = next((item for item in state.current['instances'] if item['id'] == ident), {})
    pins = {pin['label']: pin for pin in obj.get('pins', [])}
    if len(pair) != 2 or len(set(pair)) != 2 or obj.get('category') != 'wire' or set(pins) != {'1', '2'}:
        return {'status': 'withheld', 'reason': 'requires_one_complete_jumper_pair'}
    if any(pin.get('external') or pin.get('connection_state', 'unknown') not in {'board_contact', 'unknown'}
           for pin in pins.values()):
        return {'status': 'withheld', 'reason': 'not_two_board_roles'}
    retained = {role: pin['hole'] for role, pin in pins.items() if pin.get('hole')}
    if len(retained.values()) != len(set(retained.values())) or not set(retained.values()) <= set(pair):
        return {'status': 'withheld', 'reason': 'would_change_an_existing_contact'}
    labels = jumper_role_holes(ident, trace, frames, sources)
    if labels is None or any(role in retained and retained[role] != hole for role, hole in labels.items()):
        return {'status': 'withheld', 'reason': 'jumper_lead_marks_do_not_resolve_the_same_two_ends'}
    assigned = {**retained, **labels}
    if len(set(assigned.values())) != len(assigned):
        return {'status': 'withheld', 'reason': 'jumper_roles_compete_for_one_end'}
    remaining = sorted(set(pair) - set(assigned.values()))
    positions = {**assigned, **dict(zip(sorted(set(pins) - assigned.keys()), remaining))}
    evidence, edits = [], []
    for role, hole in positions.items():
        if role in retained:
            continue
        points = measured_end_points(trace, hole, frames, state.frames)
        if not points:
            return {'status': 'withheld', 'reason': 'contact_lacks_a_delivered_measurement'}
        observation, point = points[0]
        evidence.append({'object_id': ident, 'pin': role, 'status': 'supported',
                         'image_id': observation, 'entry_px': frames[observation].display(point)})
        edits.append({'op': 'set_contact', 'object_id': ident, 'label': role,
                      'position': {'type': 'hole', 'hole_id': hole}})
    if not edits:
        return {'status': 'unchanged', 'positions': positions}
    group = state.prepare(edits, indexed_entries({'observations': evidence}), set(frames) & state.frames.keys())
    errors = [error for item in group for error in item.errors]
    if not errors and any(item.value.get('hole') != positions[item.label] for item in group):
        errors.append('entry measurement differs from the verified physical pair')
    status = 'withheld'
    if not errors:
        try:
            status = state.apply(group)
        except INPUT_ERRORS as error:
            errors.append(str(error))
    return {**state.revision_receipt(group, status, errors), 'positions': positions, 'entry_observations': evidence}
