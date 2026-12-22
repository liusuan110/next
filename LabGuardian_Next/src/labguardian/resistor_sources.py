"""Find cross-view resistor bodies before attempting to bind an opening object."""

from collections import defaultdict

import numpy as np
from scipy import ndimage


def shaped_seeds(frame, pitch):
    """Propose compact banded bodies in the calibrated terminal region."""
    terminal_points = np.array([xy for name, xy in frame.holes.items() if name[0] in 'abcdefghij' and name[1:].isdigit()])
    if not len(terminal_points):
        return []
    left, top = np.maximum(0, np.floor(terminal_points.min(axis=0) - pitch)).astype(int)
    right, bottom = np.minimum(frame.luma.shape[::-1], np.ceil(terminal_points.max(axis=0) + pitch)).astype(int)
    rgb = frame.rgb[top:bottom, left:right]
    red, green, blue = np.moveaxis(rgb, -1, 0)
    warm = (red - blue > .105) & (red - green > .035) & (red - green < .22) & (green - blue > .016) & (green > .24)
    points = []
    gaps = sorted({max(5, 2 * round(scale * pitch) + 1) for scale in (.08, .16)})
    for gap in gaps:
        support = ndimage.binary_closing(warm, structure=np.ones((3, gap)))
        support = ndimage.binary_opening(support, iterations=max(1, round(.045 * pitch)))
        for center in banded_components(frame, support, [left, top], pitch):
            if all(np.linalg.norm(center - previous) > .38 * pitch for previous in points):
                points.append(center)
    return points


def banded_components(frame, support, offset, pitch):
    labels, _ = ndimage.label(support, structure=np.ones((3, 3)))
    for label, region in enumerate(ndimage.find_objects(labels), 1):
        ys, xs = region
        width, height = xs.stop - xs.start, ys.stop - ys.start
        if not (1.20 * pitch <= max(width, height) <= 3.4 * pitch and min(width, height) >= .30 * pitch):
            continue
        y, x = np.nonzero(labels[region] == label)
        if len(x) < .42 * pitch ** 2:
            continue
        pixels = np.column_stack((xs.start + x, ys.start + y)) + offset
        center = pixels.mean(axis=0)
        values, axes = np.linalg.eigh(np.cov(pixels.T))
        long, short = (np.ptp((pixels - center) @ axis) for axis in (axes[:, 1], axes[:, 0]))
        if not (abs(axes[0, 1]) >= .65 and values[1] >= 2.5 * max(values[0], 1) and .36 * pitch <= short <= 1.24 * pitch):
            continue
        if banded(frame, center, axes[:, 1], long / 2, pitch):
            yield center


def banded(frame, center, axis, half_length, pitch):
    along = np.linspace(-.94, .94, 27) * half_length
    normal = np.array([-axis[1], axis[0]])
    strips = [frame.sample(center + along[:, None] * axis + offset * pitch * normal) for offset in (-.13, 0, .13)]
    rgb = np.median(strips, axis=0)
    red, green, blue = rgb.T
    beige = (red - blue > .095) & (red - green > .025) & (red - green < .23) & (green > .25)
    if int(beige[:9].sum()) < 3 or int(beige[-9:].sum()) < 3:
        return False
    luma = rgb.mean(axis=1)
    dark = luma < np.median(luma[beige]) - .17
    colored_band = (red - green > .18) & (red - blue > .15) & (red > .45)
    return int((dark | colored_band)[5:-5].sum()) >= 2


def match_body(frames, probe, observation, point, plane):
    """Keep bodies with a reciprocal RGB match and consistent physical direction."""
    first = frames[observation]
    forward = probe.passive_body(first, point, frames, plane)
    if not forward or forward['world'] is None:
        return None
    center = forward['world']
    ref = forward['matches'][observation][1]
    directions = {}
    centers = {}
    for obs, (projected, shape) in forward['matches'].items():
        frame = frames[obs]
        if shape['elongation'] < 1.5 or not frame.contains(shape['centroid']):
            continue
        if obs != observation:
            back = probe.passive_body(frame, shape['centroid'], frames, plane)
            if not back or back['world'] is None or observation not in back['matches']:
                continue
            back_point, _ = back['matches'][observation]
            if (np.linalg.norm(back['world'] - center) > .50
                    or np.linalg.norm(back_point - ref['centroid']) > .42 * ref['pitch']
                    or np.linalg.norm(projected - shape['centroid']) > .44 * shape['pitch']):
                continue
        middle = shape['centroid']
        ends = [probe.ray_at_height(frame, middle + sign * shape['axis'] * .5 * shape['pitch'], center[1])[[0, 2]]
                for sign in (-1, 1)]
        direction = ends[1] - ends[0]
        norm = np.linalg.norm(direction)
        if norm > 0:
            directions[obs] = direction / norm
            centers[obs] = middle
    if observation not in directions:
        return None
    axis = directions[observation]
    witnesses = {obs: point for obs, point in centers.items() if abs(float(directions[obs] @ axis)) >= .86}
    if len({frames[obs].metadata['view_id'] for obs in witnesses}) < 2:
        return None
    return {'world': center, 'axis': axis, 'centers': witnesses, 'shape_observations': [observation]}


def body_rect(frame, point):
    margin = frame.local_pitch(point) * np.array([1.75, 1.30])
    x, y = np.maximum(0, np.floor(point - margin)).astype(int)
    right, bottom = np.minimum(frame.luma.shape[::-1], np.ceil(point + margin)).astype(int)
    return [int(x), int(y), int(right), int(bottom)]


def collect_bodies(frames, probe, plane):
    bodies = []
    for obs, frame in frames.items():
        # The narrow row spacing in an oblique image does not set the apparent length of the horizontal body.
        distances = []
        for name, point in frame.holes.items():
            if name[0] in 'abcdefghij' and name[1:].isdigit():
                successor = frame.holes.get(f'{name[0]}{int(name[1:]) + 1}')
                if successor is not None:
                    distances.append(np.linalg.norm(successor - point))
        if not distances:
            continue
        pitch = float(np.median(distances))
        for point in shaped_seeds(frame, pitch):
            match = match_body(frames, probe, obs, point, plane)
            if match is not None:
                bodies.append(match)
    ranked = sorted(bodies, key=lambda item: (-len(item['centers']), *item['world']))
    unique = []
    for item in ranked:
        saved = next((near for near in unique if np.linalg.norm(item['world'][[0, 2]] - near['world'][[0, 2]]) < 1.0), None)
        if saved is not None:
            if abs(float(saved['axis'] @ item['axis'])) >= .86:
                for obs in item['shape_observations']:
                    if obs in saved['centers'] and obs not in saved['shape_observations']:
                        saved['shape_observations'].append(obs)
            continue
        unique.append(item)
    return unique


def compatible(body, positions):
    if len(positions) != 2:
        return False
    deltas = np.stack(positions) - body['world'][[0, 2]]
    axis = body['axis']
    side = deltas @ axis
    across = np.abs(deltas @ [-axis[1], axis[0]])
    return max(across) <= .95 and -7 <= min(side) <= -.65 and .65 <= max(side) <= 7


def body_identifier(body):
    x, z = np.rint(body['world'][[0, 2]] * 4).astype(int)
    return f'resistor_body_{x}_{z}'


def contact_links(pending, scene, measurements):
    """Bind a physical side only when an exact retained hole identifies it uniquely."""
    seen = defaultdict(set)
    occupied = defaultdict(set)
    for index, contacts in enumerate(measurements):
        for item in contacts:
            seen[item['hole']].add(index)
    for obj in scene['instances']:
        for pin in obj['pins']:
            if pin.get('hole'):
                occupied[pin['hole']].add((obj['id'], pin['label']))

    options = defaultdict(list)
    competitors = defaultdict(set)
    intersections = defaultdict(set)
    for obj in pending:
        ident, pins = obj['id'], obj['pins']
        if len(pins) != 2 or any(pin.get('external') or pin.get('connection_state') == 'open' for pin in pins):
            continue
        old = {pin['hole']: pin['label'] for pin in pins if pin.get('hole')}
        for index, contacts in enumerate(measurements):
            matched = {item['role']: old[item['hole']] for item in contacts if item['hole'] in old}
            if not matched:
                continue
            competitors[index].add(ident)
            intersections[ident].add(index)
            measured = {item['hole'] for item in contacts}
            unique = all(seen[hole] == {index} for hole in measured)
            uncontested = all(not occupied[hole] or all(owner == ident for owner, _ in occupied[hole]) for hole in measured)
            if (not unique or not uncontested or len({item['role'] for item in contacts}) != len(contacts)
                    or len(matched) != len(set(matched.values()))):
                continue
            if len(matched) == 1:
                opposite, = {'left', 'right'} - matched.keys()
                label, = {pin['label'] for pin in pins} - set(matched.values())
                matched[opposite] = label
            options[ident].append((index, matched, sorted(measured & old.keys())))
    links = {ident: entries[0] for ident, entries in options.items() if len(entries) == 1
             and len(intersections[ident]) == 1 and competitors[entries[0][0]] == {ident}}
    return links, competitors


def opening_region_links(pending, candidates, sources, frames, occupied_bodies):
    """Identify a measured body only when its original regions agree across cameras."""
    pending_ids = {obj['id'] for obj in pending}
    regions = defaultdict(lambda: defaultdict(list))
    for source in sources:
        if source.get('kind') == 'legacy_body_region' and source['object'] in pending_ids:
            regions[source['object']][source['view_id']].append(source['rect_native'])

    choices, competitors = defaultdict(list), defaultdict(set)
    for index, body in enumerate(candidates):
        if index in occupied_bodies:
            continue
        for ident, by_view in regions.items():
            matches = set()
            contradicted = False
            for obs, (x, y) in body['centers'].items():
                view = frames[obs].metadata['view_id']
                boxes = by_view.get(view)
                if not boxes:
                    continue
                if all(left <= x < right and top <= y < bottom for left, top, right, bottom in boxes):
                    matches.add(view)
                else:
                    contradicted = True
            if len(matches) >= 2 and not contradicted:
                choices[ident].append((index, sorted(matches)))
                competitors[index].add(ident)
    return {ident: options[0] for ident, options in choices.items()
            if len(options) == 1 and len(competitors[options[0][0]]) == 1}


def roles_for_measured_body(body, pins, holes):
    """Use retained roles only when their positions agree with the body's own axis."""
    if len(pins) != 2 or any(pin.get('external') or pin.get('connection_state') == 'open' for pin in pins):
        return {}
    axis = body['axis'] * (1 if body['axis'][0] >= 0 else -1)
    roles = {}
    for pin in pins:
        hole = pin.get('hole')
        if hole is None:
            continue
        if hole not in holes:
            return {}
        delta = holes[hole][[0, 2]] - body['world'][[0, 2]]
        along, across = float(delta @ axis), abs(float(delta @ [-axis[1], axis[0]]))
        side = 'left' if along < 0 else 'right'
        if not .65 <= abs(along) <= 7 or across > .95 or side in roles:
            return {}
        roles[side] = pin['label']
    unused = sorted({pin['label'] for pin in pins} - set(roles.values()))
    roles.update(zip([side for side in ('left', 'right') if side not in roles], unused, strict=True))
    return roles


def recover_resistor_sources(scene, sources, frames, holes, plane, probe, *, read_contacts=None):
    """Keep named matches tentative until the contact reader confirms a retained pin."""
    physical_sources = [source for source in sources if source.get('kind') != 'legacy_body_region']
    sourced = {source['object'] for source in physical_sources}
    pending = [obj for obj in scene['instances'] if obj['category'] == 'resistor' and obj['id'] not in sourced]
    if not pending or len(frames) < 2:
        return [], [], []
    bodies = collect_bodies(frames, probe, plane)
    candidates = [body for body in bodies if not any(
        frames[obs].metadata['view_id'] == source['view_id'] and np.linalg.norm(
            point - np.asarray(source['rect_native']).reshape(2, 2).mean(axis=0)) <= .75 * frames[obs].local_pitch(point)
        for source in physical_sources for obs, point in body['centers'].items())]
    measurements = [read_contacts(body) for body in candidates] if read_contacts else []
    contact_first, physical_rivals = contact_links(pending, scene, measurements) if read_contacts else ({}, {})
    matches, rival = {}, defaultdict(list)
    for obj in pending:
        ident = obj['id']
        positions = [holes[pin['hole']][[0, 2]] for pin in obj['pins'] if pin.get('hole') in holes]
        matches[ident] = [index for index, body in enumerate(candidates) if compatible(body, positions)]
        for index in matches[ident]:
            rival[index].append(ident)
    assigned, rows, audit = {link[0]: ident for ident, link in contact_first.items()}, [], []
    by_region = opening_region_links([obj for obj in pending if obj['id'] not in contact_first],
                                     candidates, sources, frames, set(assigned) | set(physical_rivals))
    assigned.update({index: ident for ident, (index, _) in by_region.items()})
    for obj in pending:
        ident = obj['id']
        options = matches[ident]
        link = contact_first.get(ident)
        region_link = by_region.get(ident)
        if link:
            index, roles, retained = link
        elif region_link:
            index, confirming_views = region_link
            roles = roles_for_measured_body(candidates[index], obj['pins'], holes)
        elif len(options) != 1 or options[0] in assigned or len(rival[options[0]]) != 1:
            audit.append({'object_id': ident, 'status': 'ambiguous_body_match' if options else 'no_compatible_body',
                          'candidate_count': len(options)})
            continue
        else:
            index, = options
        assigned[index] = ident
        current = candidates[index]['centers']
        identifier = body_identifier(candidates[index])
        for obs, point in sorted(current.items()):
            frame = frames[obs]
            row = {'id': f'passive_body_{ident}_{obs}', 'object': ident, 'view_id': frame.metadata['view_id'],
                   'rect_native': body_rect(frame, point), 'point_native': point.tolist(),
                   'kind': 'recovered_resistor_body'}
            if link:
                row.update(body_id=identifier, binding_basis='shared_measured_entry', role_map=roles)
            elif region_link:
                row.update(body_id=identifier, binding_basis='body_confirmed_in_opening_regions', role_map=roles,
                           kind='opening_regions_matched_rgb_body')
            rows.append(row)
        receipt = {'object_id': ident, 'body_id': identifier, 'status': 'proposed_body_link', 'candidate_count': 1,
                   'views': sorted(frames[obs].metadata['view_id'] for obs in current)}
        if link:
            receipt.update(binding_basis='shared_measured_entry', matched_old_holes=retained, role_map=roles)
        elif region_link:
            receipt.update(status='body_confirmed_in_opening_regions', binding_basis='body_confirmed_in_opening_regions',
                           region_views=confirming_views, role_map=roles)
        audit.append(receipt)
    regions = []
    for index, body in enumerate(candidates):
        centers = body['centers']
        grouped = {frames[obs].metadata['view_id']: {'point_native': point.tolist(),
                   'rect_native': body_rect(frames[obs], point)} for obs, point in centers.items()}
        region = {'body_id': body_identifier(body), 'views': grouped,
                  'shape_views': sorted(frames[obs].metadata['view_id'] for obs in body['shape_observations']),
                  'tentative_object_id': assigned.get(index), 'candidate_object_ids': sorted(rival[index])}
        if read_contacts:
            region['physical_candidate_object_ids'] = sorted(physical_rivals.get(index, ()))
            region['measured_contacts'] = [{'neutral_role': item['role'], 'hole': item['hole'],
                'observations': sorted(item['observations']), 'shaft_views': sorted(item['shaft_witnesses'])}
                for item in measurements[index]]
        regions.append(region)
    return rows, audit, regions


def resistor_body_routes(bodies, history):
    observed = {action.get('body_id') for action in history}
    for body in bodies:
        if body['body_id'] in observed:
            continue
        if body.get('bound_contact_roles'):
            ident = body['object_id']
            roles = body['bound_contact_roles']
            entry = set(body['entry_views'])
            shape = set(body.get('shape_views') or body['views'])
            for view in sorted(body['views'], key=lambda name: (name not in entry, name not in shape, name)):
                other = set(body['views']) - {view}
                source = min(other, key=lambda name: (name not in shape, name))
                rect = body['views'][view]['rect_native']
                measured_holes = sorted({item['hole'] for item in body.get('measured_contacts', ()) if item.get('hole')})
                action = {'body_id': body['body_id'], 'object_id': ident, 'view': view,
                          'rect': rect,
                          'question': (f'Inspect the actual metal entry of the named resistor {ident}, terminals {", ".join(roles)}. '
                                       'Use its same body in the other originals. Verify both ends when their roles are in doubt. '
                                       'Keep an uncertain contact unchanged, and do not follow a neighboring component.')}
                yield {'route': 'resistor_named_contacts', 'action': action, 'target': ident, 'target_roles': roles,
                       'source_view': source, 'reason': 'confirmed_resistor_body_contact_still_unresolved',
                       'requires_shared_fallback': False, 'observed_entry_views': sorted(entry),
                       **({'candidate_holes': {role: measured_holes for role in roles}} if measured_holes else {}),
                       'score_components': {
                           'in_entry_views': view in entry,
                           'in_shape_views': view in shape,
                           'native_crop_pixels': (rect[2] - rect[0]) * (rect[3] - rect[1]),
                       }}
            continue
        visible_shape = body.get('shape_views') or body['views']
        role = body.get('missing_role')
        mouth_views = body.get('unassigned_mouth_views', {}) if role else {}
        if mouth_views:
            view = min(mouth_views, key=lambda candidate: (candidate in visible_shape, candidate))
            region = mouth_views[view]['rect_native']
            source = min(set(visible_shape) - {view}, default=min(set(body['views']) - {view}))
        else:
            view = 'v01' if 'v01' in visible_shape else min(visible_shape)
            region = body['views'][view]['rect_native']
            source = min(set(body['views']) - {view})
        if role:
            ident = body['object_id']
            question = (f'Find the insertion point for {ident}.{role}, the opposite end of this resistor. '
                        'Follow its own metal lead to the board across the original views. '
                        'If the lead or its entry is unclear, leave the recorded hole unchanged.')
        else:
            question = ('Identify this banded resistor across the original views. Locate its own body and distinguish it '
                        'from the nearby wires and resistor bodies. Report a body source for the matching inventory object '
                        'in two delivered views only if you can establish its identity. Return no contact edits in this identity review.')
        action = {'body_id': body['body_id'], 'view': view, 'rect': region, 'question': question}
        if role:
            action['object_id'] = body['object_id']
        route = {'route': 'resistor_opposite_terminal' if role else 'resistor_identity',
                 'action': action, 'target_roles': [role] if role else [],
                 'source_view': source, 'requires_shared_fallback': False,
                 'observed_banded_shape_views': sorted(visible_shape),
                 'reason': ('retained_contact_identifies_body_other_end_unresolved' if role else
                            'same_banded_body_in_multiple_views_identity_unresolved'),
                 'score_components': {
                     'complementary_mouth_view': bool(mouth_views) and view not in visible_shape,
                     'in_shape_views': view in visible_shape,
                     'native_crop_pixels': (region[2] - region[0]) * (region[3] - region[1]),
                 }}
        if mouth_views:
            route.update(reason='banded_body_and_complementary_aperture_to_review',
                         unassigned_mouth_views=sorted(mouth_views))
        yield route


def unbound_body_review(bodies, history):
    return next(resistor_body_routes(bodies, history), None)
