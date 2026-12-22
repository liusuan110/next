"""Review a recorded hole using measured contact evidence from the shared originals."""

from collections import defaultdict

from .compiler import prepare_unoriented_scene
from .contact_verifier import RESISTOR_OCCLUDED_SEAT, RESISTOR_SHAFT
from .state import INPUT_ERRORS, indexed_entries


LEAD_REASONS = {'metal_and_ordered_jacket_agreement', 'same_anchored_wire_and_two_visible_board_level_metal_seats'}
RESISTOR_REASONS = {RESISTOR_SHAFT, RESISTOR_OCCLUDED_SEAT}


def write_measured_seats(state, obj, proof, contacts, frames):
    """Submit measured additions without replacing an existing assignment."""
    ident = obj['id']
    retained = {pin['label'] for pin in obj['pins'] if pin.get('hole')}
    edits, observations = [], []
    for role, seat in contacts.items():
        if role in retained:
            continue
        obs = next(iter(seat['points']))
        edits.append({'op': 'set_contact', 'object_id': ident, 'label': role,
                      'position': {'type': 'hole', 'hole_id': seat['hole']}})
        observations.append({'object_id': ident, 'pin': role, 'status': 'supported', 'image_id': obs,
                             'entry_px': frames[obs].display(seat['points'][obs])})
    prepared = state.prepare(edits, indexed_entries({'observations': observations}), set(frames) & state.frames.keys())
    errors = [error for item in prepared for error in item.errors]
    status = 'withheld'
    if prepared and not errors and not any(item.withheld for item in prepared):
        try:
            status = state.apply(prepared)
        except INPUT_ERRORS as error:
            errors.append(str(error))
    positions = {role: seat['hole'] for role, seat in contacts.items()}
    if status == 'applied':
        state.verified_contacts.setdefault(ident, {}).update(positions)
    return {**state.revision_receipt(prepared, status, errors), 'visual_proof': proof,
            'positions': positions, 'entry_observations': observations}


def seat_views(images, originals, claim):
    """Map every physical mouth point back to the measured hole."""
    views = set()
    for obs, point in claim['observations'].items():
        frame = originals.get(obs)
        if not frame or not isinstance(point, (list, tuple)) or len(point) != 2:
            return set()
        x0, y0, _, _ = frame['rect_native']
        left, top, _, _ = frame['content_rect_display']
        scale = frame['display_scale']
        try:
            display = [left + (point[0] - x0) * scale, top + (point[1] - y0) * scale]
            location = images.locate(frame, display)
        except INPUT_ERRORS:
            return set()
        if location['hole'] != claim['hole']:
            return set()
        views.add(frame['view_id'])
    return views


def independent_contact_support(obj, claim, images, originals):
    seats = seat_views(images, originals, claim)
    reason = claim['reason']
    if obj['category'] == 'wire' and reason in LEAD_REASONS and len(seats) >= 2:
        external = {p.get('external') for p in obj['pins']} - {None}
        return len(external) == 1 and any(
            entry['object_id'] == obj['id'] and entry['external'] in external
            for entry in images.known.get('external_identity_evidence', []))
    if obj['category'] == 'resistor' and reason in RESISTOR_REASONS and seats:
        shafts = {originals[obs]['view_id'] for obs, points in claim.get('resistor_shaft_witnesses', {}).items()
                  if obs in originals and len(points) >= 4}
        return len(seats | shafts) >= 2
    return False


def revise_recorded_contacts(state, claims, deliveries, *, only_targets=None):
    """Replace uniquely supported recorded contacts without displacing another pin."""
    originals = {item.frame['observation']: item.frame for item in deliveries
                 if state.frames.get(item.frame['observation']) == item.frame}
    board = state.images.board
    prepared, _ = prepare_unoriented_scene(state.current, board)
    objects = {obj['id']: obj for obj in prepared['instances']}
    occupied = {pin['hole'] for obj in objects.values() for pin in obj['pins'] if pin.get('hole')}
    targets = defaultdict(set)
    owners = defaultdict(set)
    for claim in claims:
        key = claim['object_id'], claim['role']
        targets[key].add(claim['hole'])
        owners[claim['hole']].add(key)
    edits, selected, receipts = [], [], []
    for claim in claims:
        if claim['status'] != 'review_recorded_hole':
            continue
        ident, role = key = claim['object_id'], claim['role']
        if only_targets is not None and key not in only_targets:
            continue
        before, after = claim['recorded_hole'], claim['hole']
        obj = objects[ident]
        pin = next(p for p in obj['pins'] if p['label'] == role)
        row = {'object_id': ident, 'role': role, 'old_hole': before, 'new_hole': after,
               'electrical_change': board[before] != board[after], 'source_evidence': claim['reason'],
               'status': 'withheld'}
        receipts.append(row)
        if (pin.get('hole') != before or pin.get('external') is not None or pin.get('connection_state') == 'open'
                or role in state.verified_contacts.get(ident, {})):
            row['reason'] = 'record_changed_locked_or_not_a_board_contact'
        elif after in occupied or targets[key] != {after} or owners[after] != {key}:
            row['reason'] = 'occupied_or_competing_contact'
        elif not independent_contact_support(obj, claim, state.images, originals):
            row['reason'] = 'no_independent_same_lead_confirmation'
        else:
            row['reason'] = 'validated_mouth_and_independent_same_lead_evidence'
            edits.append({'op': 'set_contact', 'object_id': ident, 'label': role,
                          'position': {'type': 'hole', 'hole_id': after}})
            selected.append(row)
    for result in state.revise(edits) if edits else []:
        for index in result['edits']:
            row = selected[index - 1]
            row.update(status=result['status'], writer_version=result['version'])
            if result['errors']:
                row['writer_errors'] = result['errors']
            if result['status'] == 'applied':
                state.verified_contacts.setdefault(row['object_id'], {})[row['role']] = row['new_hole']
    return receipts
