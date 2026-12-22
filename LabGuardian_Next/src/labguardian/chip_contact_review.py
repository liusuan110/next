"""Validate entry measurements keyed by a DIP8 package's physical sites."""

from .chip_pose import derive_chip_scene, footprint_choices, templates
from .electrical import LEGACY_DIP8
from .state import Edit, INPUT_ERRORS


def chip_category(obj):
    kind = obj.get('category') if isinstance(obj, dict) else None
    return isinstance(kind, str) and (kind == 'ic' or kind in LEGACY_DIP8)


def previous_contacts(obj, possible, board):
    pose = obj.get('chip_pose')
    contacts = pose.get('contacts') if isinstance(pose, dict) else None
    if not isinstance(contacts, dict):
        return {}
    contacts, choices, _ = footprint_choices(contacts, possible, board)
    if not choices:
        return {}
    return {site: value if isinstance(value, str) and (value == 'open' or value in board) else None
            for site, value in contacts.items()}


def measured_contact(state, item, site, proposed, entries, image_ids, source_id):
    screen = Edit(item.number, item.operation, item.ident, measurements=item.measurements)
    try:
        measured = state.evidence_position(screen, site, {'type': 'hole', 'hole_id': proposed},
                                           entries, image_ids, source_id)
    except INPUT_ERRORS as error:
        return str(error)
    if measured['hole'] != proposed:
        return f'entry measurement maps to {measured["hole"]}'
    return None


def guard_chip_contact_edit(state, item, raw, entries, image_ids):
    """Screen a prepared CHIP edit and return its proposed numbered holes."""
    if item.errors or item.operation not in {'add_object', 'replace_object'} or not chip_category(item.value):
        return None
    board = state.images.board
    possible = templates(state.images.holes)
    pose = item.value.get('chip_pose')
    submitted = pose.get('contacts') if isinstance(pose, dict) else None
    if not isinstance(submitted, dict) or not any(set(sites.values()) == submitted.keys() for sites in possible):
        item.withheld = True
        item.errors.append(f'{item.ident} requires eight legal nominal DIP8 physical sites')
        return None

    prior = next((obj for obj in state.recorded['instances'] if obj['id'] == item.ident and chip_category(obj)), {})
    prior_contacts = previous_contacts(prior, possible, board)
    if prior_contacts.keys() != submitted.keys() and any(value is not None for value in prior_contacts.values()):
        item.withheld = True
        item.errors.append(f'{item.ident} footprint change would discard recorded physical contacts')
        item.holes.update(value for value in prior_contacts.values() if value in board)
        return None

    source_id = raw.get('object_id') if item.operation == 'add_object' else item.ident
    source_id = source_id if isinstance(source_id, str) else item.ident
    if item.operation == 'add_object' and any(obj['id'] == source_id for obj in state.recorded['instances']):
        source_id = item.ident
    accepted = {}
    touched = set()
    for site, proposed in submitted.items():
        previous = prior_contacts.get(site)
        accepted[site] = previous
        if proposed == previous:
            continue
        if isinstance(proposed, str) and proposed in board:
            error = measured_contact(state, item, site, proposed, entries or {}, image_ids or (), source_id)
        else:
            error = 'actual contact needs a supported entry; keep the recorded physical state'
        if error is None:
            accepted[site] = proposed
            touched.update(value for value in (previous, proposed) if value in board)
        item.measurements.append({'label': site, 'kind': 'dip8_physical_site', 'previous': previous,
                                  'proposed': proposed, 'accepted': accepted[site],
                                  'status': 'retained' if error else 'supported_entry', 'reason': error})

    pose['contacts'] = accepted
    item.holes = touched
    if 'marks' in pose:
        submitted_marks = pose.get('marks')
        prior_marks = prior.get('chip_pose', {}).get('marks', [])
        delivered = image_ids if image_ids is not None else set(state.frames)
        if not isinstance(submitted_marks, list) or any(
                not isinstance(m, dict) or (m not in prior_marks and m.get('observation') not in delivered)
                for m in submitted_marks):
            item.withheld = True
            item.errors.append(f'{item.ident} chip marks must belong to delivered frames or prior pose')
            return None
    elif prior_contacts.keys() == submitted.keys():
        if 'marks' in prior.get('chip_pose', {}):
            pose['marks'] = prior['chip_pose']['marks']
    context = {'holes': state.images.holes, 'views': state.images.views, 'observations': state.frames}
    derived, reports = derive_chip_scene({'instances': [item.value]}, context)
    if reports[0]['status'] != 'numbered':
        if any(value is not None for value in prior_contacts.values()) and any(
                obj['id'] == item.ident and obj.get('numbering_derived') for obj in state.current['instances']):
            item.withheld = True
            item.errors.append(f'{item.ident} pose update would remove accepted contact numbering')
            item.holes.update(value for value in prior_contacts.values() if value in board)
        return None
    return {pin['label']: pin['hole'] for pin in derived['instances'][0]['pins']}
