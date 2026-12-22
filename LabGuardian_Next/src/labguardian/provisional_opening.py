"""Retain usable opening evidence when some inventory claims are inconsistent."""

from collections import Counter, defaultdict
from copy import deepcopy

from .compiler import compile_unoriented_scene
from .electrical import CATALOG, INSTRUMENTS, LEGACY_DIP8, _pin_errors
from .state import INPUT_ERRORS, contacts


def unknown_pin(label):
    return {'label': label, 'hole': None, 'external': None, 'connection_state': 'unknown'}


def acquisition_objects(known):
    terminals = defaultdict(dict)
    for terminal in known['terminals']:
        terminals[terminal['object_id']][terminal['pin']] = terminal['external']
    leads = {anchor['object_id'] for anchor in known.get('external_identity_evidence', [])}
    given = {}
    for ident in known['identified_objects']:
        fixed = terminals[ident]
        kinds = ['wire'] if ident in leads else [kind for kind in INSTRUMENTS if set(CATALOG[kind]) == fixed.keys()]
        if len(kinds) == 1 and fixed.keys() <= set(CATALOG[kinds[0]]):
            given[ident] = (kinds[0], fixed)
    return given


def clear_contested(scene, derived, board, notes):
    disputed, _ = contacts(derived, board)
    if not disputed:
        return
    affected = {ident for claims in disputed.values() for ident, _ in claims}
    for hole, claims in sorted(disputed.items()):
        notes.append({'reason': 'competing_occupancy', 'hole': hole, 'claims': claims})
    for obj in scene['instances']:
        if obj['id'] not in affected:
            continue
        for pin in obj['pins']:
            if pin.get('hole') in disputed:
                pin.update(unknown_pin(pin['label']))
                pin.pop('hole_candidates', None)
        pair = obj.get('alternatives')
        if isinstance(pair, dict) and set(pair.get('physical_hole_pair') or ()) & disputed.keys():
            pair.pop('physical_hole_pair')
        pose = obj.get('chip_pose')
        if isinstance(pose, dict) and isinstance(pose.get('contacts'), dict):
            pose['contacts'] = {site: None if hole in disputed else hole for site, hole in pose['contacts'].items()}


def recover_scene(raw, state):
    """Keep independent valid claims, restore public identities, and defer contested holes."""
    if not isinstance(raw, dict) or not isinstance(raw.get('instances'), list):
        raise ValueError('no opening inventory to recover')
    source = [obj for obj in raw['instances'] if isinstance(obj, dict)
              and isinstance(obj.get('id'), str) and obj['id'].strip() == obj['id'] and obj['id']]
    counts = Counter(obj['id'] for obj in source)
    given = acquisition_objects(state.images.known)
    notes, objects = [], {}
    for obj in source:
        ident, kind = obj['id'], obj.get('category')
        if counts[ident] != 1:
            notes.append({'object': ident, 'reason': 'ambiguous_object_id'})
            continue
        if (ident in given and kind != given[ident][0]) or not isinstance(kind, str):
            notes.append({'object': ident, 'reason': 'unbound_category'})
            continue
        item = deepcopy(obj)
        fixed = given.get(ident, (None, {}))[1]
        try:
            if kind == 'ic' or kind in LEGACY_DIP8:
                if item['pins'] != []:
                    raise ValueError('package requires pose-only input')
            else:
                labels = CATALOG[kind]
                pins = item['pins']
                by_label = {pin['label']: pin for pin in pins}
                if (not isinstance(pins, list) or len(by_label) != len(pins)
                        or not by_label.keys() <= set(labels) or not fixed and by_label.keys() != set(labels)):
                    raise ValueError('ambiguous pin inventory')
                item['pins'] = []
                for label in labels:
                    pin = by_label.get(label, unknown_pin(label))
                    pin.setdefault('connection_state', 'board_contact' if pin.get('hole') else
                                   'external' if pin.get('external') else 'unknown')
                    if label in fixed:
                        bound = dict(unknown_pin(label), external=fixed[label], connection_state='external')
                        if pin['connection_state'] != 'external' or pin.get('external') != fixed[label] or pin.get('hole'):
                            notes.append({'object': ident, 'pin': label, 'reason': 'restored_public_identity'})
                            pin = bound
                    elif (pin.get('external') is not None or
                          _pin_errors(pin, ident, state.images.board, state.externals)):
                        notes.append({'object': ident, 'pin': label, 'reason': 'unverified_pin_location'})
                        pin = unknown_pin(label)
                    if pin.get('connection_state') == 'unknown' and 'hole_candidates' in pin:
                        pin.pop('hole_candidates')
                        notes.append({'object': ident, 'pin': label, 'reason': 'unverified_opening_candidates'})
                    item['pins'].append(pin)
                local = {'terminals': [row for row in state.images.known['terminals'] if row['object_id'] == ident]}
                compile_unoriented_scene({'instances': [item]}, local, state.images.board)
        except INPUT_ERRORS as error:
            notes.append({'object': ident, 'reason': 'invalid_object_kept_out', 'detail': str(error)})
            continue
        objects[ident] = item
    for ident, (kind, fixed) in given.items():
        if ident not in objects:
            objects[ident] = {'id': ident, 'category': kind, 'pins': [
                dict(unknown_pin(label), external=fixed[label], connection_state='external') if label in fixed
                else unknown_pin(label) for label in CATALOG[kind]]}
            notes.append({'object': ident, 'reason': 'public_identity_only'})
    scene = {'instances': list(objects.values())}
    derived, _ = state.derive(scene)
    clear_contested(scene, derived, state.images.board, notes)
    return scene, notes
