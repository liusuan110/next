"""Pure scene-to-electrical representation; no image, reference, or truth access."""
from copy import deepcopy
from .electrical import LEGACY_DIP8, CATALOG, normalize, compile_nets


def adapt_for_compiler(scene):
    """Explicit representation migration only; leave the model scene untouched."""
    converted = deepcopy(scene)
    mappings = []
    for obj in converted['instances']:
        category = obj['category']
        labels = LEGACY_DIP8.get(category)
        if labels:
            obj.update(category='ic', package='DIP8', model_id=category)
            for pin in obj['pins']:
                old = pin['label']
                pin['label'] = str(labels.index(old) + 1)
                mappings.append({'object': obj['id'], 'from': old, 'to': pin['label']})
        for pin in obj['pins']:
            # A tentative located hypothesis stays located even when review=uncertain.
            # No confidence filter, nearest-hole correction, or given-terminal repair.
            if 'connection_state' not in pin:
                pin['connection_state'] = ('board_contact' if pin.get('hole') is not None else
                                           'external' if pin.get('external') is not None else 'unknown')
    return converted, mappings


def compile_scene(scene, known, board, *, allow_unknown=False):
    prediction, mappings = adapt_for_compiler(scene)
    derived = deepcopy(prediction)
    issues, representatives = [], []
    if allow_unknown:
        for obj in derived['instances']:
            if obj['category'] not in CATALOG:
                issues.append({'object_id': obj['id'], 'issue': 'category_unknown'})
        derived['instances'] = [o for o in derived['instances'] if o['category'] in CATALOG]
    for obj in derived['instances']:
        for pin in obj['pins']:
            candidates = pin.get('hole_candidates')
            if pin.get('hole') is None and pin.get('external') is None and candidates:
                if not isinstance(candidates, list) or any(not isinstance(h, str) or h not in board for h in candidates):
                    raise ValueError('invalid physical hole candidates')
                if len({board[h] for h in candidates}) == 1 and pin['connection_state'] == 'unknown':
                    pin['hole'], pin['connection_state'] = sorted(candidates)[0], 'board_contact'
                    representatives.append({'object_id': obj['id'], 'pin': pin['label'],
                        'physical_hole': None, 'candidates': candidates, 'adapter_hole': pin['hole'],
                        'node': board[pin['hole']]})
    objects, validation = normalize(derived, known, board)
    if validation['structural_errors']:
        raise ValueError('compiler adapter rejected: ' + repr(validation['structural_errors']))
    graph = compile_nets(objects, board, {t['external'] for t in known['terminals']})
    if graph['structural_errors']:
        raise ValueError('compiler graph invalid')
    graph['edges'] = sorted([list(edge) for edge in graph['edges']])
    return {'prediction': prediction, 'compiler_prediction': derived, 'pin_name_migration': mappings,
            'validation': validation, 'issues': issues, 'electrical_representatives': representatives,
            'graph': graph}

DEFERRED = frozenset({'led', 'polarized_capacitor'})
SCOPE = 'actual_contacts_polarity_deferred_v1'


def prepare_unoriented_scene(scene, board):
    """Use only model-recorded contacts, before any truth is consulted."""
    value = deepcopy(scene)
    provenance = []
    for obj in value['instances']:
        if obj['category'] not in DEFERRED:
            continue
        labels = ['anode', 'cathode'] if obj['category'] == 'led' else ['+', '-']
        pins = obj['pins']
        if len(pins) != 2 or {p['label'] for p in pins} != set(labels):
            raise ValueError('deferred polarity still requires two distinct category terminals')
        pair = obj.get('alternatives', {}).get('physical_hole_pair') if isinstance(obj.get('alternatives'), dict) else None
        unresolved = all(p.get('hole') is None and p.get('external') is None and
                         not p.get('hole_candidates') and p.get('connection_state', 'unknown') == 'unknown' for p in pins)
        if pair is not None:
            if not isinstance(pair, list) or len(pair) != 2 or any(not isinstance(h, str) or h not in board for h in pair):
                raise ValueError('physical_hole_pair must contain two legal, explicitly recorded holes')
            if not unresolved:
                located = [p.get('hole') for p in pins]
                if any(h is None for h in located) or sorted(located) != sorted(pair):
                    raise ValueError('physical_hole_pair conflicts with terminal claims; model must resolve the representation')
        if pair is not None and unresolved:
            obj['pins'] = [{'label': label, 'hole': hole, 'connection_state': 'board_contact'}
                           for label, hole in zip(labels, sorted(pair))]
            provenance.append({'object_id': obj['id'], 'source': 'model.alternatives.physical_hole_pair',
                'holes': deepcopy(pair), 'meaning': 'unordered physical contacts; not a polarity assignment'})
        # Never treat a false polarity flag as permission to fabricate contact
        # information. Its only scope here is the explicitly deferred identity.
        obj.pop('polarity_verified', None)
    return value, provenance


def compile_unoriented_scene(scene, known, board):
    prepared, provenance = prepare_unoriented_scene(scene, board)
    compiled = compile_scene(prepared, known, board, allow_unknown=True)
    # Keep the recorded claims distinct from the legacy compiler's terminal slots.
    # The physical export has neutral contact names, never inferred polarity.
    compiled['prediction'], _ = adapt_for_compiler(scene)
    physical, _ = adapt_for_compiler(prepared)
    for obj in physical['instances']:
        if obj['category'] in DEFERRED:
            obj['terminal_identity'] = 'unordered_contacts_polarity_deferred'
            for index, pin in enumerate(obj['pins'], 1):
                pin['label'] = f'contact_{index}'
    compiled['physical_prediction'] = physical
    compiled['graph_terminal_labels'] = 'legacy_compatibility_slots_not_polarity_claims'
    compiled['evaluation_scope'] = SCOPE
    compiled['unordered_contact_sources'] = provenance
    compiled['polarity_assignment_claimed'] = False
    return compiled
