"""Offline physical pin electrical scoring, with polarity and explicit open states.

The public entry points retain the v1 call shapes. Normalize returns a list and
its diagnostics; that list also carries validation status into compile_nets.
Pass valid_final=False for a missing, failed, or unlocked final receipt.
"""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import combinations


METRIC_VERSION = 'physical-pin-electrical-v2'
METRIC_NAME = 'Physical pin electrical topology, polarity-sensitive'
CATALOG = {
    'resistor': ('p1', 'p2'), 'capacitor': ('p1', 'p2'),
    'polarized_capacitor': ('+', '-'), 'led': ('anode', 'cathode'),
    'ic': tuple(str(n) for n in range(1, 9)), 'scope_probe': ('tip',),
    'npn': ('emitter', 'base', 'collector'), 'potentiometer': ('ccw', 'wiper', 'cw'),
    'wire': ('1', '2'), 'function_generator': ('out', 'gnd'), 'power_supply': ('+', '-'),
}
SYMMETRIC = frozenset({'resistor', 'capacitor'})
INSTRUMENTS = frozenset({'function_generator', 'power_supply'})
STATES = frozenset({'board_contact', 'external', 'open', 'unknown'})
LEGACY_DIP8 = {
    'lm358': ('OUT1', 'IN1-', 'IN1+', 'GND', 'IN2+', 'IN2-', 'OUT2', 'VCC'),
    'ne555': ('GND', 'TRIG', 'OUT', 'RESET', 'CTRL', 'THRES', 'DISCH', 'VCC'),
}


class ObjectList(list):
    def __init__(self, objects, diagnostics):
        super().__init__(objects)
        self.diagnostics = diagnostics


def _name(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def _pin_errors(pin, ident, board, allowed):
    if not isinstance(pin, dict) or not _name(pin.get('label')):
        return [f'{ident}: a pin lacks a string label']
    label = f"{ident}.{pin['label']}"
    hole, external = pin.get('hole'), pin.get('external')
    state = pin.get('connection_state')
    if not isinstance(state, str) or state not in STATES:
        return [f'{label}: invalid or missing connection_state']
    if state == 'board_contact' and (not _name(hole) or hole not in board or external is not None):
        return [f'{label}: board_contact needs one legal hole and no external terminal']
    if state == 'external' and (not _name(external) or external not in allowed or hole is not None):
        return [f'{label}: external needs one known terminal and no board hole']
    if state in ('open', 'unknown') and (hole is not None or external is not None):
        return [f'{label}: {state} cannot claim a location']
    return []


def _shape_errors(objects, board, allowed):
    errors = []
    seen = set()
    if not isinstance(objects, (list, tuple)):
        return ['Instances must be an array']
    for index, obj in enumerate(objects):
        if not isinstance(obj, dict) or not _name(obj.get('id')):
            errors.append(f'Instance {index} lacks a string ID')
            continue
        ident = obj['id']
        if ident in seen:
            errors.append(f'Duplicate object ID: {ident}')
        seen.add(ident)
        category = obj.get('category')
        if not isinstance(category, str) or category not in CATALOG:
            errors.append(f'{ident}: unsupported category')
            continue
        package = obj.get('package')
        if category == 'ic' and package != 'DIP8':
            errors.append(f'{ident}: IC package must be DIP8')
        elif package is not None and not _name(package):
            errors.append(f'{ident}: package must be a nonempty string when supplied')
        model = obj.get('model_id')
        if model is not None and not _name(model):
            errors.append(f'{ident}: model_id must be a string when supplied')
        pins = obj.get('pins')
        if not isinstance(pins, list):
            errors.append(f'{ident}: missing pins array')
            continue
        labels = [pin['label'] for pin in pins if isinstance(pin, dict) and _name(pin.get('label'))]
        if Counter(labels) != Counter(CATALOG[category]) or len(pins) != len(labels):
            errors.append(f'{ident}: missing, repeated, or unexpected physical pin labels')
        for pin in pins:
            errors.extend(_pin_errors(pin, ident, board, allowed))
            if not isinstance(pin, dict) or not _name(pin.get('label')):
                continue
            state = pin.get('connection_state')
            if category in INSTRUMENTS and (state != 'external' or pin.get('external') != f"{ident}.{pin['label']}"):
                errors.append(f"{ident}.{pin['label']}: instrument port must keep its fixed identity")
            if state == 'external' and category not in INSTRUMENTS | {'wire', 'scope_probe'}:
                errors.append(f"{ident}.{pin['label']}: a board component cannot stand in for an external lead")
        identity_field = ('pin_identity_verified' if category == 'ic' else
                          'polarity_verified' if category in ('led', 'polarized_capacitor') else None)
        if identity_field is not None and identity_field in obj:
            if type(obj[identity_field]) is not bool:
                errors.append(f'{ident}: {identity_field} must be boolean')
            # The visual runner may still have independent physical-pin evidence for an open IC pin.
            allowed_unverified = ('unknown', 'open') if category == 'ic' else ('unknown',)
            if obj[identity_field] is False and any(isinstance(pin, dict) and
                    pin.get('connection_state') not in allowed_unverified for pin in pins):
                errors.append(f'{ident}: unverified physical terminal identities cannot claim these connections')
        if category == 'capacitor' and 'polarized' in obj and obj['polarized'] is not False:
            errors.append(f'{ident}: only a known nonpolarized capacitor may use the capacitor category')
    return errors


def _setup_errors(objects, known):
    by_id = {obj['id']: obj for obj in objects if isinstance(obj, dict) and _name(obj.get('id'))}
    errors = []
    for ident in known.get('identified_objects', []):
        if ident not in by_id:
            errors.append(f'Missing given acquisition object: {ident}')
    for terminal in known.get('terminals', []):
        ident, label, external = (terminal[k] for k in ('object_id', 'pin', 'external'))
        pins = by_id.get(ident, {}).get('pins')
        pin = next((p for p in pins if isinstance(p, dict) and p.get('label') == label), None) if isinstance(pins, list) else None
        if pin is None or pin.get('connection_state') != 'external' or pin.get('external') != external:
            errors.append(f'Given terminal is missing or changed: {ident}.{label}')
    return errors


def normalize(prediction, known, boardmap):
    """Validate the final schema without filling, reassigning, or guessing any fields."""
    usable = isinstance(prediction, dict) and isinstance(prediction.get('instances'), list)
    if not usable:
        diag = {'usable_prediction': False, 'notes': ['No final instances array'],
                'given_repairs': [], 'structural_errors': []}
        return ObjectList([], diag), diag
    objects = prediction['instances']
    allowed = {term['external'] for term in known.get('terminals', [])}
    errors = _shape_errors(objects, boardmap, allowed) + _setup_errors(objects, known)
    diag = {'usable_prediction': True, 'notes': [], 'given_repairs': [], 'structural_errors': errors}
    return ObjectList(deepcopy(objects), diag), diag


def _location(pin, board):
    state = pin['connection_state']
    if state == 'board_contact':
        return 'board', board[pin['hole']]
    if state == 'external':
        return 'external', pin['external']
    return None


def compile_nets(objects, boardmap, externals):
    """Contract board groups and located wire ends; retain every nonwire terminal."""
    diag = getattr(objects, 'diagnostics', {})
    usable = diag.get('usable_prediction', True)
    errors = list(diag.get('structural_errors', []))
    errors.extend(_shape_errors(objects, boardmap, set(externals)))
    errors = list(dict.fromkeys(errors))
    out = {'components': [], 'terminals': [], 'groups': [], 'edges': set(), 'unresolved': [],
           'unknown_count': 0, 'unknown_wire_endpoints': 0, 'structural_errors': errors,
           'usable_prediction': usable, 'metric_version': METRIC_VERSION}
    if not usable or errors:
        return out
    parent = {}

    def root(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    ordered = sorted(objects, key=lambda obj: obj['id'])
    for obj in ordered:
        if obj['category'] == 'wire':
            locations = [_location(pin, boardmap) for pin in obj['pins']]
            if all(location is not None for location in locations):
                parent[root(locations[0])] = root(locations[1])
            for pin in sorted(obj['pins'], key=lambda p: p['label']):
                if pin['connection_state'] == 'unknown':
                    out['unresolved'].append(f"{obj['id']}.{pin['label']}")
                    out['unknown_wire_endpoints'] += 1
    groups = defaultdict(list)
    for obj in ordered:
        if obj['category'] == 'wire':
            continue
        component = {key: obj[key] for key in ('id', 'category', 'package', 'model_id') if key in obj}
        component['pins'] = []
        for pin in sorted(obj['pins'], key=lambda value: value['label']):
            index = len(out['terminals'])
            state = pin['connection_state']
            terminal = {'object': obj['id'], 'category': obj['category'], 'pin': pin['label'], 'connection_state': state}
            if state == 'external':
                terminal['external'] = pin['external']
            out['terminals'].append(terminal)
            component['pins'].append((pin['label'], index))
            location = _location(pin, boardmap)
            key = root(location) if location is not None else ('isolated', index)
            groups[key].append(index)
            if state == 'unknown':
                out['unresolved'].append(f"{obj['id']}.{pin['label']}")
        out['components'].append(component)
    out['groups'] = sorted(groups.values())
    out['edges'] = {pair for group in out['groups'] for pair in combinations(group, 2)}
    out['unknown_count'] = len(out['unresolved'])
    return out


def _component_key(component):
    category = component['category']
    return (category, component.get('package') or '', component['id'] if category in INSTRUMENTS else '',
            tuple(label for label, _ in component['pins']))


def _state_key(terminal):
    return terminal['connection_state'], terminal.get('external')


def _alignment(pred, actual, *, match_states=False):
    """Exact typed branch-and-bound matching; no approximate or model-aware tie-breaking."""
    pc, tc = pred['components'], actual['components']
    targets = defaultdict(list)
    for index, component in enumerate(tc):
        targets[_component_key(component)].append(index)
    remaining = Counter(_component_key(component) for component in pc)
    live_targets = Counter({key: len(items) for key, items in targets.items()})
    pterms, tterms = pred['terminals'], actual['terminals']
    edges = sorted(pred['edges'])
    adjacency = [0] * len(tterms)
    for a, b in actual['edges']:
        adjacency[a] |= 1 << b
        adjacency[b] |= 1 << a

    domains = [0] * len(pterms)
    options = []
    for component in pc:
        key = _component_key(component)
        pi = tuple(i for _, i in component['pins'])
        choices = []
        for target in targets[key]:
            ti = tuple(i for _, i in tc[target]['pins'])
            orders = (ti, ti[::-1]) if component['category'] in SYMMETRIC else (ti,)
            for order in orders:
                if match_states and any(_state_key(pterms[i]) != _state_key(tterms[j]) for i, j in zip(pi, order)):
                    continue
                choices.append((target, order, sum(1 << j for j in order)))
                for i, j in zip(pi, order):
                    domains[i] |= 1 << j
        options.append((key, pi, choices))

    # Discard edges no legal terminal choices could ever match. This is only an upper bound.
    potential = [0] * len(pterms)
    for i, domain in enumerate(domains):
        for j, neighbors in enumerate(adjacency):
            if domain & (1 << j):
                potential[i] |= neighbors
    edges = [(i, j) for i, j in edges if potential[i] & domains[j]]
    cap = min(len(edges), len(actual['edges']))
    # Canonical priority: least candidate choices, most incident candidate edges, then sorted component ID.
    degree = Counter(i for edge in edges for i in edge)
    options.sort(key=lambda row: (len(row[2]), -sum(degree[i] for i in row[1]), row[1]))
    mapping = [-2] * len(pterms)  # -2 undecided, -1 unmatched
    used = set()
    best, best_map, visited = -1, None, 0

    def bound(used_mask):
        hits = possible = 0
        for a, b in edges:
            x, y = mapping[a], mapping[b]
            if x == -1 or y == -1:
                continue
            if x >= 0 and y >= 0:
                hits += bool(adjacency[x] & (1 << y))
            elif x >= 0:
                possible += bool(adjacency[x] & domains[b] & ~used_mask)
            elif y >= 0:
                possible += bool(adjacency[y] & domains[a] & ~used_mask)
            else:
                possible += bool(domains[a] & ~used_mask and domains[b] & potential[a] & ~used_mask)
        return hits, hits + possible

    def search(step, used_mask):
        nonlocal best, best_map, visited
        hits, upper = bound(used_mask)
        if upper <= best:
            return
        if step == len(options):
            visited += 1
            best, best_map = hits, tuple(mapping)
            return
        key, pi, choices = options[step]
        remaining[key] -= 1
        for target, order, mask in choices:
            if target in used:
                continue
            for i, j in zip(pi, order):
                mapping[i] = j
            used.add(target)
            live_targets[key] -= 1
            search(step + 1, used_mask | mask)
            live_targets[key] += 1
            used.remove(target)
            if best == cap:
                break
        if best < cap and live_targets[key] <= remaining[key]:
            for i in pi:
                mapping[i] = -1
            search(step + 1, used_mask)
        for i in pi:
            mapping[i] = -2
        remaining[key] += 1

    search(0, 0)
    return best, best_map, visited


def _metrics(tp, predicted, actual):
    return {'tp': tp, 'fp': predicted - tp, 'fn': actual - tp,
            'precision': tp / predicted if predicted else float(actual == 0),
            'recall': tp / actual if actual else float(predicted == 0),
            'f1': 2 * tp / (predicted + actual) if predicted + actual else 1.0}


def _inventory(predicted, actual, *, discovered_only=False):
    def counts(graph):
        return Counter(_component_key(c) for c in graph['components']
                       if not discovered_only or c['category'] not in INSTRUMENTS)
    p, t = counts(predicted), counts(actual)
    return _metrics(sum((p & t).values()), sum(p.values()), sum(t.values()))


def _models(pred, actual, mapping):
    def model(component):
        value = (component.get('model_id') or 'unknown').casefold()
        return value if value != 'unknown' else None
    actual_ics = {c['id']: model(c) for c in actual['components'] if c['category'] == 'ic'}
    answered = correct = 0
    for c in pred['components']:
        if c['category'] != 'ic' or model(c) is None:
            continue
        index = mapping[c['pins'][0][1]]
        if index >= 0:
            ident = actual['terminals'][index]['object']
            answered += 1
            correct += model(c) == actual_ics[ident]
    count = len(actual_ics)
    return {'actual_ic_count': count, 'known_actual_model_count': sum(v is not None for v in actual_ics.values()),
            'answered': answered, 'correct': correct, 'coverage': answered / count if count else None,
            'accuracy_all_actual_ic': correct / count if count else None,
            'accuracy_among_answered': correct / answered if answered else None}


def _pin_alignment(pred, actual, mapping):
    return [{'predicted': pred['terminals'][i], 'actual': actual['terminals'][j]}
            for i, j in enumerate(mapping) if j >= 0]


def score_graphs(pred, actual, *, valid_final=True, failure_reason=None):
    """Score only a valid final result. An unusable/failed final earns zero."""
    if actual.get('structural_errors') or not actual.get('usable_prediction', True):
        raise ValueError('Actual graph has an invalid truth schema: ' + '; '.join(actual.get('structural_errors', [])))
    errors = pred.get('structural_errors', []) if pred is not None else []
    valid = bool(valid_final and pred is not None and pred.get('usable_prediction', True) and not errors)
    predicted = pred if valid else {'components': [], 'terminals': [], 'edges': set(), 'unresolved': []}
    pn, tn = len(predicted['edges']), len(actual['edges'])
    best, mapping, visited = _alignment(predicted, actual) if valid else (0, (), 0)
    topology_possible = bool(valid and not predicted['unresolved'] and not actual['unresolved'] and best == pn == tn)
    inventory = _inventory(predicted, actual)
    matching_inventory = valid and inventory['fp'] == inventory['fn'] == 0
    exact_mapping = None
    if topology_possible and matching_inventory:
        if all(_state_key(predicted['terminals'][i]) == _state_key(actual['terminals'][j]) for i, j in enumerate(mapping)):
            exact_mapping = mapping
        else:
            exact_hits, exact_witness, exact_visited = _alignment(predicted, actual, match_states=True)
            visited += exact_visited
            if exact_hits == pn:
                exact_mapping = exact_witness
    connections = _metrics(best, pn, tn)
    discovery = _inventory(predicted, actual, discovered_only=True)
    if not valid:
        for metrics in (connections, inventory, discovery):
            metrics.update(precision=0.0, recall=0.0, f1=0.0)
    return {'metric_version': METRIC_VERSION, 'metric_name': METRIC_NAME, 'valid_final': valid,
            'failure_reason': None if valid else (failure_reason or ('structural_errors' if errors else 'no_valid_final_submission')),
            'structural_errors': errors, 'topology_exact': exact_mapping is not None,
            **{f'connection_{key}': value for key, value in connections.items()},
            'predicted_connections': pn, 'actual_connections': tn, 'inventory_matches': matching_inventory,
            **{f'inventory_{key}': value for key, value in inventory.items()},
            **{f'discovery_{key}': value for key, value in discovery.items()},
            'model_identification': _models(predicted, actual, mapping),
            'unresolved': predicted['unresolved'], 'unknown_count': predicted.get('unknown_count', 0),
            'unknown_wire_endpoints': predicted.get('unknown_wire_endpoints', 0),
            'alignment_candidates_evaluated': visited, 'alignment_global_optimum': valid,
            'pin_alignment': _pin_alignment(predicted, actual, mapping),
            'exact_pin_alignment': _pin_alignment(predicted, actual, exact_mapping) if exact_mapping is not None else None}


def _truth_pin(terminal):
    raw_state = terminal.get('connection_state', terminal.get('insertion_state'))
    hole = terminal.get('hole_id', terminal.get('hole'))
    node = terminal.get('electrical_node') or ''
    external = terminal.get('external')
    if external is None and node.startswith('external:'):
        external = node[len('external:'):].replace(':', '.', 1)
    if raw_state == 'inserted':
        state = 'board_contact'
    elif raw_state in STATES:
        state = raw_state
    elif raw_state is None:
        state = ('board_contact' if hole is not None else 'external' if external is not None else
                 'open' if node == 'open' or node.startswith('open:') else 'unknown')
    else:
        raise ValueError(f'Unrecognized actual terminal state: {raw_state!r}')
    return {'label': terminal['pin'], 'hole': hole, 'external': external, 'connection_state': state}


def true_objects(truth):
    """Convert declared legacy physical placement; do not inspect reference fields."""
    if 'instances' in truth:
        return deepcopy(truth['instances'])
    terms = defaultdict(list)
    for terminal in truth['terminals']:
        terms[terminal['component_or_wire_id']].append(_truth_pin(terminal))
    objects = []
    layout = truth['layout']
    for item in layout['components']:
        ident, kind = item['id'], item['type']
        pins = terms.pop(ident, [])
        obj = {'id': ident, 'category': kind, 'pins': pins}
        if kind in LEGACY_DIP8:
            labels = {label: str(n) for n, label in enumerate(LEGACY_DIP8[kind], 1)}
            for pin in pins:
                pin['label'] = labels.get(pin['label'], pin['label'])
            obj.update(category='ic', package='DIP8', model_id=kind.upper())
        elif kind == 'capacitor' and (item.get('params') or {}).get('polarized') is True:
            for pin in pins:
                pin['label'] = {'p1': '+', 'p2': '-'}.get(pin['label'], pin['label'])
            obj['category'] = 'polarized_capacitor'
        for field in ('package', 'model_id'):
            if field in item:
                obj[field] = item[field]
        objects.append(obj)
    for wire in layout['wires']:
        ident = wire['id']
        objects.append({'id': ident, 'category': 'wire', 'pins': terms.pop(ident, [])})
    if terms:
        raise ValueError('Actual terminals refer to an undeclared layout object')
    return objects
