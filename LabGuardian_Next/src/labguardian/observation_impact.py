"""Measure which currently named connections a proposed contact could change."""

from copy import deepcopy

from .state import INPUT_ERRORS, compile_report


def _named_pairs(graph):
    names = [(item['object'], item['pin']) for item in graph['terminals']]
    return {tuple(sorted((names[a], names[b]))) for a, b in graph['edges']}


class ConnectionImpact:
    """Compile alternatives on a copy. Candidate holes never enter the live scene."""

    def __init__(self, scene, images, *, include_group_contacts=False):
        self.scene = deepcopy(scene)
        self.images = images
        self.locations = {}
        self.cache = {}
        for i, obj in enumerate(self.scene['instances']):
            for j, pin in enumerate(obj['pins']):
                self.locations[obj['id'], pin['label']] = (i, j)
                if not include_group_contacts:
                    pin.pop('hole_candidates', None)
        self.baseline = self._pairs(self.scene)

    def _pairs(self, scene):
        try:
            graph = compile_report(scene, self.images)['graph']
        except INPUT_ERRORS:
            return None
        return _named_pairs(graph) if graph is not None else None

    def for_role(self, ident, role, holes):
        key = ident, role, tuple(sorted(set(holes) & self.images.board.keys()))
        if key in self.cache:
            return self.cache[key]
        changes = set()
        legal_positions = []
        if self.baseline is not None and (ident, role) in self.locations:
            object_index, pin_index = self.locations[ident, role]
            alternative = deepcopy(self.scene)
            pin = alternative['instances'][object_index]['pins'][pin_index]
            old = pin.get('hole')
            pin.pop('hole_candidates', None)
            if not (pin.get('external') or pin.get('connection_state') == 'open'):
                for hole in key[2]:
                    if hole == old:
                        continue
                    pin.update(hole=hole, external=None, connection_state='board_contact')
                    pairs = self._pairs(alternative)
                    if pairs is not None:
                        legal_positions.append(hole)
                        changes.update(pairs ^ self.baseline)
        receipt = {'legal_alternatives': legal_positions, 'affected_named_pairs': sorted(changes)}
        self.cache[key] = receipt
        return receipt

    def summarize(self, ident, role_holes):
        roles = {role: self.for_role(ident, role, holes) for role, holes in sorted(role_holes.items()) if holes}
        pairs = {pair for row in roles.values() for pair in row['affected_named_pairs']}
        return {'affected_named_pair_count': len(pairs), 'roles': roles}

    def for_assignments(self, ident, assignments):
        """Measure named-pair changes across multi-pin package footprint hypotheses."""
        changes = set()
        legal = 0
        if self.baseline is not None:
            for mapping in assignments:
                if not mapping:
                    continue
                alternative = deepcopy(self.scene)
                applied = False
                for role, hole in mapping.items():
                    if hole not in self.images.board or (ident, role) not in self.locations:
                        continue
                    obj_idx, pin_idx = self.locations[ident, role]
                    pin = alternative['instances'][obj_idx]['pins'][pin_idx]
                    if pin.get('external') or pin.get('connection_state') == 'open':
                        continue
                    if pin.get('hole') != hole:
                        pin.update(hole=hole, external=None, connection_state='board_contact')
                        pin.pop('hole_candidates', None)
                        applied = True
                if not applied:
                    continue
                pairs = self._pairs(alternative)
                if pairs is not None:
                    legal += 1
                    changes.update(pairs ^ self.baseline)
        return {'legal_assignments': legal, 'affected_named_pair_count': len(changes),
                'affected_named_pairs': sorted(changes)}

    def disagreement(self, ident, assignments):
        """Compare complete hypotheses for one body against the same board context."""
        graphs = []
        for mapping in assignments:
            alternate = deepcopy(self.scene)
            reserved = set(mapping.values())
            for obj in alternate['instances']:
                for pin in obj['pins']:
                    if pin.get('external') or pin.get('connection_state') == 'open':
                        continue
                    if obj['id'] == ident or pin.get('hole') in reserved:
                        hole = mapping.get(pin['label']) if obj['id'] == ident else None
                        pin.update(hole=hole, connection_state='board_contact' if hole else 'unknown')
            edges = self._pairs(alternate)
            if edges is not None:
                graphs.append(edges)
        return len(set.union(*graphs) - set.intersection(*graphs)) if graphs else 0
