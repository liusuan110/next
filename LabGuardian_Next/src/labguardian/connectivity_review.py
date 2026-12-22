"""Electrical consequences of mutually compatible board assignments, without truth access."""

from collections import defaultdict
from copy import deepcopy
from itertools import combinations

from .compiler import DEFERRED, adapt_for_compiler
from .contact_hypotheses import choose_layouts, optimal_layouts, close_alternatives
from .electrical import compile_nets, normalize
from .observation_impact import _named_pairs
from .state import compilable_copy


def _assignment(layouts):
    return {(layout.object_id, pin): claim['hole']
            for layout in layouts for pin, claim in layout.pins.items()}


def _place(template, holes):
    scene = deepcopy(template)
    for obj in scene['instances']:
        for pin in obj['pins']:
            hole = holes.get((obj['id'], pin['label']))
            if hole:
                pin.update(hole=hole, connection_state='board_contact')
    return scene


def _unverified(obj):
    return ((obj['category'] in DEFERRED and obj.get('polarity_verified') is not True)
            or (obj['category'] == 'ic' and obj.get('pin_identity_verified') is False))


def declared_links(scene, images):
    """Compile named terminals without representative holes or unverified pin roles."""
    strict, _ = adapt_for_compiler(scene)
    for obj in strict['instances']:
        if _unverified(obj):
            for pin in obj['pins']:
                pin.update(hole=None, external=None, connection_state='unknown')
    objects, _ = normalize(strict, images.known, images.board)
    graph = compile_nets(objects, images.board, {t['external'] for t in images.known['terminals']})
    if graph['structural_errors']:
        raise ValueError(f"Invalid electrical alternative: {graph['structural_errors']}")
    return _named_pairs(graph)


class ConnectivityReview:
    """Use the same optimal family for observation planning and electrical publication."""

    def __init__(self, scene, images, endpoints, layouts, exclusive, *, limit=64, check_margin=False):
        solutions, self.complete = optimal_layouts(layouts, exclusive, limit=limit)
        self.count = len(solutions)
        template = compilable_copy(scene, images.board, endpoints)
        self.representative = _place(template, _assignment(solutions[0]))
        self.best = solutions[0]
        self.near = defaultdict(set)
        if not self.complete:
            # The exact leave-one-out tests remain valid even if the family is huge.
            solutions = [choose_layouts(layouts, exclusive)[0]]
        maps = [_assignment(solution) for solution in solutions]
        self.optimal_contacts = maps if self.complete else []
        graphs = [declared_links(_place(template, holes), images) for holes in maps]
        self.stable = set.intersection(*graphs)
        self.variable = set.union(*graphs) - self.stable
        self.groups = {}
        self.choices = {}
        self.impacts = defaultdict(set)
        self.scopes = defaultdict(set)
        if not self.complete:
            return
        if check_margin and len(solutions) == 1:
            # Near-optimal solutions never enter published consensus or tie breaking.
            for _, other in close_alternatives(layouts, exclusive, self.best, images.board):
                alternative = _assignment(other)
                delta = graphs[0] ^ declared_links(_place(template, alternative), images)
                for key in endpoints:
                    if delta and maps[0].get(key) != alternative.get(key):
                        self.near[key].update(delta)
        withheld = {obj['id'] for obj in template['instances'] if _unverified(obj)}
        for key in endpoints:
            holes = {m.get(key) for m in maps}
            if len(holes) > 1:
                self.choices[key] = sorted(holes - {None})
            if None not in holes and key[0] not in withheld:
                groups = {images.board[h] for h in holes}
                if len(groups) == 1:
                    self.groups[key] = (next(iter(groups)), sorted(holes))
        # Keep inclusion-minimal differences for each edge. This removes unrelated
        # ties while retaining ownership swaps and interactions between two bodies.
        witnesses = defaultdict(set)
        for i, j in combinations(range(len(maps)), 2):
            delta = graphs[i] ^ graphs[j]
            if not delta:
                continue
            changed = frozenset(k for k in self.choices if maps[i].get(k) != maps[j].get(k))
            if not changed:
                continue
            for edge in delta:
                witnesses[edge].add(changed)
        for edge, sets in witnesses.items():
            scope = set()
            for keys in sorted(sets, key=len):
                if any(other < keys for other in sets):
                    continue
                for key in keys:
                    self.impacts[key].add(edge)
                scope.update(keys)
            if len({key[0] for key in scope}) > 1 and len(scope) <= 4:
                self.scopes[tuple(sorted(scope))].add(edge)

    def corroborated_wires(self, candidates, initial):
        """Break hole ties only within a proven node assignment, using a real paired sighting."""
        if len(self.optimal_contacts) < 2:
            return []
        by_wire = defaultdict(list)
        for layout in candidates:
            if layout.basis != 'complete_wire_observation' or len(layout.pins) != 2:
                continue
            ident = layout.object_id
            pair = _assignment([layout])
            if not pair.keys() <= self.groups.keys() or not any(k in self.choices for k in pair):
                continue
            if not all(row.get('visual') == 'endpoint_visible' for row in layout.pins.values()):
                continue
            compatible = {i for i, holes in enumerate(self.optimal_contacts)
                          if all(holes.get(k) == h for k, h in pair.items())}
            if compatible and any(k in self.choices and initial.get(k) == h for k, h in pair.items()):
                by_wire[ident].append((layout, compatible))
        # Never stitch together mutually exclusive optima. Keep ambiguous
        # holes provisional in the ledger, even when an observed pair wins.
        unique = [rows[0] for rows in by_wire.values() if len(rows) == 1]
        if not unique or not set.intersection(*(indices for _, indices in unique)):
            return []
        return [layout for layout, _ in unique]

    def report(self, scene, images):
        physical = declared_links(scene, images)
        if not physical <= self.stable:
            raise ValueError('Committed contacts disagree with the optimal family')
        return {'basis': 'all_optimal_assignments' if self.complete else 'certified_contacts_only',
                **({'close_competitors': [{'key': k, 'affected_links': sorted(v)}
                                           for k, v in sorted(self.near.items()) if v]} if self.near else {}),
                'complete': self.complete, 'assignments_examined': self.count,
                'named_links': sorted(self.stable), 'additional_links': sorted(self.stable - physical),
                'variable_links': sorted(self.variable) if self.complete else None,
                'group_contacts': [{'object_id': owner, 'pin': pin, 'node': node, 'holes': holes}
                                   for (owner, pin), (node, holes) in sorted(self.groups.items())],
                'joint_scopes': [{'keys': keys, 'affected_links': sorted(links)}
                                 for keys, links in sorted(self.scopes.items())]}
