"""Reconcile visual claims before writing board contacts."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from .visual_evidence import EvidenceBook


ENDPOINT_VISUAL = {'endpoint_visible', 'bends_into_hole'}


def supports_hole(claim):
    return bool(claim['hole'] and (claim['visual'] in ENDPOINT_VISUAL or
                (claim['visual'] == 'metal_continues' and claim.get('passed_hole') not in (None, claim['hole']))))


def assign_contacts(options):
    """Find the best collision-free assignment and identify any equally supported alternatives."""
    pins = list(options)
    holes = sorted({hole for choices in options.values() for hole in choices if hole is not None})
    weights = np.full((len(pins), len(holes) + len(pins)), -1_000_000, dtype=int)
    for i, key in enumerate(pins):
        for j, hole in enumerate(holes):
            if hole in options[key]:
                weights[i, j] = options[key][hole]
        weights[i, len(holes) + i] = 0
    rows, columns = linear_sum_assignment(weights, maximize=True)
    best = weights[rows, columns].sum()
    ambiguous = set()
    for i, j in zip(rows, columns, strict=True):
        score = weights[i, j]
        weights[i, j] = -1_000_000
        alt_rows, alt_cols = linear_sum_assignment(weights, maximize=True)
        if weights[alt_rows, alt_cols].sum() == best:
            ambiguous.add(pins[i])
        weights[i, j] = score
    return {pins[i]: holes[j] if j < len(holes) else None
            for i, j in zip(rows, columns, strict=True)}, ambiguous


def review_priority(groups):
    """A public schematic hint supplies priorities, and is kept out of contact evidence."""
    if not isinstance(groups, list) or any(
        not isinstance(group, list) or len(group) < 2 or any(
            not isinstance(endpoint, list) or len(endpoint) != 2
            or any(not isinstance(value, str) or not value for value in endpoint) for endpoint in group
        ) for group in groups
    ):
        raise ValueError('review_topology_hint must be a list of groups of [object_id, pin] pairs')
    priority = defaultdict(int)
    valid_groups = {tuple(sorted({tuple(endpoint) for endpoint in group})) for group in groups}
    for group in valid_groups:
        for endpoint in group:
            priority[endpoint] += len(group) - 1
    return priority


class ContactReview:
    def __init__(self, run):
        self.run = run
        self.history = defaultdict(list)
        self.retired = defaultdict(list)
        self.final = {}
        self.reviewed = set()
        self.joint = None
        self.joint_tried = set()
        self.requests = set()
        self.wires = {}
        self.probes = {}
        self.terminal_review = getattr(getattr(run, 'policy', None), 'terminal_review', False)
        self.joint_abstentions = set()
        self.global_mode = getattr(getattr(run, 'policy', None), 'global_review', False)
        self.structured = getattr(getattr(run, 'policy', None), 'evidence_hypotheses', False)
        self.component_claims = defaultdict(list)
        self.book = EvidenceBook() if getattr(getattr(run, 'policy', None), 'evidence_graph', False) else None

    def record(self, key, claim, geometry=(), *, guide=None, origin=None):
        image = claim['image_id']
        view = self.run.state.frames[image]['view_id'] if image else None
        geom = next((row for row in geometry if row['hole'] == claim['hole']), {})
        path = geom.get('per_view', {}).get(view, {})
        row = {**claim, 'view': view, 'geometry': path, 'path_qualified': geom.get('qualified', False)}
        if guide:
            row['guide'] = guide
        if row not in self.history[key]:
            self.history[key].append(row)
        if self.book is not None:
            self.book.add('judgment', key[0], {'pin': key[1], **row}, origin)

    def retire(self, key):
        if self.structured:
            self.component_claims.pop(key[0], None)
        self.retired[key].extend(self.history.pop(key, ()))
        self.final.pop(key, None)
        self.reviewed.discard(key)

    def record_component_claims(self, claims):
        """Retain relationships from one validated response alongside its endpoint claims."""
        if not self.structured:
            return
        components = defaultdict(dict)
        for (ident, pin), claim in claims.items():
            if claim['hole']:
                components[ident][pin] = dict(claim)
        for ident, pins in components.items():
            holes = {claim['hole'] for claim in pins.values()}
            if len(pins) > 1 and len(holes) == len(pins) and pins not in self.component_claims[ident]:
                self.component_claims[ident].append(pins)

    def candidates(self, key):
        claims = defaultdict(dict)
        for row in self.history.get(key, ()):
            if not supports_hole(row):
                continue
            corroborated = (row['path_qualified'] and not row['geometry'].get('metal_past_hole')
                            and row['geometry'].get('visibility') == 'shaft_visible'
                            and max(row['geometry'].get('descent', 0), row['geometry'].get('distal', 0)) >= .5)
            view = row['view']
            prior = claims[row['hole']].get(view)
            if prior is None or (corroborated and not prior[0]):
                claims[row['hole']][view] = (corroborated, row)
        valid = {hole: (4 * len(views) + 2 * any(value[0] for value in views.values()),
                        max(views.values(), key=lambda value: value[0])[1])
                 for hole, views in claims.items()}
        for hole, (weight, candidate) in self.probes.get(key, {}).items():
            if weight > valid.get(hole, (0,))[0]:
                valid[hole] = weight, candidate
        matches = {}
        for hole, weight, candidate in self._wire_sites(key):
            if hole not in matches or weight > matches[hole][0]:
                matches[hole] = weight, candidate
        for hole, (weight, candidate) in matches.items():
            if hole in valid:
                visual_weight, claim = valid[hole]
                bonus = weight
                if self.book is not None:
                    optical = set(claims[hole])
                    measurements = {item['view'] for item in candidate['wire_support']['observations']}
                    bonus = weight if measurements - optical else 0
                    if self.terminal_review and self.wires[key[0]].get('kind') == 'external_lead':
                        # Correlated optical and tool evidence sets a floor, not two full votes.
                        bonus = max(0, weight - visual_weight) + int(
                            any(item['view'] not in optical and item['kind'] != 'jacket_end'
                                for item in candidate['wire_support']['observations']))
                valid[hole] = (visual_weight + bonus, {**claim, 'wire_support': candidate['wire_support']})
            elif candidate['standalone'] and mirror_visible(self.run.state, candidate['image_id'], hole):
                valid[hole] = (weight, candidate)
        return valid

    def enforce_wire_paths(self, chosen, candidates, occupied=None):
        """Reject RGB-assisted end combinations that no observed physical path supports."""
        if not self.global_mode:
            return set()
        occupied = occupied or {}
        withheld = set()
        for ident, wire in self.wires.items():
            paths = {frozenset(row['holes']) for row in wire.get('pairs', ())}
            keys = [(ident, role) for role in wire['roles']]
            if not paths or len(keys) != 2 or not any(key in chosen for key in keys):
                continue
            holes = [chosen.get(key, occupied.get(key)) for key in keys]
            if None in holes or frozenset(holes) in paths:
                continue
            for key, hole in zip(keys, holes):
                option = candidates.get(key, {}).get(hole)
                if key in chosen and option and option[1].get('evidence_origin') == 'rgb_geometry':
                    chosen[key] = None
                    withheld.add(key)
        return withheld

    def record_wire(self, ident, roles, evidence, image_ids):
        """Store measurements and delivered frames separately from model judgments."""
        previous = self.wires.get(ident, {})
        self.wires[ident] = {**evidence, 'roles': roles,
                             'images': tuple(dict.fromkeys([*image_ids, *previous.get('images', ())]))}
        if self.book is not None:
            self.book.add('wire_measurement', ident, evidence)

    def measure_terminal(self, obj):
        """Populate the same contact pool before planning and after body relocation."""
        if not self.terminal_review:
            return
        ident = obj['id']
        roles = tuple(p['label'] for p in obj['pins'] if not p.get('external')
                      and p.get('connection_state') != 'open')
        if len(roles) != 1:
            return
        tools = self.run.observation_tools
        frames = self.run.state.frames
        originals = sorted(self.run.original_ids & frames.keys())
        if (getattr(self.run, 'config', {}).get('formal_trace') and
                (obj['category'] == 'scope_probe' or
                 (obj['category'] == 'wire' and any(p.get('external') for p in obj['pins'])))):
            self.run.terminal_measurements += 1
        if obj['category'] == 'wire' and any(p.get('external') for p in obj['pins']):
            self.record_wire(ident, roles, tools.wire_evidence(ident), originals)
        elif obj['category'] == 'scope_probe':
            key = ident, roles[0]
            proof = tools._contact_proof(obj) or {}
            self.book.add('probe_measurement', ident, proof)
            options = self.probes[key] = {}
            for item in proof.get('pair', ()):
                hole = item['hole']
                observations = sorted(set(item.get('path_observations', ())).intersection(originals))
                views = sorted({frames[obs]['view_id'] for obs in observations})
                image = next((obs for obs in observations if mirror_visible(self.run.state, obs, hole)), None)
                if not image or len(views) < 2 or not item.get('unique_axis'):
                    continue
                options[hole] = (5 + int(bool(item.get('points'))), {
                    'hole': hole, 'image_id': image, 'views': views, 'standalone': True,
                    'evidence_origin': 'probe_axis_projection', 'path_observations': observations})

    def _wire_sites(self, key):
        wire = self.wires.get(key[0])
        if not wire or key[1] not in wire['roles']:
            return
        rows = []
        for row in wire.get('terminals', ()):
            observations = row['observations']
            kinds = {item['kind'] for item in observations}
            metal = len({item['view'] for item in observations if item['kind'] == 'metal_endpoint'})
            aligned = len({item['view'] for item in observations if item['kind'] == 'aligned_jacket'})
            evidence = ('metal_endpoint' if metal else 'multiview_aligned_jacket' if aligned > 1
                        else 'aligned_jacket' if aligned else 'jacket_end')
            # One constrained jacket tip can resolve a scoped abstention after both owners
            # have been reviewed. A raw color tail never replaces an unobserved contact.
            standalone = bool(metal or aligned > 1 or (aligned and key in self.joint_abstentions))
            weight = 5 + min(metal, 2) if metal else 5 if aligned > 1 else 2 if aligned else 1
            if self.terminal_review and metal:
                paired = any(hit.get('paired_mouth') for hit in observations)
                anchored = any(hit.get('direct_public_anchor') and hit['kind'] == 'metal_endpoint'
                               for hit in observations)
                # A single indirect track is provisional. Independent cameras can overrule it.
                weight = 7 if metal > 1 else 5 + int(paired or anchored)
            if kinds:
                rows.append((row['hole'], weight, standalone, evidence, observations))
        pairs = defaultdict(list)
        for row in wire.get('pairs', ()):
            pairs[tuple(row['holes'])].append(row)
        for pair, observations in pairs.items():
            choices = []
            for order in (pair, pair[::-1]):
                mapped = dict(zip(wire['roles'], order, strict=True))
                score = sum(len({hit['view'] for hit in self.history.get((key[0], pin), ())
                                 if hit['hole'] == hole and supports_hole(hit)}) for pin, hole in mapped.items())
                choices.append((score, mapped[key[1]]))
            views = {row['view'] for row in observations}
            if self.global_mode:
                # Each camera must support this same pair and a reciprocal body match.
                views = {row['view'] for row in observations for side in row.get('bidirectional_witness_views', ())
                         if any(other['view'] == side and row['view'] in other.get('bidirectional_witness_views', ())
                                for other in observations)}
            if choices[0][0] == choices[1][0]:
                if choices[0][0] or len(views) < 2:
                    continue
                # The endpoints of a plain two-hole jumper are interchangeable.
                hole = choices[0][1]
            else:
                hole = max(choices)[1]
            rows.append((hole, 5 if len(views) > 1 else 2, len(views) > 1,
                         'multiview_track_pair' if len(views) > 1 else 'single_view_track_pair', observations))
        for hole, weight, standalone, kind, observations in rows:
            measured = None
            if self.terminal_review and wire.get('kind') == 'external_lead':
                source = 'aligned_jacket' if kind == 'multiview_aligned_jacket' else kind
                measured = {hit['view'] for hit in observations if hit['kind'] == source}
            image = next((image for image in wire['images']
                          if mirror_visible(self.run.state, image, hole) and
                          (measured is None or self.run.state.frames[image]['view_id'] in measured)), None)
            if measured is not None and not image:
                continue
            yield hole, weight, {'hole': hole, 'image_id': image, 'evidence_origin': 'rgb_geometry',
                                 'standalone': standalone, 'wire_support': {'kind': kind, 'observations': observations}}

    def occupied(self):
        return {(obj['id'], pin['label']): pin['hole'] for obj in self.run.state.current['instances']
                for pin in obj['pins'] if pin.get('hole') and not pin.get('external')}

    def settle(self, attempt, keys, *, allow_joint=True):
        """Expand to the entire competition, then write it as a single state revision."""
        current = self.occupied()
        candidate_keys = set(self.history) | {(owner, pin) for owner, wire in self.wires.items() for pin in wire['roles']}
        visual = {key: self.candidates(key) for key in candidate_keys}
        scope = set(keys)
        while True:
            sites = {hole for key in scope for hole in visual.get(key, ())}
            sites.update(current[key] for key in scope if key in current)
            neighbors = {key for key, hole in current.items() if hole in sites}
            neighbors.update(key for key, options in visual.items() if sites.intersection(options))
            if neighbors <= scope:
                break
            scope.update(neighbors)
        options = {key: {hole: value[0] for hole, value in visual.get(key, {}).items()} for key in sorted(scope)}
        for key in scope - set(keys):
            if key in current:
                options[key].setdefault(current[key], 1)
        chosen, ambiguous = assign_contacts(options)
        incompatible = self.enforce_wire_paths(chosen, visual, current)
        unsupported_displacement = {key for key in scope - set(keys) if key in current and (
            chosen[key] is None or (not visual.get(key) and current[key] != chosen[key]))}
        fingerprint = tuple((key, tuple(sorted(options[key]))) for key in options)
        if self.global_mode:
            fingerprint += tuple((key, tuple(sorted({
                (str(row.get('hole')), str(row.get('view'))) for row in self.history.get(key, ())
            }))) for key in options)
        if ambiguous or unsupported_displacement or incompatible:
            if allow_joint and fingerprint not in self.joint_tried and len(scope) <= 8:
                self.joint_tried.add(fingerprint)
                self.joint = {'keys': tuple(options), 'holes': sorted({h for row in options.values() for h in row}),
                              'reason': 'competing_endpoints' if len(scope) > 1 else 'contradictory_views'}
                return {'status': 'observed', 'action': 'schedule_joint_contact_review', **self.joint}
            return {'status': 'inconclusive', 'action': 'unresolved_contact_competition'}
        decisions = {}
        for key, hole in chosen.items():
            if key not in keys and current.get(key) == hole and hole not in visual.get(key, {}):
                continue
            decisions[key] = visual[key][hole][1] if hole is not None else {'hole': None, 'image_id': None}
        return self.write(attempt, decisions)

    def write(self, attempt, decisions):
        if not decisions:
            return {'status': 'unchanged', 'contact_decisions': []}
        edits = [{'object_id': ident, 'pin': pin, 'image_id': row['image_id'],
                  **({'hole_id': row['hole']} if row['hole'] is not None else {'state': 'unknown'})}
                 for (ident, pin), row in decisions.items()]
        result = self.run.apply_tool(2 * attempt, 'commit_contacts', {'edits': edits})
        if result['status'] in ('applied', 'unchanged'):
            self.final.update(decisions)
            result['contact_decisions'] = [{'object_id': ident, 'pin': pin, **row}
                                           for (ident, pin), row in decisions.items()]
        return result

    def repeated(self, request):
        joint = request.get('joint_contact_review') or {}
        target = request.get('current_target') or {}
        inputs = (target.get('object_id'), tuple(target.get('pins', ())),
                  tuple(tuple(key) for key in joint.get('keys', ())),
                  tuple((row['frame']['view_id'], row['content_rgb_sha256'],
                         row.get('marked_sha256')) for row in request['images']),
                  bool(request.get('comparison') or request.get('side_comparison')),
                  request.get('correction'))
        if self.global_mode:
            guides = tuple((pin, tuple(row['hole'] for row in rows))
                           for pin, rows in sorted(request.get('candidates_by_pin', {}).items()))
            inputs += (guides, tuple(joint.get('candidate_holes', ())))
        repeated = inputs in self.requests
        self.requests.add(inputs)
        return repeated


def mirror_visible(state, image, hole):
    return bool(image and image in state.frames and state._hole_visible_in_frame(state.frames[image], hole) is not None)
