"""Prioritize new visual evidence against the state of the whole breadboard."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist

from .contact_review import assign_contacts, mirror_visible, review_priority, supports_hole
from .observation_impact import ConnectionImpact
from .sequential_review import PACKAGE_CATEGORIES
from .state import compilable_copy, compile_report, contacts


@dataclass(frozen=True)
class ObservationTask:
    object_id: str
    pins: tuple
    view: str | None
    kind: str
    affected_links: int
    reasons: tuple

    def public(self):
        return {'object_id': self.object_id, 'pins': self.pins, 'view_id': self.view,
                'kind': self.kind, 'affected_named_links': self.affected_links, 'reasons': self.reasons}


class BoardReview:
    fixed_schedule = False

    def __init__(self, controller):
        self.controller = controller
        self.run = controller.run
        self.evidence = controller.contact_review
        self.terminal_review = self.evidence.terminal_review and not self.run.config.get('passive_review_targets')
        self.risks = None
        self.stop_blockers = []
        self.initial = self.evidence.occupied()
        self.observed = defaultdict(set)
        self.attempted = set()
        self.visits = Counter()
        self.independent = {}
        self.completed = Counter()
        self.archived_misses = Counter()
        self.finalized = False
        self.retained_identities = set()
        self.assignment_ties = set()
        self.rebound_views = set()
        self.direct_views = defaultdict(set)
        self.complements = {}
        self.open_questions = defaultdict(set)
        self.joint_waiting = {}
        self.connectivity = None
        self._layout_key = None
        self.deferrals = {}
        self.disputes = defaultdict(set)
        self.identity_conflicts = {}
        self.opening_poses = {}
        self.generated = []
        self.task = None
        self.preferred = None
        self.fixed_schedule = self.run.config.get('fixed_schedule', False)
        self.cursor = None
        self.schedule_log = []
        self.identity_alerts = getattr(self.run, 'identity_alerts', [])
        self.public_priority = review_priority(self.run.config.get('review_topology_hint', []))
        if self.evidence.book is not None:
            self.evidence.book.add('initial_hypotheses', None, self.run.state.current)
            self.evidence.book.add('registered_bodies', None, self.run.state.sources)
            registry = getattr(self.run, 'opening_registry', {})
            self.evidence.book.add('opening_identity', None, registry)

    def _analyze(self, layouts, exclusive):
        from .connectivity_review import ConnectivityReview

        # A change in a candidate's image citation alone does not change the feasible graphs.
        signature = (self.run.state.version, tuple(sorted(exclusive)), tuple(
            (row.object_id, row.weight, row.basis,
             tuple(sorted((pin, claim['hole']) for pin, claim in row.pins.items()))) for row in layouts))
        if self._layout_key != signature:
            self.connectivity = ConnectivityReview(self.run.state.current, self.run.images, self.endpoints(),
                                                   layouts, exclusive, check_margin=self.terminal_review)
            self._layout_key = signature
        if self.terminal_review:
            self.risks = self._review_risks(self.connectivity)
        return self.connectivity

    def _review_risks(self, graph):
        """Audit the global proposal, not the stale occupied holes in the opening."""
        from .contact_hypotheses import _lead_measurements

        registry = getattr(self.run, 'opening_registry', {})
        ready = {r['object_id'] for r in registry.get('identity_readiness', ())
                 if not r.get('needs_repair') and r['status'] == 'two_view_surfaces_recorded'}
        contested = {ident for pair in self.identity_holds() for ident in pair}
        owners = {obj['id']: obj for obj in self.run.state.current['instances']}
        selected = {layout.object_id: layout for layout in graph.best}
        risks = {}
        for key in self.endpoints():
            owner, pin = key
            layout = selected.get(owner)
            row = layout.pins.get(pin) if layout else None
            obj = owners[owner]
            category = obj['category']
            external = category == 'wire' and any(p.get('external') for p in obj['pins'])
            if owner in contested or (not external and owner not in ready):
                risks[key] = 'identity_uncertainty'
                continue
            if not row or key not in graph.groups or key in graph.choices:
                risks[key] = 'unresolved_assignment'
                continue
            hole = row['hole']
            observed = [hit for hit in self.evidence.history.get(key, ()) if supports_hole(hit)]
            votes = {hit['view'] for hit in observed if hit['hole'] == hole}
            if graph.near.get(key):
                risks[key] = 'close_electrical_competition'
            elif key in self.complements or self.open_questions.get(key):
                risks[key] = 'pending_comparison'
            elif len(votes) >= 2 and not any(
                    len({r['view'] for r in observed if r['hole'] == other}) >= len(votes)
                    for other in {r['hole'] for r in observed} - {hole}):
                continue
            elif any(hit['hole'] != hole for hit in observed):
                risks[key] = 'visual_disagreement'
            elif external:
                support = row.get('wire_support', {})
                traced = {hit['view'] for hit in support.get('observations', ())
                          if hit['kind'] in ('metal_endpoint', 'aligned_jacket')}
                if len(traced | votes) < 2:
                    risks[key] = 'unverified_external_endpoint'
            elif category == 'scope_probe':
                if hole not in self.evidence.probes.get(key, {}):
                    risks[key] = 'unverified_probe_tip'
            elif category == 'wire':
                paths = self.evidence.wires.get(owner, {}).get('spatial_pairs', ())
                if (len(paths) != 1 or len(set(paths[0]['identity_views'])) < 2
                        or set(paths[0]['holes']) != {p['hole'] for p in layout.pins.values()}):
                    risks[key] = 'unverified_wire_path'
            elif category == 'ic':
                pose = self.opening_poses.get(owner, {})
                if not pose or pose['nominal_holes'].get(pin) != hole:
                    risks[key] = 'package_disagreement'
                elif self.initial.get(key) != hole and not votes:
                    risks[key] = 'unreviewed_package_change'
            elif owner in self.controller.initial_passive_holes:
                if {h for h, _, _ in _lead_measurements(self, key)} != {hole}:
                    risks[key] = 'lead_path_uncertain'
            elif not row.get('whole_package_pose'):
                risks[key] = 'insufficient_evidence'
        return risks

    def update_reasoning(self):
        from .contact_hypotheses import component_hypotheses

        exclusive = self.identity_holds()
        layouts = component_hypotheses(self, exclusive)
        analysis = self._analyze(layouts, exclusive)
        by_owner = defaultdict(list)
        for row in sorted(layouts, key=lambda row: -row.weight):
            if len(by_owner[row.object_id]) < 8:
                by_owner[row.object_id].append({pin: claim['hole'] for pin, claim in row.pins.items()})
        return analysis.representative, by_owner

    def endpoints(self):
        selected = self.run.config.get('passive_review_targets')
        return {(obj['id'], pin['label']): pin for obj in self.run.state.current['instances']
                if selected is None or obj['id'] in selected
                for pin in obj['pins'] if not pin.get('external') and pin.get('connection_state') != 'open'}

    def identity_region(self, ident):
        return tuple(sorted((row['view_id'], tuple(row['rect_native'])) for row in self.run.state.sources
                            if row['object'] == ident))

    def observed_for(self, key):
        return self.observed[key, self.identity_region(key[0])]

    def conflicts(self):
        physical, _ = contacts(self.run.state.current, self.run.images.board)
        for hole, keys in physical.items():
            self.disputes[hole].update(keys)
        for hole, row in self.run.rejected_hole_conflicts.items():
            self.disputes[hole].update(tuple(key) for key in row['endpoints'])
        # Shared credible alternatives are potential conflicts even before either is written.
        candidates = defaultdict(set)
        for key in self.endpoints():
            for hole in self.evidence.candidates(key):
                candidates[hole].add(key)
        for key, hole in self.evidence.occupied().items():
            if hole in candidates:
                candidates[hole].add(key)
        competing = {hole: keys for hole, keys in candidates.items() if len(keys) > 1}
        for hole, keys in physical.items():
            competing.setdefault(hole, set()).update(keys)
        for hole, keys in competing.items():
            self.disputes[hole].update(keys)
        return competing

    def identity_holds(self):
        history = self.evidence.history
        registered = set(self.controller.categories)
        active = {}
        for row in self.identity_alerts:
            pair = tuple(row['objects'])
            if not set(pair) <= registered:
                continue
            a, b = pair
            shared = {first['hole'] for (ident, _), claims in history.items() if ident == a
                      for first in claims if supports_hole(first)
                      for (other, _), rivals in history.items() if other == b
                      for second in rivals if supports_hole(second) and first['hole'] == second['hole']}
            rebound = (a in self.controller.passive_relocations or b in self.controller.passive_relocations)
            distinct_contacts = all(any(len({hit['view'] for hit in claims if supports_hole(hit)}) >= 2
                                        for (ident, _), claims in history.items() if ident == owner)
                                    for owner in pair)
            released = rebound and distinct_contacts and not shared
            possible = not released and (row.get('corroborated', False) or bool(shared))
            self.identity_conflicts[pair] = {**row, 'shared_visual_contacts': sorted(shared),
                'status': 'mutually_exclusive' if possible else 'separated_after_relocalization' if released
                else 'requires_identity_review'}
            if possible:
                active[pair] = self.identity_conflicts[pair]
        return active

    def _withheld(self):
        held = {ident for pair in self.identity_holds() for ident in pair if ident not in self.retained_identities}
        return {key for key in self.endpoints() if key[0] in held}

    def ledger(self, *, final=False):
        competing = {key for keys in self.conflicts().values() for key in keys}
        withheld = self._withheld()
        rows = {}
        for key, pin in self.endpoints().items():
            ident, _ = key
            hole = pin.get('hole')
            decision = self.evidence.final.get(key, {})
            independent = self.independent.get(key) == self.identity_region(ident)
            views = self.observed_for(key)
            alternatives = self.evidence.candidates(key)
            historical = self.evidence.history.get(key, ())
            corroborating = {row['view'] for row in historical if supports_hole(row) and row['hole'] == hole}
            dissenting = {row['hole'] for row in historical if supports_hole(row) and row['hole'] != hole}
            margin = alternatives.get(hole, (0,))[0] - max(
                (weight for option, (weight, _) in alternatives.items() if option != hole), default=0)
            comparison_waiting = key in self.complements or bool(self.open_questions[key])
            # A losing hypothesis is historical, not an active dispute, once independent evidence separates it.
            competition = key in competing and (not independent or margin < 3 or len(corroborating) < 2)
            if key in withheld or competition or (dissenting and margin < 3):
                status = 'contested'
            elif (hole and decision.get('hole') == hole and (independent or decision.get('standalone'))
                  and not comparison_waiting and margin > 0):
                status = 'trusted'
            elif self.deferrals.get(key):
                status = 'deferred'
            elif not views:
                status = 'unobserved'
            else:
                status = 'insufficient'
            if final and status != 'trusted':
                terminal_status = 'unresolved'
            else:
                terminal_status = status
            rows[key] = {'object_id': ident, 'pin': key[1], 'status': terminal_status,
                         'last_review_status': status, 'initial_hole': self.initial.get(key),
                         'hole': hole, 'observed_views': sorted(views), 'independent_observation': independent,
                         'candidate_holes': sorted(alternatives), 'identity_held': key in withheld,
                         **({'deferrals': self.deferrals[key]} if key in self.deferrals else {})}
            if self.evidence.structured:
                from .contact_hypotheses import confidence
                endpoint_status = confidence(self.evidence, key, hole, decision)
                if ((not self.finalized and status == 'contested') or key in withheld
                        or key in self.assignment_ties):
                    endpoint_status = 'contested'
                weight = alternatives.get(hole, (0,))[0]
                rows[key].update(
                    status=endpoint_status, needs_review=(endpoint_status in ('contested', 'unknown')
                                                         if self.finalized else status != 'trusted'),
                    supported_provisional=endpoint_status == 'provisional' and weight >= 6,
                    decision_source=decision if decision.get('hole') == hole and hole else
                        {'hole': hole, 'evidence_origin': 'S0'} if hole else None,
                    completed_observations=self.completed[key], missing_archived_replies=self.archived_misses[key],
                    evidence_frames=sorted({row['image_id'] for row in historical
                                            if row['image_id'] and supports_hole(row)}))
                if self.finalized and self.connectivity and key in self.connectivity.groups:
                    node, holes = self.connectivity.groups[key]
                    rows[key].update(consensus_node=node, optimal_holes=holes)
                if self.risks is not None:
                    rows[key].update(needs_review=key in self.risks, review_reason=self.risks.get(key))
                    if self.finalized and key in self.risks and endpoint_status == 'confirmed':
                        rows[key]['status'] = 'provisional'
        return rows

    def pending(self, ledger=None):
        result = defaultdict(list)
        for (ident, pin), row in (self.ledger() if ledger is None else ledger).items():
            if row.get('needs_review', row['status'] != 'trusted'):
                result[ident].append(pin)
        return dict(result)

    def _hypotheses(self, key):
        rows = self.evidence.candidates(key)
        holes = sorted(rows, key=lambda hole: (-rows[hole][0], hole))
        lead = self.controller.passive_sessions.get(key[0])
        if lead:
            holes.extend(row['hole'] for row in lead.observation.ends[key[1]]['candidates'][:4])
        package = self.controller.package_guides.get(key[0], {})
        nominal = self.opening_poses.get(key[0], {}).get('nominal_holes', {})
        if key[1] in nominal:
            holes.append(nominal[key[1]])
        holes.extend(row['holes'][key[1]] for row in package.get('orientation_groups', ())
                     if key[1] in row['holes'])
        for hole in (self.evidence.occupied().get(key), self.initial.get(key)):
            if hole:
                holes.append(hole)
        return list(dict.fromkeys(holes))[:5]

    def coverage_remaining(self):
        return any(not self.direct_views[key, self.identity_region(key[0])]
                   for key in self.endpoints() if not self.evidence.final.get(key, {}).get('standalone'))

    def _view_value(self, ident, hypotheses, view):
        """Estimate whether this camera can separate candidates and trace their leads."""
        positions = {row['hole_id']: row['xy'] for row in self.run.images.projected[view]}
        sources = [source for source in self.run.state.sources if source['view_id'] == view]
        pitch = self.run.observation_tools.projection.pitches[view]
        score = float(any(row['object'] == ident for row in sources))
        for pin, holes in hypotheses.items():
            visible = {}
            for hole in holes:
                if hole not in positions:
                    continue
                x, y = positions[hole]
                if any(source['object'] != ident and source['rect_native'][0] < x < source['rect_native'][2]
                       and source['rect_native'][1] < y < source['rect_native'][3] for source in sources):
                    continue
                visible[hole] = x, y
            if visible:
                score += len(visible) / max(1, len(holes))
            separations = [dist(a, b) / pitch for first, a in visible.items() for second, b in visible.items()
                           if self.run.images.board[first] != self.run.images.board[second]]
            if separations:
                score += min(1, min(separations))
            paths = self.evidence.book.passive.get(ident, {}).get(pin, ())
            score += max((row.get('per_view', {}).get(view, {}).get('distal', 0)
                          for row in paths if row['hole'] in visible), default=0)
        return score

    def settled(self):
        """Skip further requests only for a unique, fully covered and corroborated layout.

        Free probe tips and public instrument leads have no second board endpoint.
        Unchanged priors for those remain explicitly provisional in the audit.
        """
        from .contact_hypotheses import choose_layouts, component_hypotheses, _lead_measurements

        if self.terminal_review:
            self.update_reasoning()
            graph = self.connectivity
            registry = getattr(self.run, 'opening_registry', {})
            blockers = [row for row in registry.get('physical_inventory', ()) if row['action'] == 'unresolved']
            self.stop_blockers = [reason for reason, present in (
                ('unresolved_bodies', blockers), ('discovery_issues', registry.get('discovery_issues')),
                ('empty_board', not self.endpoints()), ('incomplete_optimum', not graph.complete),
                ('competing_layouts', graph.variable or graph.choices),
                ('pending_comparison', self.joint_waiting), ('identity_competition', self.identity_holds()),
                ('rejected_holes', self.run.rejected_hole_conflicts),
                ('identity_alert', any(r['status'] == 'requires_identity_review'
                                       for r in self.identity_conflicts.values()))) if present]
            self.evidence.book.add('review_risk', None, dict(
                pending=[dict(key=key, reason=reason) for key, reason in sorted(self.risks.items())],
                unresolved_bodies=blockers, complete=graph.complete, blockers=self.stop_blockers))
            if self.risks or self.stop_blockers:
                return False
            self.evidence.book.add('evidence_converged', None, dict(endpoints=len(self.endpoints()),
                                   basis='unique_assignment_with_endpoint_support'))
            return True

        if (self.evidence.book is None or not self.run.policy.assume_board_inserted
                or self.run.policy.fixed_view or self.run.config.get('passive_review_targets') is not None
                or self.complements or any(self.open_questions.values()) or self.joint_waiting
                or self.conflicts() or self.identity_holds() or self.identity_alerts):
            return False
        registry = getattr(self.run, 'opening_registry', {})
        ready = {row['object_id'] for row in registry.get('identity_readiness', ())
                 if not row.get('needs_repair') and row['status'] == 'two_view_surfaces_recorded'}
        if (not ready or registry.get('physical_inventory') or registry.get('discovery_issues')
                or getattr(self.run, 'rejected_hole_conflicts', {})):
            return False
        endpoints = self.endpoints()
        if not endpoints or not endpoints.keys() <= self.initial.keys():
            return False
        proposals = component_hypotheses(self, {})
        graph = self._analyze(proposals, {})
        if (not graph.complete or graph.variable or graph.choices or graph.impacts
                or not endpoints.keys() <= graph.groups.keys()):
            return False
        selected, tied = choose_layouts(proposals, {})
        resolved = {(layout.object_id, pin): row for layout in selected for pin, row in layout.pins.items()}
        if tied or resolved.keys() != endpoints.keys():
            return False
        provisional, corrected = [], []
        for obj in self.run.state.current['instances']:
            owner, category = obj['id'], obj['category']
            keys = [(owner, pin['label']) for pin in obj['pins'] if (owner, pin['label']) in endpoints]
            if not keys:
                continue
            external = category == 'wire' and any(p.get('external') for p in obj['pins'])
            if not external and owner not in ready:
                return False
            for key in keys:
                row = resolved[key]
                hole = row['hole']
                if any(supports_hole(hit) and hit['hole'] != hole for hit in self.evidence.history.get(key, ())):
                    return False
                if external or category == 'scope_probe':
                    if hole != self.initial[key] or self.evidence.wires.get(owner, {}).get('external_overlap'):
                        return False
                    provisional.append(key)
                elif category == 'wire':
                    if (row.get('evidence_origin') != 'spatial_jumper' or len(set(row['identity_views'])) < 2
                            or len(self.evidence.wires[owner]['spatial_pairs']) != 1
                            or {self.initial[k] for k in keys} != {resolved[k]['hole'] for k in keys}):
                        return False
                elif category == 'ic':
                    pose = self.opening_poses.get(owner, {})
                    if (not pose.get('marked_end') or pose['nominal_holes'].get(key[1]) != hole
                            or hole != self.initial[key]):
                        return False
                elif owner in self.controller.initial_passive_holes:
                    if {h for h, _, _ in _lead_measurements(self, key)} != {hole}:
                        return False
                    if hole != self.initial[key]:
                        corrected.append(key)
                else:
                    return False
        if len(provisional) == len(endpoints):
            return False
        self.evidence.book.add('evidence_converged', None, dict(
            endpoints=len(endpoints), unchanged_provisional=provisional, measured_corrections=corrected))
        return True

    def unconfirmed_track(self, ident):
        """A synthetic track has no independent body witness until corroborated."""
        registry = getattr(self.run, 'opening_registry', {})
        assignment = registry.get('body_assignments', {}).get(ident, {})
        if assignment.get('basis') != 'physical_track' or assignment.get('previous'):
            return False
        wire = self.evidence.wires.get(ident, {})
        if any(path.get('identity_views') for path in wire.get('spatial_pairs', ())):
            return False
        return not any(supports_hole(hit) for pin in ('1', '2')
                       for hit in self.evidence.history.get((ident, pin), ()))

    def _task_options(self):
        ledger = None if self.terminal_review else self.ledger()
        held = self._withheld()
        impact = ConnectionImpact(compilable_copy(self.run.state.current, self.run.images.board, held), self.run.images)
        graph_options = {}
        if self.evidence.book is not None:
            scene, graph_options = self.update_reasoning()
            if self.terminal_review:
                ledger = self.ledger()
            impact = ConnectionImpact(scene, self.run.images)
            for key in self.connectivity.impacts:
                ledger[key]['needs_review'] = True
        competing = {key for keys in self.conflicts().values() for key in keys}
        identity = {ident for pair in self.identity_conflicts for ident in pair}
        if self.evidence.book is not None:
            identity.update(row['object_id'] for row in getattr(self.run, 'identity_readiness', ())
                            if row.get('needs_repair') or row['status'] != 'two_view_surfaces_recorded')
        views = self.run.observation_tools.allowed_views
        base = self.run.review_base_view
        options = []
        for ident, pins in self.pending(ledger).items():
            passive = ident in self.controller.initial_passive_holes
            category = self.controller.categories[ident]
            visit = self.visits[ident, self.identity_region(ident)]
            weak_track = category == 'wire' and self.unconfirmed_track(ident)
            if weak_track and visit >= 2:
                continue
            for pin_set in ([(pin,) for pin in pins] if passive else [tuple(pins)]):
                keys = [(ident, pin) for pin in pin_set]
                hypotheses = {pin: self._hypotheses((ident, pin)) for pin in pin_set}
                disputed = set()
                if self.connectivity:
                    for key in keys:
                        disputed.update(self.connectivity.impacts.get(key, ()))
                        disputed.update(self.connectivity.near.get(key, ()))
                        if key in self.connectivity.choices:
                            hypotheses[key[1]] = list(dict.fromkeys(
                                [*self.connectivity.choices[key], *hypotheses[key[1]]]))
                # Joint participation and a solo look have different scopes.
                # A crop in a competition packet must not consume a lead's own view.
                seen = set.intersection(*(self.direct_views[key, self.identity_region(ident)] for key in keys))
                primary = any(not self.direct_views[key, self.identity_region(ident)] for key in keys)
                if self.evidence.book is not None and passive:
                    visit = len(seen)
                queued = False
                if primary and not passive and category in PACKAGE_CATEGORIES:
                    kind, view = 'package_pose', None
                elif primary:
                    kind, view = 'primary', base
                else:
                    kind = 'complement'
                    lead = self.controller.passive_sessions.get(ident)
                    preferred = None
                    if lead:
                        if (follow := self.complements.get(keys[0])) and follow['view'] not in seen:
                            preferred = follow['view']
                        else:
                            latest = self.evidence.history.get(keys[0], ())
                            preferred = lead.observation.complement(pin_set[0], seen,
                                                                    latest[-1]['hole'] if latest else None)
                    source_views = [row['view_id'] for row in self.run.state.sources if row['object'] == ident]
                    available = dict.fromkeys([preferred, *source_views, *sorted(views)])
                    allowed = [item for item in available if item in views and item not in seen
                               and (ident, pin_set, item, self.identity_region(ident)) not in self.attempted]
                    follow = self.complements.get(keys[0])
                    queued = bool(follow and follow['view'] in allowed and self.evidence.book is not None)
                    if self.fixed_schedule:
                        view = next((v for v in self.run.images.views if v in allowed), None)
                        queued = False
                    elif queued:
                        view = follow['view']
                    elif self.evidence.book is not None:
                        view = max(allowed, key=lambda item: self._view_value(ident, hypotheses, item), default=None)
                    else:
                        view = next(iter(allowed), None)
                    if view is None:
                        if self.fixed_schedule:
                            self.schedule_log.append([ident, pin_set, 'no_unused_view'])
                        continue
                if (ident, pin_set, view, self.identity_region(ident)) in self.attempted:
                    if self.fixed_schedule:
                        self.schedule_log.append([ident, pin_set, 'already_attempted'])
                    continue
                receipt = impact.summarize(ident, hypotheses)
                affected = receipt['affected_named_pair_count']
                unverified_bridge = False
                guide = self.controller.package_guides.get(ident, {})
                layouts = [row['holes'] for row in guide.get('orientation_groups', ())]
                wire = self.evidence.wires.get(ident, {})
                if len(wire.get('roles', ())) == 2:
                    layouts += [dict(zip(wire['roles'], row['holes'], strict=True)) for row in wire.get('pairs', ())]
                if layouts:
                    affected = max(affected, impact.for_assignments(ident, layouts[:6])['affected_named_pair_count'])
                if self.evidence.book is not None:
                    alternatives = graph_options.get(ident, [])
                    # Use only the requested lead for passive reviews. A conflict on p2
                    # must not give p1 an equal score merely because the body is shared.
                    if not passive:
                        if primary and category == 'wire' and alternatives:
                            # With just one initial route, comparing its endpoints
                            # against themselves gives zero. Include its removal
                            # as a planning counterfactual, never a prediction.
                            alternatives = [*alternatives, {}]
                            unverified_bridge = len(alternatives) == 2
                        affected = max(affected, impact.disagreement(ident, alternatives))
                    affected = max(affected, len(disputed))
                    if not any(hypotheses.values()):
                        # Nearby occupied strips bound the value of exploring a missing terminal.
                        for source in self.run.state.sources:
                            if source['object'] == ident:
                                view_info = self.run.images.projected[source['view_id']]
                                x0, y0, x1, y1 = source['rect_native']
                                distance = max(x1 - x0, y1 - y0, 1)
                                near = [row['hole_id'] for row in view_info
                                        if x0 - distance <= row['xy'][0] <= x1 + distance
                                        and y0 - distance <= row['xy'][1] <= y1 + distance]
                                near_groups = {self.run.images.board[hole] for hole in near}
                                nearby = sum(self.run.images.board[hole] in near_groups
                                             for hole in self.evidence.occupied().values())
                                affected = max(affected, min(nearby, 6))
                changes_group = any(len({self.run.images.board[h] for h in hs
                                          if h in self.run.images.board}) > 1 for hs in hypotheses.values())
                collision = any(key in competing for key in keys)
                # A single package observation can settle an entire correlated pin order.
                pose = self.opening_poses.get(ident)
                check_pose = bool(pose and kind == 'package_pose' and not visit and any(
                    self.initial.get((ident, pin)) != hole for pin, hole in pose['nominal_holes'].items()))
                missing_pose = (self.evidence.book is not None and not pose
                                and (category == 'ic' or (category in PACKAGE_CATEGORIES and
                                     all(not self.initial.get(key) for key in keys)
                                     and any(key not in self.connectivity.groups for key in keys)))
                                and kind == 'package_pose' and not visit)
                paths = wire.get('spatial_pairs', ())
                # Demote only paths retained at the same two holes in every optimal layout.
                measured = (self.evidence.book is not None and primary and len(paths) == 1
                            and len(paths[0]['identity_views']) >= 2 and not disputed and not collision
                            and ident not in identity and all(key in self.connectivity.groups
                            and key not in self.connectivity.choices for key in keys)
                            and {h for key in keys for h in self.connectivity.groups[key][1]}
                            == set(paths[0]['holes']))
                reasons = tuple(reason for reason, yes in (
                    ('missing_package_pose', missing_pose), ('scheduled_complement', queued),
                    ('unconfirmed_track', weak_track),
                    ('numbered_footprint_disagreement', check_pose), ('measured_jumper', measured),
                    ('optimal_graph_disagreement', bool(disputed)),
                    ('unverified_bridge', unverified_bridge and affected > 0),
                    ('basic_coverage', primary), ('hole_competition', collision), ('identity_uncertainty', ident in identity),
                    ('candidate_changes_node', changes_group), ('needs_exploration', not any(hypotheses.values())),
                    ('different_camera', not primary)) if yes)
                reasons = tuple(dict.fromkeys((*reasons, *(reason for key in keys
                                                           for reason in sorted(self.open_questions[key])))))
                if self.risks:
                    reasons = tuple(dict.fromkeys((*reasons, *(self.risks[k] for k in keys if k in self.risks))))
                task = ObservationTask(ident, pin_set, view, kind, affected, reasons)
                cost = 2 if not passive and category in PACKAGE_CATEGORIES and not check_pose else 1
                rank = (primary, visit == 0, collision, ident in identity, min(affected, 20) / cost,
                        changes_group, sum(self.public_priority[key] for key in keys),
                        category in PACKAGE_CATEGORIES, category == 'wire', -visit)
                if self.evidence.structured:
                    routine_confirmation = (not collision and not affected and
                                            all(ledger[key]['supported_provisional'] for key in keys))
                    rank = (primary, visit == 0, not routine_confirmation, *rank[2:])
                if self.evidence.book is not None:
                    # New coverage gets a bounded exploration bonus. A disputed
                    # connection can outrank another first view if it matters more.
                    discriminate = self._view_value(ident, hypotheses, view) if view in views else 0
                    priority = (min(affected, 12) + 2 * collision + 2 * (ident in identity)
                                + discriminate + 3 * (visit == 0) + int(primary)
                                + min(len(disputed), 12)) / cost / (1 + visit * .5)
                    # Resolve correlated pin errors and requested comparisons before routine coverage.
                    rank = (check_pose or missing_pose, not weak_track, queued, bool(disputed), collision,
                            ident in identity and not visit, not measured, priority, primary, *rank)
                options.append((rank, task))
        return [task for _, task in sorted(options, key=lambda row: row[0], reverse=True)]

    def select(self):
        options = self._task_options()
        self.generated = options
        if not options:
            return None
        if self.fixed_schedule:
            # Preserve legal actions, primary/package crops and stop conditions.
            # Only the controller's order and complement-camera choice change.
            key = lambda task: (task.object_id, task.pins)
            self.generated = sorted(options, key=key)
            self.task = next((t for t in self.generated if self.cursor is None or key(t) > self.cursor),
                             self.generated[0])
            self.cursor = key(self.task)
            self.schedule_log.append([*self.cursor, self.task.view, self.task.kind])
            self.preferred = None
            return self.task
        # The model can steer among the best actions in the same coverage phase.
        peers = [task for task in options
                 if ('unconfirmed_track' in task.reasons) == ('unconfirmed_track' in options[0].reasons)
                 if ('basic_coverage' in task.reasons) == ('basic_coverage' in options[0].reasons)][:3]
        preferred, self.preferred = self.preferred, None
        # Suggestions cannot postpone an outstanding comparison or a physical conflict.
        urgent = {'numbered_footprint_disagreement', 'missing_package_pose', 'scheduled_complement',
                  'optimal_graph_disagreement', 'hole_competition', 'identity_uncertainty'}
        if urgent.intersection(options[0].reasons):
            self.task = options[0]
        else:
            self.task = next((task for task in peers if (task.object_id, task.view) == preferred), peers[0])
        return self.task

    def park_joint(self, proposal):
        self.joint_waiting[tuple(proposal['keys'])] = proposal

    def _comparison_scopes(self, analysis):
        scopes = dict(analysis.scopes)
        # A joint ambiguity can become one-sided after an independent observation.
        # Keep the visually located lead as a reference if the jumper still has
        # competing endpoints on its strip. Never use a schematic as a location.
        for key, pairs in analysis.impacts.items():
            if self.controller.categories[key[0]] != 'wire' or any(key in scope for scope in scopes):
                continue
            nodes = {self.run.images.board[h] for h in analysis.choices[key]}
            anchors = Counter(end for pair in pairs for end in pair
                              if end in analysis.groups and end[0] in self.controller.initial_passive_holes
                              and analysis.groups[end][0] in nodes
                              and any(supports_hole(row) and row['hole'] in analysis.groups[end][1]
                                      for row in self.evidence.history.get(end, ())))
            if anchors:
                anchor = min(anchors, key=lambda end: (-anchors[end], end))
                scopes[tuple(sorted((key, anchor)))] = pairs
        return scopes

    def select_joint(self):
        if self.evidence.book is not None:
            self.update_reasoning()
            analysis = self.connectivity
            scopes = self._comparison_scopes(analysis)
            order = (lambda item: item[0]) if self.fixed_schedule else (lambda item: (-len(item[1]), item[0]))
            for keys, links in sorted(scopes.items(), key=order):
                # Seed-only collisions need an independent look before comparison.
                if not any(self.completed[key] for key in keys):
                    continue
                choices = {key: analysis.choices.get(key) or analysis.groups[key][1] for key in keys}
                signature = tuple((key, tuple(choices[key]), self.identity_region(key[0])) for key in keys)
                if signature in self.evidence.joint_tried:
                    continue
                self.evidence.joint_tried.add(signature)
                holes = sorted({hole for key in keys for hole in choices[key]})
                # Ask for the mate too when a jumper has two board ends. The two
                # locations in a reply must remain a single observed trajectory.
                owners = {ident for ident, _ in keys if self.controller.categories[ident] == 'wire'}
                scope = set(keys) | {key for key in self.endpoints() if key[0] in owners}
                self.task, self.generated = None, []
                return {'keys': tuple(sorted(scope)), 'holes': holes, 'reason': 'optimal_graph_disagreement',
                        'disputed_keys': tuple(key for key in keys if key in analysis.impacts),
                        'affected_links': sorted(links), 'compared': dict.fromkeys(scope)}
            return None
        if not self.joint_waiting or self.coverage_remaining():
            return None
        contested = {key for keys in self.conflicts().values() for key in keys}
        ranked = max(self.joint_waiting, key=lambda scope: (len(set(scope) & contested), len(scope)))
        return self.joint_waiting.pop(ranked)

    def offer(self):
        if self.task is None:
            return []
        phase = 'basic_coverage' in self.task.reasons
        return [task.public() for task in self.generated
                if task != self.task and ('basic_coverage' in task.reasons) == phase][:3]

    def summarize(self):
        rows = self.ledger()
        return {'unresolved_endpoints': sum(row.get('needs_review', row['status'] != 'trusted')
                                            for row in rows.values()),
                'physical_conflicts': len(contacts(self.run.state.current, self.run.images.board)[0]),
                'identity_competitions': len(self.identity_holds()),
                'coverage_remaining': self.coverage_remaining()}

    def charge(self, request, *, delivered=True, archive_miss=False):
        target = request.get('current_target') or {}
        frames = request['images']
        joint = request.get('joint_contact_review')
        if self.evidence.structured:
            keys = (joint['keys'] if joint else
                    [(self.task.object_id, pin) for pin in target.get('pins', self.task.pins)])
            if delivered:
                self.completed.update(map(tuple, keys))
            if archive_miss:
                self.archived_misses.update(map(tuple, keys))
        if joint:
            if not delivered:
                return
            for item in joint['targets']:
                self.observed_for((item['object_id'], item['pin'])).update(
                    row['frame']['view_id'] for row in frames if row['frame']['observation'] in item['image_ids'])
            return
        task = self.task
        self.attempted.add((task.object_id, task.pins, task.view, self.identity_region(task.object_id)))
        self.visits[task.object_id, self.identity_region(task.object_id)] += 1
        local = {row['frame']['view_id'] for row in frames if row['frame']['observation'] not in self.run.original_ids}
        if not local:
            local = {row['frame']['view_id'] for row in frames}
        if task.kind == 'primary' and task.view:
            local.add(task.view)  # Failed localization must still let the camera change.
        for pin in target.get('pins', task.pins):
            key = task.object_id, pin
            if delivered or not self.evidence.structured:
                self.observed_for(key).update(local)
            self.direct_views[key, self.identity_region(task.object_id)].update(local or {task.view or 'package'})

    def defer(self, request, reason):
        joint = request.get('joint_contact_review') or {}
        target = request.get('current_target') or {}
        keys = joint.get('keys') or [(target.get('object_id'), pin) for pin in target.get('pins', ())]
        for ident, pin in keys:
            self.deferrals.setdefault((ident, pin), []).append(reason)

    def record_independent(self, claims):
        for key, claim in claims.items():
            if supports_hole(claim):
                self.independent[key] = self.identity_region(key[0])

    def rebind(self, ident, value, request):
        if not isinstance(value, dict) or set(value) != {'image_id', 'rect_display', 'body_points_display'}:
            raise ValueError('relocalize needs a delivered image, one body rectangle and two surface marks')
        frames = {row['frame']['observation']: row['frame'] for row in request['images']}
        image = value['image_id']
        if not isinstance(image, str) or image not in frames:
            raise ValueError('relocalize must cite an image of this task')
        view = frames[image]['view_id']
        if (ident, view) in self.rebound_views:
            raise ValueError('this body has already been rebound in this camera')
        marks = value['body_points_display']
        if not isinstance(marks, list) or len(marks) != 2:
            raise ValueError('relocalize needs two surface marks')
        state = self.run.state
        size = len(state.sources)
        state.note_sources([{**value, 'object_id': ident}], delivered_ids=set(frames), allow_content_edges=True)
        if len(state.sources) != size + 1 or len(state.sources[-1].get('body_points_native', ())) < 2:
            del state.sources[size:]
            raise ValueError('invalid body rectangle or surface marks')
        replacement = state.sources.pop()
        superseded = [row for row in state.sources if row['object'] == ident and row['view_id'] == view]
        state.sources[:] = [row for row in state.sources if row not in superseded] + [replacement]
        self.rebound_views.add((ident, view))
        self.controller.passive_relocations.add(ident)
        self.controller.passive_sessions.pop(ident, None)
        self.controller.package_guides.pop(ident, None)
        self.opening_poses.pop(ident, None)
        self.evidence.book.poses.pop(ident, None)
        self.evidence.book.passive.pop(ident, None)
        self.evidence.wires.pop(ident, None)
        self.evidence.component_claims[ident] = [
            layout for layout in self.evidence.component_claims.get(ident, ())
            if all(self.run.state.frames.get(row['image_id'], {}).get('view_id') != view for row in layout.values())]
        for key in self.endpoints():
            if key[0] != ident:
                continue
            old = self.evidence.history[key]
            self.evidence.retired[key].extend(row for row in old if row['view'] == view)
            self.evidence.history[key] = [row for row in old if row['view'] != view]
            self.complements.pop(key, None)
        tools = self.run.observation_tools
        for bindings in getattr(tools, 'wire_assignments', {}).values():
            if bindings.pop(ident, None) is not None:
                tools._wire_evidence_cache.clear()
        for key in (ident, (ident, 'independent_ends')):
            tools._geometry_proofs.pop(key, None)
        for key in list(tools._wire_track_cache):
            if key[0] == ident:
                tools._wire_track_cache.pop(key)
        if self.evidence.terminal_review:
            self.evidence.measure_terminal(tools._object(ident))
        result = {'status': 'observed', 'action': 'relocalized', 'new_body': replacement,
                  'superseded_sources': superseded, 'sealed_identity_changed': False}
        self.evidence.book.add('body_rebinding', ident, result)
        return result

    def record_questions(self, claims, proposal):
        task = self.task
        if task is None:
            return
        geometry = set(proposal.get('endpoint_hypotheses') or ())
        supported_groups = proposal.get('orientation_groups') or []
        geometry.update(proposal.get('nominal_holes', {}).values() if proposal.get('nominal_holes') else ())
        for key, claim in claims.items():
            hole = claim['hole']
            if not hole:
                continue
            questions = self.open_questions[key]
            frame = self.run.state.frames.get(claim['image_id'], {})
            point = self.run.state._hole_visible_in_frame(frame, hole) if frame else None
            projection = next((row['xy'] for row in self.run.images.projected.get(frame.get('view_id'), ())
                               if row['hole_id'] == hole), None)
            if point is not None and projection is not None:
                x, y = projection
                occluded = any(source['object'] != key[0] and source['view_id'] == frame.get('view_id')
                               and source['rect_native'][0] < x < source['rect_native'][2]
                               and source['rect_native'][1] < y < source['rect_native'][3]
                               for source in self.run.state.sources)
                if occluded:
                    questions.add('possible_occlusion')
            if proposal.get('suggested_side_view') and geometry and hole not in geometry:
                questions.add('geometry_disagreement')
            if supported_groups and all(group['holes'].get(key[1]) not in (None, hole) for group in supported_groups):
                questions.add('package_orientation_disagreement')
            if task.kind == 'complement' and len({row['view'] for row in self.evidence.history[key]
                                                  if supports_hole(row) and row['hole'] == hole}) >= 2:
                questions.clear()

    def finalize(self, attempt):
        """Resolve all actionable collisions together, then withdraw ambiguous ownership."""
        if self.evidence.structured:
            return self._finalize_hypotheses(attempt)
        occupied = self.evidence.occupied()
        conflicts, _ = contacts(self.run.state.current, self.run.images.board)
        held = self._withheld()
        # Keep alternative/collision evidence in the ledger after the state becomes compilable.
        self.conflicts()
        scope = {key for owners in conflicts.values() for key in owners} | held
        if not scope:
            return {'status': 'compilable', 'withdrawn': [], 'assigned': []}
        free = set(self.run.images.board) - {hole for key, hole in occupied.items() if key not in scope}
        candidates = {key: {hole: (weight, row) for hole, (weight, row) in self.evidence.candidates(key).items()
                            if key not in held and hole in free and mirror_visible(self.run.state, row['image_id'], hole)
                            and (row.get('standalone') or row.get('visual') in ('endpoint_visible', 'bends_into_hole'))}
                      for key in sorted(scope)}
        choices, ambiguous = assign_contacts({key: {hole: item[0] for hole, item in rows.items()}
                                              for key, rows in candidates.items()})
        self.evidence.enforce_wire_paths(choices, candidates, occupied)
        decisions = {key: (candidates[key][hole][1] if hole and key not in ambiguous
                           else {'hole': None, 'image_id': None})
                     for key, hole in choices.items() if key in occupied or (hole and key not in ambiguous)}
        # The state tool caps payloads. All dependent assignments fit one normal transaction.
        # On exceptionally large conflicts, clear disputed ownership in batches before restoring evidence.
        if len(decisions) > 64:
            clearing = list((key, {'hole': None, 'image_id': None}) for key in decisions if key in occupied)
            for i in range(0, len(clearing), 64):
                self.evidence.write(attempt, dict(clearing[i:i + 64]))
        items = list(decisions.items())
        results = [self.evidence.write(attempt, dict(items[i:i + 64])) for i in range(0, len(items), 64)]
        remaining, _ = contacts(self.run.state.current, self.run.images.board)
        if remaining:
            retracted = {key: {'hole': None, 'image_id': None} for owners in remaining.values() for key in owners}
            decisions.update(retracted)
            items = list(retracted.items())
            results.extend(self.evidence.write(attempt, dict(items[i:i + 64])) for i in range(0, len(items), 64))
        partial = compile_report(self.run.state.current, self.run.images)
        final = self.evidence.occupied()
        return {'status': partial['status'], 'transactions': results,
                'withdrawn': [key for key in decisions if key in occupied and key not in final],
                'assigned': [key for key, row in decisions.items() if row['hole'] and final.get(key) == row['hole']]}

    def _finalize_hypotheses(self, attempt):
        from .contact_hypotheses import choose_layouts, component_hypotheses

        occupied = self.evidence.occupied()
        self.conflicts()
        exclusive = self.identity_holds()
        candidates = component_hypotheses(self, exclusive)
        selected, tied = choose_layouts(candidates, exclusive)
        if self.evidence.book is not None:
            self._analyze(candidates, exclusive)
            if tied and self.terminal_review:
                wires = self.connectivity.corroborated_wires(candidates, self.initial)
                if wires:
                    selected.extend(wires)
                    self.evidence.book.add('node_consistent_wire_tiebreak', None,
                                           [wire.public() for wire in wires])
            raw = {key: set() for key in self.endpoints()}
            for key in raw:
                if key in self.initial:
                    raw[key].add(self.initial[key])
                raw[key].update(row['hole'] for row in self.evidence.history.get(key, ()) if row['hole'])
                raw[key].update(row['hole'] for row in self.evidence.retired.get(key, ()) if row['hole'])
                raw[key].update(row['hole'] for row in self.evidence.book.passive.get(key[0], {}).get(key[1], ()))
                wire = self.evidence.wires.get(key[0], {})
                raw[key].update(hole for row in wire.get('pairs', ()) for hole in row['holes'])
                raw[key].update(hole for row in wire.get('spatial_pairs', ()) for hole in row['holes'])
                raw[key].update(row['hole'] for row in wire.get('terminals', ()))
                if self.terminal_review:
                    proof = self.run.observation_tools._geometry_proofs.get(key[0], {})
                    if proof.get('kind') == 'probe_tip_geometry':
                        raw[key].update(item['hole'] for item in proof.get('pair', ()))
                nominal = self.opening_poses.get(key[0], {}).get('nominal_holes', {})
                if key[1] in nominal:
                    raw[key].add(nominal[key[1]])
                for row in self.evidence.book.poses.get(key[0], ()):
                    pose = row['proposal']
                    raw[key].update(group['holes'][key[1]] for group in pose.get('orientation_groups', ())
                                    if key[1] in group['holes'])
                    if key[1] in (pose.get('nominal_holes') or {}):
                        raw[key].add(pose['nominal_holes'][key[1]])
            self.evidence.book.add('eligible_layouts', None, {'exclusive': list(exclusive),
                                    'layouts': [row.public() for row in candidates],
                                    'raw_candidates': [{'object_id': ident, 'pin': pin, 'holes': sorted(holes)}
                                                       for (ident, pin), holes in raw.items()]})
        resolved = {(layout.object_id, pin): {**row, 'layout_basis': layout.basis}
                    for layout in selected for pin, row in layout.pins.items()}
        desired = {key: row['hole'] for key, row in resolved.items()}
        edits = {key: resolved.get(key, {'hole': None, 'image_id': None})
                 for key in self.endpoints() if occupied.get(key) != desired.get(key)}
        tx = []
        if len(edits) > 64:
            # The state writer limits one transaction to 64 contacts. Free old
            # positions before applying the already collision-free assignment.
            clearing = [(key, {'hole': None, 'image_id': None}) for key in edits if key in occupied]
            for start in range(0, len(clearing), 64):
                tx.append(self.evidence.write(attempt, dict(clearing[start:start + 64])))
        items = list(edits.items())
        for start in range(0, len(items), 64):
            tx.append(self.evidence.write(attempt, dict(items[start:start + 64])))
        final = self.evidence.occupied()
        if any(result['status'] not in ('applied', 'unchanged') for result in tx) or any(
                final.get(key) != desired.get(key) for key in self.endpoints()):
            raise ValueError('Incomplete component hypothesis transaction')
        self.evidence.final.update(resolved)
        self.retained_identities = {layout.object_id for layout in selected if layout.pins}
        for candidate, alternatives in tied:
            self.assignment_ties.update((item.object_id, pin) for item in (candidate, *alternatives)
                                        for pin in item.pins if (item.object_id, pin) not in resolved)
        self.finalized = True
        report = compile_report(self.run.state.current, self.run.images)
        extra = {}
        if self.evidence.book is not None:
            consensus = self.connectivity.report(self.run.state.current, self.run.images)
            extra['connectivity'] = consensus
            self.evidence.book.add('electrical_consensus', None, consensus)
            self.evidence.book.add('final_decision', None, [row.public() for row in selected])
            from .files import save
            save(self.run.output / 'VISUAL_EVIDENCE.json', self.evidence.book.events)
        return {'status': report['status'], 'transactions': tx, **extra,
                'withdrawn': [key for key in edits if key in occupied and key not in final],
                'assigned': [key for key in edits if key in final],
                'selected_layouts': [layout.public() for layout in selected],
                'competing_identity_layouts': [layout.public() for layout in candidates
                                               if any(layout.object_id in pair for pair in exclusive)],
                'tied_layouts': [{'choice': candidate.public(), 'alternatives': [row.public() for row in alternatives]}
                                 for candidate, alternatives in tied]}

    def report(self):
        rows = list(self.ledger(final=True).values())
        partial = compilable_copy(self.run.state.current, self.run.images.board, self._withheld())
        return {'endpoints': rows, 'status_counts': dict(Counter(row['status'] for row in rows)),
                **({'stop_blockers': self.stop_blockers} if self.terminal_review else {}),
                'partial_scene': partial, 'conflict_history': [
                    {'hole': hole, 'endpoints': sorted(keys)} for hole, keys in sorted(self.disputes.items())],
                'identity_competition': list(self.identity_conflicts.values())}


def repair_image_references(value, request, state):
    """Resolve only missing citations whose delivered frame is uniquely identifiable."""
    node = value.get('arguments') if value.get('action') == 'commit_contacts' else value
    if not isinstance(node, dict):
        return []
    field = 'contacts' if 'contacts' in node else 'edits'
    rows = node.get(field)
    if not isinstance(rows, list):
        return []
    target = request.get('current_target') or {}
    frames = {row['frame']['observation']: row['frame'] for row in request['images']}
    joint = {(row['object_id'], row['pin']): set(row['image_ids'])
             for row in (request.get('joint_contact_review') or {}).get('targets', ())}
    repairs = []
    for row in rows:
        if not isinstance(row, dict) or 'image_id' in row:
            continue
        position = row.get('position')
        if isinstance(position, dict) and 'image_id' in position:
            continue
        if any(item.get('pin') == row.get('pin') and 'image_id' in item
               for item in node.get('observations', ()) if isinstance(item, dict)):
            continue
        hole = row.get('hole' if field == 'contacts' else 'hole_id')
        choice = row.get('choice_id')
        if not hole and not isinstance(choice, str):
            continue
        if not hole and choice in state.images.board:
            hole = choice
        if not isinstance(hole, str) or hole not in state.images.board:
            continue
        key = row.get('object_id', target.get('object_id')), row.get('pin')
        valid = [ident for ident in joint.get(key, frames) if ident in frames and mirror_visible(state, ident, hole)]
        default = target.get('default_image_id')
        if default in valid:
            continue
        if len(valid) != 1:
            # Do not invent an image ID, or allow the parser to implicitly bind the wrong one.
            continue
        row['image_id'] = valid[0]
        repairs.append({'object_id': key[0], 'pin': key[1], 'hole': hole, 'image_id': valid[0],
                        'basis': 'unique_delivered_frame_coverage'})
    return repairs
