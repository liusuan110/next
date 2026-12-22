"""Connect verified contacts and package geometry to the next local observation."""

from collections import defaultdict
from json import JSONDecodeError, loads

from .chip_pose import chip_review_hint
from .chip_contact_review import guard_chip_contact_edit
from .certified_revisions import revise_recorded_contacts, write_measured_seats
from .contact_verifier import infer_contacts, observed_frames, readers
from .disc_review import disc_contact_proof
from .electrical import LEGACY_DIP8
from .evidence_routes import EvidenceRouter
from .jumper_contacts import measure_tracks, observed_jumper_menus, verify_split_jacket_seats
from .jumper_inventory import (apply_certified_jumper, associate_inventory, inventory_from_sources,
                               jumper_identity_routes, pending_jumper_names, project_unassigned_jumpers)
from .package_seating import full_view_boxes
from .provisional_opening import recover_scene
from .resistor_sources import resistor_body_routes
from .rigid_packages import commit_trimmer, resolve_chip, retract_geometry
from .state import INPUT_ERRORS, SceneState, compile_report, contacts
from .to92_review import base_contact_proof, outer_contact_proof
from .trimmer import complete_trimmer, estimate, trimmer_review_hint


class ComponentSceneState(SceneState):
    """Protect already verified physical contacts during later visual reviews."""

    def __init__(self, images, output):
        super().__init__(images, output)
        self.verified_contacts = {}

    def open(self, reply):
        if reply['action']['kind'] != 'finish' or not isinstance(reply['inventory_review'], dict):
            raise ValueError('opening requires a complete finish submission and inventory review')
        scene = reply['scene']
        notes = []
        try:
            derived, package = self.derive(scene)
            if not set(reply['inventory_review'].get('added_ids', [])) <= {obj['id'] for obj in scene['instances']}:
                raise ValueError('inventory review names an absent object')
            if contacts(derived, self.images.board)[0]:
                raise ValueError('opening claims compete for the same physical hole')
        except INPUT_ERRORS as error:
            scene, notes = recover_scene(scene, self)
            derived, package = self.derive(scene)
            if contacts(derived, self.images.board)[0]:
                raise ValueError('provisional opening still has competing hole claims')
            notes.insert(0, {'reason': 'opening_not_accepted_as_submitted', 'detail': str(error)})
        self.commit(scene, derived, package)
        return {'status': 'provisional' if notes else 'accepted', 'withheld': notes}

    def prepare(self, edits, entries=None, image_ids=None, *, allow_group_candidates=False,
                allow_hole_projection=False):
        prepared = super().prepare(edits, entries, image_ids, allow_group_candidates=allow_group_candidates,
                                   allow_hole_projection=allow_hole_projection)
        for item in prepared:
            numbered = guard_chip_contact_edit(self, item, edits[item.number - 1], entries, image_ids)
            locked = self.verified_contacts.get(item.ident, {})
            if not locked or item.errors:
                continue
            if item.operation == 'set_contact':
                preserves = item.label not in locked or item.value.get('hole') == locked[item.label]
            elif item.operation in {'remove_object', 'replace_object'}:
                previous = next(obj for obj in self.recorded['instances'] if obj['id'] == item.ident)
                actual = numbered if numbered is not None else {
                    pin['label']: pin.get('hole') for pin in (item.value or {}).get('pins', [])}
                preserves = ((item.value or {}).get('category') == previous['category']
                             and all(actual.get(role) == hole for role, hole in locked.items()))
            else:
                preserves = True
            if not preserves:
                item.withheld = True
                item.errors.append(f'{item.ident} edit conflicts with an independently verified contact')
        return prepared


class ComponentReview:
    def __init__(self, public, state, originals, *, revise_certified=False, discover_resistor_sources=False,
                 bind_resistors_by_contact=False, verify_jumper_contacts=False, adaptive_instrument_views=False,
                 verify_marked_resistors=False, prioritize_named_connections=False, infer_package_contacts=False,
                 propose_cv_only=False):
        self.state, self.public = state, public
        self.originals = originals
        self.revise_certified = revise_certified
        self.discover_resistor_sources = discover_resistor_sources
        self.bind_resistors_by_contact = bind_resistors_by_contact
        self.verify_jumper_contacts = verify_jumper_contacts
        self.adaptive_instrument_views = adaptive_instrument_views
        self.verify_marked_resistors = verify_marked_resistors
        self.prioritize_named_connections = prioritize_named_connections
        self.infer_package_contacts = infer_package_contacts
        self.propose_cv_only = propose_cv_only
        self.jumper_geometry = None
        self.router = EvidenceRouter(state.images)
        self.history = []
        self.trimmer = None
        self.trimmer_writeback = {'status': 'no_trimmer_in_inventory'}
        self.package_conflicts = set()
        self.inferred_package_holes = {}
        self.package_seating = {}
        self.unbound_bodies = []
        self.resistor_contact_reviews = []
        self.proposed_candidate_holes = defaultdict(lambda: defaultdict(set))

    def note_opening_sources(self, reply, *, delivered_ids=None):
        state = self.state
        first = len(state.sources)
        explicit = reply.get('body_sources')
        if isinstance(explicit, list):
            state.note_sources(explicit, delivered_ids=delivered_ids)
            return {'format': 'body_sources', 'provided': len(explicit), 'registered': state.sources[first:]}

        evidence = reply.get('evidence')
        if isinstance(evidence, str):
            try:
                evidence = loads(evidence)
            except JSONDecodeError:
                return {'format': 'legacy', 'status': 'invalid_evidence_json', 'registered': []}
        if not isinstance(evidence, dict):
            return {'format': 'none', 'registered': []}

        current = {obj['id'] for obj in state.current['instances']}
        withheld = []
        seen = 0
        for field in ('sources', 'objects'):
            rows = evidence.get(field)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict) or 'rect_display' not in row:
                    continue
                seen += 1
                ident = row.get('object_id', row.get('object', row.get('id') if field == 'objects' else None))
                tag = {'field': field, 'source': row.get('id'), 'object': ident}
                if not isinstance(ident, str) or ident not in current:
                    withheld.append({**tag, 'reason': 'no_matching_opening_object'})
                    continue
                view = row.get('view_id')
                observation = row.get('observation')
                if not isinstance(observation, str) or observation not in state.frames:
                    if not isinstance(observation, str) or not observation.startswith('obs_'):
                        cameras = [key for key, frame in state.frames.items() if frame['view_id'] == view]
                        observation = cameras[0] if len(cameras) == 1 else None
                if (observation not in state.frames or
                        (view is not None and state.frames[observation]['view_id'] != view)):
                    withheld.append({**tag, 'reason': 'no_matching_delivered_view'})
                    continue
                before = len(state.sources)
                state.note_sources([{'object_id': ident, 'image_id': observation, 'rect_display': row['rect_display']}])
                if len(state.sources) == before:
                    withheld.append({**tag, 'reason': 'invalid_body_rectangle', 'observation': observation})
                else:
                    state.sources[-1].update(observation=observation, legacy_source=row.get('id'), kind='legacy_body_region')
        return {'format': 'legacy', 'provided': seen, 'registered': state.sources[first:], 'withheld': withheld}

    def verify(self):
        state = self.state
        try:
            edits, visual, audit = infer_contacts(state.current, state.sources, state.images, self.originals,
                                                  discover_resistor_sources=self.discover_resistor_sources,
                                                  bind_resistors_by_contact=self.bind_resistors_by_contact,
                                                  adaptive_instrument_views=self.adaptive_instrument_views,
                                                  verify_marked_resistors=self.verify_marked_resistors)
        except INPUT_ERRORS + (OSError,) as error:
            edits, visual, audit = [], {}, {'status': 'verification_failed', 'reason': str(error)}
        state.sources.extend(audit.get('resistor_body_sources', ()))
        self.unbound_bodies = audit.get('unbound_resistor_bodies', [])
        self.resistor_contact_reviews = audit.get('resistor_contact_reviews', [])
        for claim in audit.get('contacts', ()):
            if claim.get('hole') in state.images.board:
                self.proposed_candidate_holes[claim['object_id']][claim['role']].add(claim['hole'])
        for row in audit.get('region_resistor_pairs', ()):
            for role, claim in (row.get('contacts') or {}).items():
                if claim.get('hole') in state.images.board:
                    self.proposed_candidate_holes[row['object_id']][role].add(claim['hole'])
        if not self.propose_cv_only:
            joint = set(audit.get('joint_object_ids', ()))
            pair_items = [edit for edit in edits if edit['object_id'] in joint]
            independent = [edit for edit in edits if edit['object_id'] not in joint]
            receipts = state.revise(independent) if independent else []
            if pair_items:
                group = state.prepare(pair_items)
                errors = [error for item in group for error in item.errors]
                status = 'withheld'
                if not errors:
                    try:
                        status = state.apply(group)
                    except INPUT_ERRORS as error:
                        errors.append(str(error))
                audit['joint_receipt'] = state.revision_receipt(group, status, errors)
            if receipts:
                audit['independent_receipts'] = receipts
            if audit.get('region_resistor_pairs'):
                audit['region_resistor_pair_receipts'] = self.apply_resistor_pairs(audit)
            pins = {obj['id']: {pin['label']: pin for pin in obj['pins']} for obj in state.current['instances']}
            for claim in audit.get('contacts', ()):
                target, role, hole = claim['object_id'], claim['role'], claim['hole']
                if claim['status'] in {'supported_same', 'eligible'} and pins[target][role].get('hole') == hole:
                    state.verified_contacts.setdefault(target, {})[role] = hole
                    claim['status'] = 'verified_in_scene'
            marked_targets = {(ident, role) for ident, proof in audit.get('marked_resistor_proofs', {}).items()
                              for role in proof}
            if self.revise_certified or marked_targets:
                audit['certified_revisions'] = revise_recorded_contacts(
                    state, audit.get('contacts', ()), self.originals,
                    only_targets=None if self.revise_certified else marked_targets)
        else:
            audit['cv_proposals_only'] = True
        if self.verify_jumper_contacts:
            try:
                audit['jumper_verification'] = self.verify_jumpers(propose_only=self.propose_cv_only)
            except INPUT_ERRORS + (OSError,) as error:
                audit['jumper_verification'] = {'status': 'verification_failed', 'reason': str(error)}
        tracked = self.router.visual_support(state.current, state.sources, self.originals, frames=state.frames)
        for ident, by_view in visual.items():
            for view, support in by_view.items():
                current = tracked.setdefault(ident, {}).get(view, {})
                if support['kind'] == 'paired_entry' or support['strength'] >= current.get('strength', 0):
                    locked = state.verified_contacts.get(ident, {})
                    if (self.revise_certified or self.verify_marked_resistors) and any(
                            role in locked for role in support.get('review_roles', ())):
                        support = {**support, 'review_roles': [r for r in support['review_roles'] if r not in locked]}
                    tracked[ident][view] = support
        return tracked, audit

    def apply_resistor_pairs(self, audit):
        state = self.state
        claimants = defaultdict(set)
        for row in audit['contacts']:
            claimants[row['hole']].add(row['object_id'])
        for row in audit['region_resistor_pairs']:
            for claim in row['contacts'].values():
                claimants[claim['hole']].add(row['object_id'])
        receipts = []
        for row in audit['region_resistor_pairs']:
            ident = row['object_id']
            current = next(obj for obj in state.current['instances'] if obj['id'] == ident)
            positions = {role: claim['hole'] for role, claim in row['contacts'].items()}
            entry = {'object_id': ident, 'before': row['before'], 'positions': positions, 'status': 'withheld'}
            receipts.append(entry)
            if {pin['label']: pin.get('hole') for pin in current['pins']} != row['before']:
                entry['reason'] = 'opening_contact_changed_before_pair_commit'
                continue
            if any(claimants[hole] != {ident} for hole in positions.values()):
                entry['reason'] = 'competing_contact_claim'
                continue
            group = state.prepare([{'op': 'set_contact', 'object_id': ident, 'label': role,
                                    'position': {'type': 'hole', 'hole_id': hole}}
                                   for role, hole in positions.items()])
            errors = [error for item in group for error in item.errors]
            if not errors and not any(item.withheld for item in group):
                try:
                    entry['status'] = state.apply(group)
                except INPUT_ERRORS as error:
                    errors.append(str(error))
            entry['revision'] = state.revision_receipt(group, entry['status'], errors)
            if entry['status'] in {'applied', 'unchanged'}:
                state.verified_contacts.setdefault(ident, {}).update(positions)
        return receipts

    def verify_jumpers(self, *, propose_only=False):
        state = self.state
        inventory = inventory_from_sources(state.current, state.sources)
        if not inventory:
            return {'status': 'no_registered_jumper_body_points'}
        geometry = self.measure_jumpers()
        if geometry is None:
            return {'status': 'not_enough_delivered_views'}
        frames, menus, traces, sources = geometry
        by_view = {frame.metadata['view_id']: frame for frame in frames.values()}
        matches, rivals = associate_inventory(inventory, menus, by_view)
        revisions = {}
        for ident, match in matches.items():
            trace = traces[match['track_id']]
            pair = trace.get('disjoint_pair') or ()
            if len(pair) == 2:
                for role in ('1', '2'):
                    self.proposed_candidate_holes[ident][role].update(pair)
            if propose_only:
                revisions[ident] = {'status': 'proposed', 'positions': list(pair)}
                continue
            receipt = apply_certified_jumper(state, ident, trace, frames, sources=state.sources)
            revisions[ident] = receipt
            if receipt['status'] in {'applied', 'unchanged'}:
                state.verified_contacts.setdefault(ident, {}).update(receipt['positions'])
        return {'status': 'evaluated', 'reader_sha256': sources, 'track_count': len(traces),
                'verified_pairs': {ident: trace['disjoint_pair'] for ident, trace in traces.items() if trace['disjoint_pair']},
                'matches': matches, 'rivals': rivals, 'revisions': revisions}

    def measure_jumpers(self):
        if self.jumper_geometry is None:
            kernels, sources = readers(jumpers=True)
            frames = observed_frames(self.state.images, self.originals, kernels['trace_evidence'].Frame)
            if len(frames) >= 2:
                menus = observed_jumper_menus(frames, kernels['jumper_recovery'])
                traces = measure_tracks(menus, frames, self.state.images, kernels)
                self.jumper_geometry = frames, menus, {trace['id']: trace for trace in traces}, sources
        return self.jumper_geometry

    def verify_split_jumper_seats(self, wire_marks, checks, *, allow_occluded_ends=False, propose_only=False):
        """Keep both original pin roles and fill only a uniquely verified missing end."""
        geometry = self.measure_jumpers()
        if geometry is None:
            return {}
        frames, _, _, _ = geometry
        kernels, _ = readers(jumpers=True)
        sources = defaultdict(list)
        colors = defaultdict(set)
        by_id = {check['source_id']: check for check in checks if 'source_id' in check}
        for mark in wire_marks:
            bound = by_id.get(mark['id'], {})
            if bound.get('status') == 'confirmed_insulation' and bound.get('color'):
                sources[mark['object']].append(mark)
                colors[mark['object']].add(bound['color'])
        state = self.state
        eligible, claims = {}, defaultdict(set)
        for obj in state.current['instances']:
            ident = obj['id']
            if len(colors[ident]) != 1:
                continue
            color, = colors[ident]
            rivals = None
            if allow_occluded_ends:
                rivals = defaultdict(list)
                for item in checks:
                    if (item.get('color') == color and item['object_id'] != ident
                            and item.get('reported_body_points_native')):
                        rivals[item['view_id']].append(item['reported_body_points_native'])
            trace = verify_split_jacket_seats(obj, sources[ident], color, self.router.planner, frames, state.images,
                                              kernels, occluded_rivals=rivals)
            if trace:
                eligible[ident] = trace
                for hole in trace['disjoint_pair']:
                    claims[hole].add(ident)
        receipts = {}
        objs_by_id = {obj['id']: obj for obj in state.current['instances']}
        for ident, trace in eligible.items():
            if any(len(claims[hole]) != 1 for hole in trace['disjoint_pair']):
                receipts[ident] = {'status': 'withheld', 'reason': 'competing_aperture_claims'}
                continue
            if propose_only:
                for pin in objs_by_id.get(ident, {}).get('pins', ()):
                    if pin.get('hole') is None and not pin.get('external') and pin.get('connection_state') != 'open':
                        self.proposed_candidate_holes[ident][pin['label']].update(trace['disjoint_pair'])
                receipts[ident] = {'status': 'proposed', 'candidate_holes': list(trace['disjoint_pair']),
                                   'visual_proof': trace['ends']}
                continue
            receipt = apply_certified_jumper(state, ident, trace, frames, sources=state.sources)
            receipts[ident] = {**receipt, 'visual_proof': trace['ends']}
            if receipt['status'] in {'applied', 'unchanged'}:
                state.verified_contacts.setdefault(ident, {}).update(receipt['positions'])
        return receipts

    def verify_to92_contacts(self, *, prefer_top_anchor=False):
        def measure(obj, sources, frames, planner, images, kernels):
            return outer_contact_proof(obj, sources, frames, planner, images, kernels, prefer_top_anchor=prefer_top_anchor)

        return self._verify_measured_device_contacts('npn', measure, 'outer_contacts')

    def verify_to92_base(self):
        def measure(obj, sources, frames, planner, images, kernels):
            verified = self.state.verified_contacts.get(obj['id'], {})
            return base_contact_proof(obj, verified, frames, planner, images, kernels)

        return self._verify_measured_device_contacts('npn', measure, 'central_contact')

    def verify_disc_contacts(self, *, propose_only=False):
        def measure(obj, sources, frames, planner, images, kernels):
            categories = {row['id']: row['category'] for row in self.state.current['instances']}
            blockers = defaultdict(list)
            for source in self.state.sources:
                ident, view = source['object'], source['view_id']
                rect = source.get('rect_native')
                if (ident == obj['id'] or categories.get(ident) not in {'npn', 'pnp', 'ic', 'potentiometer', *LEGACY_DIP8}
                        or not rect or view not in planner.pitches):
                    continue
                if max(rect[2] - rect[0], rect[3] - rect[1]) <= 3.8 * planner.pitches[view]:
                    for obs, frame in frames.items():
                        if frame.metadata['view_id'] == view:
                            blockers[obs].append(rect)
            return disc_contact_proof(obj, sources, frames, planner, images, kernels, occluders=blockers)

        return self._verify_measured_device_contacts('capacitor', measure, 'lead_contacts', propose_only=propose_only)

    def _verify_measured_device_contacts(self, category, measure, proof_key, *, propose_only=False):
        state = self.state
        objects = [obj for obj in state.current['instances'] if obj['category'] == category]
        if not objects:
            return {}
        kernels, _ = readers()
        frames = observed_frames(state.images, self.originals, kernels['trace_evidence'].Frame)
        proposals, claimants = {}, defaultdict(set)
        for obj in objects:
            sources = [source for source in state.sources if source['object'] == obj['id']]
            proof = measure(obj, sources, frames, self.router.planner, state.images, kernels)
            if proof:
                proposals[obj['id']] = obj, proof
                for seat in proof[proof_key].values():
                    claimants[seat['hole']].add(obj['id'])
        if propose_only:
            proposed = {}
            for ident, (obj, proof) in proposals.items():
                if all(len(claimants[seat['hole']]) == 1 for seat in proof[proof_key].values()):
                    holes = {role: seat['hole'] for role, seat in proof[proof_key].items()}
                    for role, hole in holes.items():
                        self.proposed_candidate_holes[ident][role].add(hole)
                    proposed[ident] = {'status': 'proposed', 'candidate_holes': holes}
            return proposed
        return {ident: write_measured_seats(state, obj, proof, proof[proof_key], frames)
                for ident, (obj, proof) in proposals.items()
                if all(len(claimants[seat['hole']]) == 1 for seat in proof[proof_key].values())}

    def unbound_jumper_routes(self):
        state = self.state
        names = pending_jumper_names(state.current, state.sources)
        if not self.verify_jumper_contacts or not names:
            return []
        try:
            geometry = self.measure_jumpers()
        except INPUT_ERRORS + (OSError,):
            return []
        if geometry is None:
            return []
        frames, menus, traces, _ = geometry
        by_view = {frame.metadata['view_id']: frame for frame in frames.values()}
        return jumper_identity_routes(names, state.current, by_view, menus, traces, state.images.board,
                                      self.history, self.router._crop)

    def resolve_packages(self, reply, image_ids, *, target=None, opening=False, use_notch_rgb=False):
        if not opening and not target:
            return {}
        evidence = reply.get('evidence')
        evidence = evidence if isinstance(evidence, dict) else {}
        landmarks = evidence.get('package_landmarks')
        landmarks = landmarks if isinstance(landmarks, list) else []
        state = self.state
        known_ids = {obj['id'] for obj in state.recorded['instances']}
        seen_conflicts = set()
        seen_seated = set()
        for field, statuses in (
                ('package_seating', {'raised', 'tilted', 'not_seated'}),
                ('observations', {'open', 'visibly_free', 'bent_clear_of_board'})):
            claims = evidence.get(field)
            for claim in claims if isinstance(claims, list) else ():
                if (isinstance(claim, dict) and isinstance(claim.get('object_id'), str)
                        and isinstance(claim.get('image_id'), str) and claim['image_id'] in image_ids
                        and claim['object_id'] in known_ids
                        and (opening or claim['object_id'] == target)):
                    status = claim.get('status')
                    if isinstance(status, str) and status in statuses:
                        self.package_conflicts.add(claim['object_id'])
                        seen_conflicts.add(claim['object_id'])
                    elif field == 'package_seating' and status == 'seated':
                        seen_seated.add(claim['object_id'])
        if not opening and target in seen_seated and target not in seen_conflicts:
            self.package_conflicts.discard(target)
        receipts = {}
        retracted = {}
        scoped = self.package_conflicts if opening else ({target} & self.package_conflicts)
        for ident in self.inferred_package_holes.keys() & scoped:
            receipt = retract_geometry(state, ident, self.inferred_package_holes[ident])
            retracted[ident] = receipt
            if receipt.get('status') != 'withheld':
                del self.inferred_package_holes[ident]
        trimmers = [obj for obj in state.recorded['instances'] if obj['category'] == 'potentiometer']
        for obj in state.recorded['instances']:
            ident, kind = obj['id'], obj['category']
            if not opening and ident != target:
                continue
            if kind == 'ic' or kind in LEGACY_DIP8:
                # Rigid DIP8 geometry derives buried footprints once housing, orientation, and seating hold.
                receipts[ident] = resolve_chip(state, obj, landmarks if opening or ident == target else [],
                                               image_ids, visible_contradiction=ident in self.package_conflicts,
                                               originals=self.originals if opening and use_notch_rgb else ())
                if (receipts[ident].get('status') == 'withheld'
                        and receipts[ident].get('reason') == 'conflicting_marked_ends'
                        and ident in self.inferred_package_holes):
                    retracted[ident] = retract_geometry(state, ident, self.inferred_package_holes[ident])
                    if retracted[ident].get('status') != 'withheld':
                        del self.inferred_package_holes[ident]
            elif trimmers == [obj]:
                boxes = full_view_boxes(state.sources, ident, state.frames, state.images.views)
                self.trimmer = estimate(self.public, observed_views={frame['view_id'] for frame in state.frames.values()},
                                        body_regions=boxes, check_seating=True)
                if ident in self.package_conflicts:
                    receipt = {'object': ident, 'status': 'withheld', 'reason': 'visible_package_or_lead_conflict'}
                else:
                    updated, receipt = complete_trimmer(state.recorded, self.trimmer, state.images.board, state.sources,
                                                        preserve_contacts=True, require_seated=True)
                    receipt = {**receipt, 'fit_status': self.trimmer['status'], 'object': ident}
                    receipt = commit_trimmer(state, updated, receipt)
                if receipt['status'] != 'already_equal' or self.trimmer_writeback['status'] != 'applied':
                    self.trimmer_writeback = receipt
                receipts[ident] = receipt
        for ident, receipt in receipts.items():
            if receipt.get('seating'):
                self.package_seating[ident] = receipt['seating']
            if receipt.get('geometry_inferred_holes'):
                self.inferred_package_holes.setdefault(ident, {}).update(receipt['geometry_inferred_holes'])
            if retracted.get(ident):
                receipt['geometry_retraction'] = retracted[ident]
        return receipts

    def package_hints(self):
        scene, images = self.state.current, self.state.images
        trimmer_ids = [obj['id'] for obj in scene['instances'] if obj['category'] == 'potentiometer']
        if len(trimmer_ids) == 1 and self.trimmer is None and not self.infer_package_contacts:
            self.trimmer = estimate(self.public, observed_views=[item.frame['view_id'] for item in self.originals])
        proposals = {}
        for obj in scene['instances']:
            if obj['category'] == 'ic' or obj['category'] in LEGACY_DIP8:
                hint = chip_review_hint(obj, images.holes, images.views, self.state.frames, self.state.sources)
                if self.infer_package_contacts:
                    for item in hint['by_view'].values():
                        if item['purpose'] == 'contact_seating':
                            item['purpose'] = 'package_seating'
                proposals[obj['id']] = hint
            elif trimmer_ids == [obj['id']] and self.trimmer is not None:
                proposals[obj['id']] = trimmer_review_hint(self.trimmer, obj, images.holes, images.views, self.state.sources,
                                                            whole_package=self.infer_package_contacts)
            if obj['id'] in self.inferred_package_holes and obj['id'] in proposals:
                proposals[obj['id']]['geometry_inferred_holes'] = self.inferred_package_holes[obj['id']]
        return proposals

    def observation_routes(self, hints, support, proposal, evidence):
        state = self.state
        yield from self.router.ranked_routes(
            state.current, state.sources, frames=state.frames, evidence=evidence, history=self.history,
            proposal=proposal, visual_support=support, package_hints=hints, verified_contacts=state.verified_contacts)
        yield from self.named_resistor_routes()
        yield from self.unbound_jumper_routes()
        yield from resistor_body_routes(self.unbound_bodies, self.history)

    def named_resistor_routes(self):
        for body in self.resistor_contact_reviews:
            if 'bound_contact_roles' in body:
                locked = self.state.verified_contacts.get(body['object_id'], {})
                roles = [role for role in body['bound_contact_roles'] if role not in locked]
                if not roles:
                    continue
                body = {**body, 'bound_contact_roles': roles}
            yield from resistor_body_routes([body], self.history)

    def choose(self, hints, support, proposal, evidence):
        """Keep the historical single-route API for the existing replay scripts."""
        state = self.state
        chosen = self.router.choose(state.current, state.sources, frames=state.frames, evidence=evidence,
                                    history=self.history, proposal=proposal, visual_support=support, package_hints=hints,
                                    verified_contacts=state.verified_contacts,
                                    prioritize_named_connections=self.prioritize_named_connections)
        if (chosen is None or chosen['requires_shared_fallback']
                or chosen.get('score_components', {}).get('topology_relevance') == 'precision_only'):
            return (next(self.named_resistor_routes(), None) or next(iter(self.unbound_jumper_routes()), None)
                    or next(resistor_body_routes(self.unbound_bodies, self.history), None) or chosen)
        return chosen

    def note_jumper_identity(self, claims, route):
        """Register marks only if they align with the selected physical wire in the delivered crop."""
        if self.jumper_geometry is None or not isinstance(claims, list):
            return []
        state = self.state
        action = route['action']
        allowed = {obs for obs, frame in state.frames.items() if frame['view_id'] == action['view']
                   and frame['rect_native'] == action['rect'] and frame['display_scale'] > 1}
        first = len(state.sources)
        state.note_sources([claim for claim in claims if isinstance(claim, dict)
                            and claim.get('object_id') in route['inventory_candidates']
                            and isinstance(claim.get('image_id'), str) and claim['image_id'] in allowed])
        marked = {source['object'] for source in state.sources[first:] if source.get('body_points_native')}
        selected = []
        if len(marked) == 1:
            ident, = marked
            frames, menus, _, _ = self.jumper_geometry
            by_view = {frame.metadata['view_id']: frame for frame in frames.values()}
            matches, _ = associate_inventory(inventory_from_sources(state.current, state.sources), menus, by_view)
            if matches.get(ident, {}).get('track_id') == action['track_id']:
                selected = [source for source in state.sources[first:] if source['object'] == ident
                            and source.get('body_points_native')]
        del state.sources[first:]
        state.sources.extend(selected)
        return selected

    def note_body_identity(self, claims, action):
        """Accept only body regions corresponding to the selected physical candidate."""
        candidate = next((body for body in self.unbound_bodies if body['body_id'] == action.get('body_id')), None)
        if candidate is None or not isinstance(claims, list):
            return []
        state = self.state
        missing = {obj['id'] for obj in state.current['instances'] if obj['category'] == 'resistor'}
        missing.difference_update(source['object'] for source in state.sources if source.get('kind') != 'legacy_body_region')
        prior_count = len(state.sources)
        state.note_sources([claim for claim in claims if isinstance(claim, dict) and claim.get('object_id') in missing])
        compatible = []
        for source in state.sources[prior_count:]:
            anchor = candidate['views'].get(source['view_id'])
            if anchor is None:
                continue
            x, y = anchor['point_native']
            left, top, right, bottom = source['rect_native']
            bounds = anchor['rect_native']
            contains = left <= x < right and top <= y < bottom
            local = right - left <= 2 * (bounds[2] - bounds[0]) and bottom - top <= 2 * (bounds[3] - bounds[1])
            if contains and local:
                compatible.append({**source, 'point_native': anchor['point_native'], 'kind': 'recovered_resistor_body'})
        del state.sources[prior_count:]
        if len({s['object'] for s in compatible}) != 1 or len({s['view_id'] for s in compatible}) < 2:
            return []
        state.sources.extend(compatible)
        return compatible

    def finish(self):
        if self.infer_package_contacts or self.propose_cv_only:
            return self.state.current, self.trimmer_writeback
        if self.trimmer is None:
            return self.state.current, {'status': 'no_trimmer_in_inventory'}
        return complete_trimmer(self.state.current, self.trimmer, self.state.images.board, self.state.sources,
                                preserve_contacts=True)

    def physical_jumper_overlay(self, scene):
        state = self.state
        try:
            geometry = self.measure_jumpers() if pending_jumper_names(scene, state.sources) else None
            if geometry is None:
                return {'status': 'no_supported_unassigned_jumper', 'bridges': []}
            frames, _, traces, readers_used = geometry
            projection, bridges = project_unassigned_jumpers(scene, state.sources, traces, frames, state.frames,
                                                             state.images)
            if not bridges:
                return {'status': 'no_supported_unassigned_jumper', 'bridges': [], 'reader_sha256': readers_used}
            electrical = compile_report(projection, state.images)
            if electrical['status'] != 'compilable':
                return {'status': 'withheld_occupancy_conflict', 'bridges': [], 'conflicts': electrical['conflicts']}
            return {'status': 'compiled', 'bridges': bridges, 'scene': projection, 'electrical': electrical,
                    'reader_sha256': readers_used}
        except INPUT_ERRORS + (OSError,) as error:
            return {'status': 'verification_failed', 'bridges': [], 'detail': str(error)}
