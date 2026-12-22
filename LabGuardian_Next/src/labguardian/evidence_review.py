"""Review claims, resolve dependencies and distinguish recovery from visual decisions."""

from collections import Counter

from .contact_review import ContactReview, review_priority, supports_hole
from .files import save
from .global_review import BoardReview, repair_image_references
from .passive_leads import supports_passive_lead_geometry
from .passive_review import PassiveReview
from .sequential_review import SequentialReview, PACKAGE_CATEGORIES, pending_pins
from .state import INPUT_ERRORS, contacts
from .tool_loop_protocol import SOM, decode_action, normalize_action_envelope
from .tool_loop_response import truncated_response
from .tool_loop_state import _edit_position


class EvidenceReview(SequentialReview):
    """One object at a time, with explicitly scoped exceptions for disputed contacts."""

    def __init__(self, run):
        super().__init__(run)
        self.confirmed = {}
        self.disputes = {}
        self.dispute_history = {}
        self.visits = Counter()
        self.attempts_on_object = 0
        self.no_progress = 0
        self.deferred = []
        self.failures = Counter()
        self.truncations = Counter()
        self.passive = None
        self.passive_evidence = {}
        self.passive_geometry = {}
        self.passive_relocations = set()
        self.initial_passive_holes = {}
        self.contact_review = ContactReview(run) if getattr(self.policy, 'passive_review', None) == 'blind_active' else None
        self.passive_sessions = {}
        self.package_guides = {}
        self.automatic_complements = set()
        self.visual_records = {}
        self.deferred_pins = set()
        if getattr(self.policy, 'passive_review', 'legacy') != 'legacy':
            selected = getattr(run, 'config', {}).get('passive_review_targets')
            self.initial_passive_holes = {obj['id']: {pin['label']: pin.get('hole') for pin in obj['pins']}
                                          for obj in run.state.current['instances']
                                          if supports_passive_lead_geometry(obj)
                                          and (selected is None or obj['id'] in selected)}
            if selected is not None:
                if set(selected) != self.initial_passive_holes.keys():
                    raise ValueError('passive_review_targets must name registered passive components')
                self.queue = type(self.queue)(ident for ident in self.queue if ident in self.initial_passive_holes)
        if self.contact_review:
            priority = review_priority(run.config.get('review_topology_hint', []))
            scores = Counter()
            for obj in run.state.current['instances']:
                scores[obj['id']] = sum(priority[obj['id'], pin['label']] * (1 if pin.get('hole') else 2)
                                        for pin in obj['pins'] if not pin.get('external'))
            self.queue = type(self.queue)(sorted(self.queue, key=lambda ident: -scores[ident]))
        self.board_review = BoardReview(self) if getattr(self.policy, 'global_review', False) else None
        self.coverage_repairs = set()

    def pending(self, *, include_deferred=False):
        if self.board_review:
            return self.board_review.pending()
        pending = pending_pins(self.run)
        if self.passive_evidence or self.contact_review:
            occupied = {endpoint for row in self._current_conflicts().values() for endpoint in row['endpoints']}
            reviewed = set(self.passive_evidence) | (self.contact_review.reviewed if self.contact_review else set())
            pending = {ident: [pin for pin in pins if (ident, pin) not in reviewed or (ident, pin) in occupied]
                       for ident, pins in pending.items()}
            pending = {ident: pins for ident, pins in pending.items() if pins}
        for obj in self.run.state.current['instances']:
            for pin in obj['pins']:
                key = (obj['id'], pin['label'])
                already_reviewed = self.contact_review and key in self.contact_review.reviewed
                if (pin.get('external') is None and key not in self.confirmed
                        and key not in self.passive_evidence and not already_reviewed):
                    pins = pending.setdefault(obj['id'], [])
                    if pin['label'] not in pins:
                        pins.append(pin['label'])
        if include_deferred or not self.deferred_pins:
            return pending
        pending = {ident: [pin for pin in pins if (ident, pin) not in self.deferred_pins]
                   for ident, pins in pending.items()}
        return {ident: pins for ident, pins in pending.items() if pins}

    def _current_conflicts(self):
        conflicts, _ = contacts(self.run.state.current, self.run.images.board)
        return {hole: {'hole': hole, 'endpoints': endpoints} for hole, endpoints in sorted(conflicts.items())}

    def _refresh_disputes(self, current_conflicts):
        self.disputes = dict(self.dispute_history.get(self.current, {}))
        self.disputes.update({hole: row for hole, row in current_conflicts.items()
                              if any(owner == self.current for owner, _ in row['endpoints'])})

    def _begin_object(self, attempt):
        self.attempts_on_object = self.no_progress = 0
        self.passive = None
        if self.board_review:
            task = self.board_review.select()
            self.queue.clear()
            if task is None:
                return None
            self.queue.append(task.object_id)
        result = super()._begin_object(attempt)
        if self.current is not None:
            self._refresh_disputes(self._current_conflicts())
            self.visits[self.current] += 1
            sources = [source for source in self.run.state.sources if source['object'] == self.current]
            if (not self.board_review and self.passive is None and self.policy.mode == 'active'
                    and self.categories[self.current] not in PACKAGE_CATEGORIES and sources
                    and not any(source['view_id'] == self.run.review_base_view for source in sources)):
                # The overhead crop is projected from another camera, not a confirmed body location.
                # Deliver the camera where this instance was actually observed before asking for contacts.
                side = sources[0]['view_id']
                try:
                    supplemental = self.run.apply_tool(0, 'inspect_marked_holes', {
                        'object_id': self.current, 'view_id': side, 'paired': False})
                    result = {'status': 'observed', 'initial_observation': result,
                              'localization_complement': supplemental,
                              'reason': 'no_confirmed_body_region_in_primary_view'}
                except ValueError as exc:
                    result = {**(result or {}), 'localization_warning': str(exc)}
        return result

    def _first_observation(self, attempt):
        if self.current in self.initial_passive_holes:
            obj = next(obj for obj in self.run.state.current['instances'] if obj['id'] == self.current)
            if self.current not in self.passive_sessions:
                self.passive_sessions[self.current] = PassiveReview(self, obj)
            self.passive = self.passive_sessions[self.current]
            self.passive_geometry[self.current] = self.passive.observation.proof
            if self.contact_review and self.contact_review.book is not None:
                self.contact_review.book.add_passive(self.current, self.passive.observation)
            if self.board_review:
                task = self.board_review.task
                followup = self.board_review.complements.get((self.current, task.pins[0]))
                if task.kind == 'primary':
                    self.passive.followup = None
                elif followup and followup['view'] == task.view:
                    self.passive.followup = followup
                else:
                    history = self.contact_review.history.get((self.current, task.pins[0]), ())
                    self.passive.followup = {'pin': task.pins[0], 'view': task.view,
                        'claim': history[-1] if history else None, 'reasons': list(task.reasons)}
            return None
        task = self.board_review.task if self.board_review else None
        if task and task.kind == 'complement':
            args = {'object_id': self.current, 'view_id': task.view, 'paired': False}
            try:
                outcome = self.run.apply_tool(2 * attempt - 1, 'inspect_marked_holes', args)
            except ValueError as error:
                outcome = {'status': 'local_crop_unavailable', 'error': str(error)}
        else:
            outcome = super()._first_observation(attempt)
        if self.contact_review and self.categories[self.current] in PACKAGE_CATEGORIES:
            if not task or task.kind != 'complement':
                self.package_guides[self.current] = (outcome or {}).get('proposal') or {}
                if self.contact_review.book is not None:
                    self.contact_review.book.add_pose(self.current, self.package_guides[self.current],
                                                     (outcome or {}).get('image_ids', []), self.run.choices)
        return outcome

    def _package_anchors(self):
        if self.contact_review.book is not None:
            anchors = {}
            for (ident, pin), rows in self.contact_review.history.items():
                if ident != self.current:
                    continue
                holes = {row['hole'] for row in rows if supports_hole(row)}
                if len(holes) == 1:
                    anchors[pin] = next(iter(holes))
            return anchors
        return {pin: row['hole'] for (ident, pin), row in self.contact_review.final.items()
                if ident == self.current and row['hole']}

    def _request(self, attempt):
        task = self.board_review.task if self.board_review else None
        if self.passive is not None:
            return self.passive.request(attempt, task.pins if task else self.pending()[self.current])
        request = super()._request(attempt)
        if task:
            request['current_target']['pins'] = list(task.pins)
            if task.kind == 'complement' and not self.run.recent_observations:
                request['images'] = [row for row in self.run.opening_records if row['frame']['view_id'] == task.view]
                request['current_target']['default_image_id'] = request['images'][0]['frame']['observation']
            # The first review sees candidate geometry and a conflict count, without S0 hole labels.
            if task.kind != 'complement':
                for field in ('hole_conflicts', 'rejected_hole_conflicts', 'pending_guided_contacts', 'unresolved_pins'):
                    request.pop(field, None)
            request['prompt'] = request['prompt'].replace(
                'The program moves to the next object after a complete commit or skip.',
                'The program ranks unresolved leads across the board after each observation.')
        request['prompt'] = request['prompt'].replace('"choice_id":"A"', '"hole_id":"<visible hole name>"')
        request['recovery_policy'] = 'evidence_v2'
        request['current_target']['initial_holes_are_unverified'] = True
        if images := (self.run.tool_result or {}).get('image_ids', []):
            request['current_target']['default_image_id'] = images[0]
        request['current_target']['reviewed_pins'] = [pin for owner, pin in self.confirmed if owner == self.current]
        request['current_target']['identity_evidence'] = next(
            (item for item in getattr(self.run, 'identity_readiness', []) if item['object_id'] == self.current), None)
        request['prompt'] += (
            ' Initial holes are hypotheses, including filled holes. Check every pin listed in current_target. '
            'Select the metal lead endpoint, not the hole underneath the component body. '
            'If the target is missing from this crop or its lead reaches the edge, request a broader window or '
            'a different camera; none of the current marks may be correct. '
            'Return the single action JSON only. A format correction must preserve your intended visual choice.')
        request['tool_arguments'] = {
            'commit_contacts': {'edits': [{'pin': '<current target pin>', 'choice_id': '<printed hole label>'}]},
            'inspect_marked_holes': {'view_id': '<available view>', 'window': {'row': 'a-e', 'cols': [20, 26]}},
            'skip_object': {'reason': '<why remaining pins should be left unknown>'},
        }
        request['prompt'] += (' Ordinary inspect_marked_holes crops use stable hole names such as d32 across views. '
                              'Copy the printed label or submit hole_id directly. Package pose guides may retain '
                              'lettered choices: use their own choice mapping and cite the specific image_id. '
                              'Optional window uses row and cols as shown in tool_arguments. Omit window to '
                              'use the current object neighborhood. The default_image_id names the latest first image; '
                              'cite image_id explicitly when using a different image.')
        if self.policy.mode == 'fixed':
            request['prompt'] = request['prompt'].replace('overhead', 'fixed view')
            request['prompt'] += f' Only {self.policy.fixed_view} is allowed. Paired crops and package pose are unavailable.'
        if self.disputes and not (task and task.kind != 'complement'):
            request['conflict_review'] = list(self.disputes.values())
            request['prompt'] += (
                ' A hole conflict does not establish which object is wrong. You may inspect either object named '
                'in conflict_review. Correct the disputed pins in one atomic commit_contacts call, '
                'naming the object_id for each edit and citing an image_id for each hole claim. '
                'Set state to unknown for a pin whose hole you cannot support. Confirm a remaining claim only '
                'if you can visually assign the lead. Repeating the occupied hole cannot resolve the conflict.')
        if self.run.feedback and self.run.feedback.get('error_kind') == 'response_format':
            request['response_format_example'] = {
                'action': 'commit_contacts', 'arguments': {'edits': [
                    {'pin': request['current_target']['pins'][0], 'hole_id': '<visible hole name>'}]}}
        if self.contact_review:
            request.pop('contacts', None)
            request['prompt'] += ' Treat every guide as a candidate. A clear metal path can support another visible hole.'
            category = self.categories[self.current]
            if category in PACKAGE_CATEGORIES:
                anchors = self._package_anchors()
                request['package_anchor_holes'] = anchors
                proposal = self.package_guides.get(self.current, {})
                groups = proposal.get('orientation_groups') or []
                if anchors and groups:
                    request['orientations_consistent_with_anchors'] = [
                        group['holes'] for group in groups
                        if all(group['holes'].get(pin) == hole for pin, hole in anchors.items())]
                request['prompt'] += (' Use visually reviewed anchor leads and package spacing to check remaining '
                                      'relative positions. If the orientation still disagrees, verify the visible '
                                      'lead and face. A prior anchor may need correction.')
            elif category == 'wire':
                request['prompt'] += (' Keep the registered wire body in view. Follow the same jacket through '
                                      'crossings using its color, continuity and projected body marks. A trace '
                                      'ending mid-jacket does not establish the metal endpoint.')
            if self.contact_review.terminal_review:
                wire = self.contact_review.wires.get(self.current, {})
                if wire.get('kind') == 'external_lead':
                    request['terminal_measurements'] = [
                        {'hole': row['hole'], 'views': [
                            {'camera': hit['view'], 'kind': hit['kind'], 'from_entry': hit['direct_public_anchor']}
                            for hit in row['observations']]}
                        for row in wire.get('terminals', ())
                        if any(hit['kind'] != 'jacket_end' for hit in row['observations'])]
                    request['prompt'] += (' Follow the registered instrument lead from its entry. Check whether '
                        'each proposed metal tip belongs to this lead. A different visible hole or unknown is valid.')
                elif category == 'scope_probe':
                    request['prompt'] += (' Follow the straight handle axis toward its narrow tip. Check the '
                        'projected aperture against the visible tip and adjacent holes. Use unknown if unresolved.')
        return request

    def _allowed_objects(self):
        if self.contact_review and self.contact_review.book is not None:
            related = {ident for pair in self.board_review.identity_holds()
                       if self.current in pair for ident in pair}
            return related | {self.current} | {owner for row in self.disputes.values()
                                              for owner, _ in row['endpoints']}
        if self.board_review and self.board_review.task.kind != 'complement':
            return {self.current}
        return {self.current} | {owner for row in self.disputes.values() for owner, _ in row['endpoints']}

    def _apply(self, attempt, action, arguments, request):
        if action == 'skip_object':
            if self.board_review:
                claims = {(self.current, pin): {'hole': None, 'image_id': None, 'visual': 'unclear', 'passed_hole': None}
                          for pin in request['current_target']['pins']}
                self._record_claims(claims)
                return self.reconcile(attempt, dict.fromkeys(claims))
            wire_abstention = self.contact_review and self.categories[self.current] == 'wire'
            if wire_abstention:
                self._record_wires({self.current: [row['frame']['observation'] for row in request['images']]})
                claims = {(self.current, pin): {'hole': None, 'image_id': None, 'visual': 'unclear', 'passed_hole': None}
                          for pin in self.pending().get(self.current, ())}
                for key, claim in claims.items():
                    self.contact_review.record(key, claim)
                if claims and all(self.contact_review.candidates(key) for key in claims):
                    return self.reconcile(attempt, dict.fromkeys(claims))
            if self.contact_review:
                possible = self._complement_unresolved(attempt, request)
                if possible is not None:
                    return possible
            if wire_abstention and claims:
                return self.reconcile(attempt, dict.fromkeys(claims))
            skipped = super()._apply(attempt, action, arguments, request)
            pending = self.pending().get(self.current, [])
            edits = [{'object_id': self.current, 'pin': pin, 'state': 'unknown'} for pin in pending]
            if edits:
                result = self._commit(attempt, {'edits': edits})
                if result['status'] not in ('applied', 'unchanged'):
                    return result
                skipped.update(retracted_pins=pending, revisions=result['revisions'])
            return skipped
        allowed = self._allowed_objects()
        if action != 'commit_contacts':
            if arguments['object_id'] not in allowed:
                raise ValueError('Observe the current object or an explicitly disputed object only')
            outcome = self.run.apply_tool(2 * attempt, action, arguments)
            if (self.contact_review and self.contact_review.book is not None
                    and action == 'inspect_package_pose' and outcome.get('proposal')):
                ident = arguments['object_id']
                self.package_guides[ident] = outcome['proposal']
                self.contact_review.book.add_pose(ident, outcome['proposal'], outcome['image_ids'],
                                                 outcome['choices'].values())
            return outcome
        visible = {record['frame']['observation'] for record in request['images']}
        objects = {obj['id']: obj for obj in self.run.state.current['instances']}
        edits = arguments['edits']
        for edit in edits:
            ident = edit['object_id']
            if ident not in allowed:
                raise ValueError('Edit the current object or an explicitly disputed object only')
            pins = {pin['label'] for pin in objects[ident]['pins'] if not pin.get('external')}
            if edit.get('pin') not in pins:
                raise ValueError(f'Select a board-side pin of {ident}: {sorted(pins)}')
            if edit.get('image_id') is not None and edit['image_id'] not in visible:
                raise ValueError('Cite an image delivered in the current request')
            if edit.get('state') not in (None, 'unknown'):
                raise ValueError('Commit a board hole or explicitly retract to unknown')
        if all(edit['object_id'] == self.current for edit in edits) or (
                self.contact_review and self.contact_review.structured):
            claims = self._claims(arguments) if self.contact_review else None
            if claims is not None:
                self._record_wires({ident: [row['frame']['observation'] for row in request['images']]
                                    for ident, _ in claims})
                self._record_claims(claims)
                if self.board_review:
                    proposal = (request.get('latest_observation') or {}).get('proposal') or {}
                    self.board_review.record_questions(claims, proposal)
            comparison = None if self.board_review else self._compare_overhead(attempt, edits)
            if comparison is not None:
                return comparison
            if claims is not None:
                if not self.board_review and self._missing_contact_evidence(claims):
                    possible = self._complement_unresolved(attempt, request)
                    if possible is not None:
                        return possible
                return self.reconcile(attempt, {key: None for key in claims})
        return self._commit(attempt, arguments)

    def _missing_contact_evidence(self, claims):
        if any(not supports_hole(claim) and not self.contact_review.candidates(key) for key, claim in claims.items()):
            return True
        category = self.categories[self.current]
        if category == 'wire':
            proposal = (self.run.tool_result or {}).get('proposal') or {}
            return proposal.get('matching_track_count', 0) > 1
        if category in PACKAGE_CATEGORIES:
            proposal = self.package_guides[self.current]
            alternatives = [row['holes'] for row in proposal.get('orientation_groups') or ()]
            if proposal.get('nominal_holes'):
                alternatives.append(proposal['nominal_holes'])
            visible = {**self._package_anchors(), **{pin: row['hole'] for (_, pin), row in claims.items()}}
            return bool(alternatives and not any(all(pin not in candidate or candidate[pin] == hole
                                                     for pin, hole in visible.items()) for candidate in alternatives))
        return False

    def _record_wires(self, images_by_object):
        for ident, frames in images_by_object.items():
            if self.categories[ident] != 'wire':
                continue
            tools = self.run.observation_tools
            roles = tuple(pin['label'] for pin in tools._object(ident)['pins'] if not pin.get('external'))
            evidence = tools.wire_evidence(ident)
            self.contact_review.record_wire(ident, roles, evidence, frames)

    def _record_claims(self, claims):
        if self.board_review:
            self.board_review.record_independent(claims)
        recent = self.run.tool_result or {}
        for key, claim in claims.items():
            ident, pin = key
            proposal = self.package_guides.get(ident)
            guide = None
            if proposal:
                guide = {'kind': 'package_pose', 'status': proposal.get('status'),
                         'orientation_holes': list(dict.fromkeys(
                             row['holes'][pin] for row in proposal.get('orientation_groups') or ()
                             if pin in row['holes'])),
                         'nominal_hole': (proposal.get('nominal_holes') or {}).get(pin)}
            elif (self.categories[ident] == 'wire' and recent.get('object_id') == ident
                  and claim['image_id'] in recent.get('image_ids', ())):
                proposal = recent.get('proposal') or {}
                guide = {field: proposal[field] for field in ('kind', 'status', 'registered_color_hint',
                          'witness_views', 'matching_track_count', 'endpoint_hypotheses') if field in proposal}
            self.contact_review.record(key, claim, guide=guide)
        self.contact_review.record_component_claims(claims)

    def _complement_unresolved(self, attempt, request):
        key = self.current, tuple(request['current_target']['pins'])
        if key in self.automatic_complements:
            return None
        seen = {row['frame']['view_id'] for row in request['images']}
        sources = self.run.state.sources
        proposal = (self.run.tool_result or {}).get('proposal') or {}
        views = dict.fromkeys([*proposal.get('views_in_order', []),
                               *(row['view_id'] for row in sources if row['object'] == self.current),
                               *self.run.observation_tools.allowed_views])
        unused = next((view for view in views if view not in seen
                       and view in self.run.observation_tools.allowed_views), None)
        if unused is None:
            return None
        self.automatic_complements.add(key)
        try:
            observed = self.run.apply_tool(2 * attempt, 'inspect_marked_holes',
                                          {'object_id': self.current, 'view_id': unused, 'paired': False})
        except ValueError:
            return None
        return observed if observed['status'] == 'observed' else None

    def _claims(self, arguments):
        """Use the same image and named-hole validation as the state writer."""
        run = self.run
        claims = {}
        observations = {(row['object_id'], row['pin']): row for row in arguments.get('observations', ())}
        for edit in arguments['edits']:
            key = edit['object_id'], edit['pin']
            if key in claims:
                raise ValueError('A contact can only be assigned once per answer')
            position, evidence = run.state._confirmed_position(
                *key, _edit_position(edit), observations.get(key, {}), run.state.frames, run.choices,
                self.policy.require_choice_lead, self.policy.allow_hole_projection)
            hole = position.get('hole_id')
            claims[key] = {'hole': hole, 'image_id': evidence.get('image_id'),
                           'visual': 'endpoint_visible' if hole else 'unclear', 'passed_hole': None}
            if key in self.coverage_repairs:
                claims[key]['visual'] = 'coverage_only'
        return claims

    def reconcile(self, attempt, compared, result=None):
        review = self.contact_review
        if review.book is not None:
            # Parsed observations have already been retained. No local edit
            # consumes a candidate before the board-level assignment.
            return {'status': 'observed', 'action': 'evidence_recorded'}
        if result is None:
            result = review.settle(attempt, compared)
        pending = result.get('action') == 'schedule_joint_contact_review'
        if pending:
            review.joint['compared'] = compared
            if self.board_review and self.board_review.coverage_remaining():
                self.board_review.park_joint(review.joint)
                review.joint = None
        elif result['status'] == 'inconclusive' and not self.board_review:
            result['status'] = 'observed'
            review.reviewed.update(compared)
        decisions = {(row['object_id'], row['pin']): row for row in result.get('contact_decisions', [])}
        review.reviewed.update(key for key, row in decisions.items() if row.get('hole') or not self.board_review)
        pins = {}
        for key in dict.fromkeys([*compared, *decisions]):
            ident, pin = key
            history = review.history[key]
            decision = review.final.get(key)
            hole = decision.get('hole') if decision else None
            agreeing = {row['view'] for row in history if row['hole'] == hole and supports_hole(row)}
            contradictions = {row['hole'] for row in history if row['hole']} - {hole}
            if hole and len(agreeing) > 1:
                self.confirmed[key] = {'hole': hole, 'image_id': decision['image_id'], 'review_attempt': attempt}
            else:
                self.confirmed.pop(key, None)
            if ident not in self.initial_passive_holes:
                continue
            old = compared.get(key) or self.passive_evidence.get(key) or {}
            row = {**old, 'initial_prediction': self.initial_passive_holes[ident][pin],
                   'independent_answer': old.get('independent_answer') or (history[0] if history else None),
                   'final_answer': decision, 'visually_reviewed': bool(history), 'independent_support': len(agreeing) > 1,
                   'contradictions': ['visual_candidates_disagree'] if contradictions else [],
                   'insufficient_evidence': pending or not hole, 'evidence_status': (
                       'contradiction' if pending or contradictions else 'independently_supported' if len(agreeing) > 1
                       else 'single_view_support' if hole else 'insufficient_evidence'),
                   'complement': old.get('complement'), 'visual_history': list(history)}
            if not pending:
                self.passive_evidence[key] = row
            pins[f'{ident}.{pin}'] = row
        return {**result, 'action': result.get('action', 'passive_contact_review' if self.passive else 'contact_review'),
                'pin_evidence': pins}

    def _joint_request(self, attempt):
        joint = self.contact_review.joint
        if 'request' not in joint:
            run = self.run
            deliveries, images, targets, shared = {}, {}, [], {}
            for key in joint['keys']:
                ident, pin = key
                history = self.contact_review.history.get(key, ())
                cached = {row['image_id'] for row in history if row['image_id'] in self.visual_records}
                seen = {row['view'] for row in history}
                available = sorted(set(run.observation_tools.allowed_views) - seen)
                new_view = next(iter(available), None)
                passive = self.passive_sessions.get(ident)
                focus = joint['holes']
                if 'affected_links' in joint:
                    if key not in joint['disputed_keys'] and not passive:
                        focus = self.board_review.connectivity.groups.get(key, (None, []))[1] or focus
                    # Compare both leads near the disputed sites, with each target's
                    # own crop and citations. Prefer a camera that separates the sites.
                    if self.board_review.fixed_schedule:
                        new_view = next((v for v in run.images.views if v in available), None)
                    else:
                        new_view = max(available, key=lambda view: self.board_review._view_value(
                            ident, {pin: focus}, view), default=None)
                view = (new_view if 'affected_links' in joint else
                        passive.observation.complement(pin, seen) if passive else None)
                if passive and view:
                    delivery, records, _ = passive._image(view, [pin], focus)
                    fresh = [(delivery, records)]
                elif new_view:
                    run.observation_sequence += 1
                    try:
                        item = run.observation_tools.inspect_marked_holes(run.observation_sequence, new_view, ident,
                            pin=pin, paired=False, comparison_holes=focus)
                    except ValueError:
                        fresh = []
                    else:
                        records_by_id = {row['frame']['observation']: row for row in item.records}
                        fresh = [(delivery, [records_by_id[delivery.frame['observation']]])
                                 for delivery in item.deliveries]
                else:
                    fresh = []
                target_images = []
                for delivery, records in [*(self.visual_records[image] for image in sorted(cached)), *fresh]:
                    image = delivery.frame['observation']
                    fingerprint = (delivery.frame['view_id'], tuple(delivery.frame['rect_native']),
                                   tuple(record.get('marked_sha256', record['sha256']) for record in records))
                    shared_image = shared.setdefault(fingerprint, image)
                    target_images.append(shared_image)
                    if shared_image != image:
                        continue
                    deliveries[image] = delivery
                    for record in records:
                        images[record['image'], record.get('marked_image')] = record
                # An image can show more than one target. Each edit still cites a frame provided for that target.
                targets.append({'object_id': ident, 'pin': pin, 'image_ids': target_images,
                                'visual_claims': list(history)})
            joint['deliveries'] = list(deliveries.values())
            joint['request'] = {'stage': 'review', 'agent_architecture': 'tool_loop_v1',
                                'recovery_policy': 'evidence_v2', 'joint_contact_review': {
                                    'keys': joint['keys'], 'targets': targets, 'reason': joint['reason']},
                                'images': list(images.values()), 'available_tools': ['commit_contacts'],
                                'tool_transport': 'json', 'review_interface': SOM, 'direct_hole_commits': True,
                                'prompt': ('Trace each listed physical lead from its own body using its supplied images. '
                                           'Existing claims are evidence with no ownership priority. Assign all listed '
                                           'leads together, using distinct holes. You can retain or exchange claims, '
                                           'select another visible hole, or use state unknown. Return one '
                                           'commit_contacts action with an edit for every target. Each edit uses '
                                           'object_id and pin and either hole_id with its image_id, or state unknown.')}
            if 'affected_links' in joint:
                joint['request']['joint_contact_review']['candidate_holes'] = joint['holes']
                joint['request']['prompt'] += (
                    ' Compare the insertion sites against the same board coordinates. '
                    'Different holes in one conductive strip are legal. Candidate holes are hints only. '
                    'Follow each target independently and do not infer a connection from circuit intent.')
        return {**joint['request'], 'index': len(self.run.rows) + 1,
                'remaining_review_attempts': self.policy.max_review_attempts - attempt + 1}

    def _apply_joint(self, attempt, value, request):
        joint = self.contact_review.joint
        _, args = decode_action(value, ['commit_contacts'], review_interface=SOM, direct_hole_commits=True)
        scope = {(row['object_id'], row['pin']): set(row['image_ids'])
                 for row in request['joint_contact_review']['targets']}
        keys = {(row.get('object_id'), row.get('pin')) for row in args['edits']}
        if keys != scope.keys() or len(args['edits']) != len(keys) or args.get('observations'):
            raise ValueError('Assign each scoped contact exactly once with a delivered image or state unknown')
        for row in args['edits']:
            if (row.get('state') not in (None, 'unknown') or 'choice_id' in row
                    or (row.get('hole_id') and row.get('image_id') not in scope[row['object_id'], row['pin']])):
                raise ValueError('Use hole_id with a delivered target image or state unknown')
        claims = self._claims(args)
        holes = [row['hole'] for row in claims.values() if row['hole']]
        if len(set(holes)) != len(holes):
            raise ValueError('Assign competing leads to distinct holes or use state unknown')
        images_by_object = {}
        for (ident, _), frames in scope.items():
            images_by_object.setdefault(ident, set()).update(frames)
        self._record_wires({ident: sorted(frames) for ident, frames in images_by_object.items()})
        for key, claim in claims.items():
            self.contact_review.record(key, claim)
        self.contact_review.record_component_claims(claims)
        self.contact_review.joint = None
        self.contact_review.joint_abstentions = {key for key, claim in claims.items() if not claim['hole']}
        if self.contact_review.book is not None:
            self.contact_review.joint_abstentions.clear()
            return {'status': 'observed', 'action': 'joint_evidence_recorded'}
        try:
            result = self.contact_review.settle(attempt, scope, allow_joint=False)
        finally:
            self.contact_review.joint_abstentions.clear()
        return self.reconcile(attempt, {**dict.fromkeys(scope), **joint['compared']},
                              {**result, 'action': 'joint_contact_review'})

    def _defer_request(self, request, reason):
        if getattr(self, 'board_review', None):
            self.board_review.defer(request, reason)
            self.current = None
            return
        scope = request.get('current_target') or {}
        pins = scope.get('pins', self.pending().get(self.current, []))
        self.deferred.append({'object_id': self.current, 'remaining_pins': pins,
                              'reason': reason, 'return_scheduled': False})
        if self.passive:
            self.deferred_pins.update((self.current, pin) for pin in pins)
            self.passive.followup = None
            if self.pending().get(self.current):
                self.attempts_on_object = self.no_progress = 0
                self.run.feedback = None
                return
        self.current = None

    def _commit(self, attempt, arguments):
        result = self.run.apply_tool(2 * attempt, 'commit_contacts', arguments)
        if result.get('rejected_hole_conflicts'):
            proposed = self.dispute_history.setdefault(self.current, {})
            proposed.update({row['hole']: row for row in result['rejected_hole_conflicts']})
            self._refresh_disputes(self._current_conflicts())
            result['error_kind'] = 'physical_conflict'
        if result['status'] in ('applied', 'unchanged'):
            conflicts = self._current_conflicts()
            disputed_pins = {endpoint for row in conflicts.values() for endpoint in row['endpoints']}
            for key in disputed_pins:
                self.confirmed.pop(key, None)
            attempted_pins = {(row['object_id'], row['pin']) for row in result['confirmed']}
            remaining_conflicts = [row for row in conflicts.values() if attempted_pins.intersection(row['endpoints'])]
            if remaining_conflicts:
                result.update(error_kind='physical_conflict', current_hole_conflicts=remaining_conflicts)
                result['confirmed'] = [row for row in result['confirmed']
                                       if (row['object_id'], row['pin']) not in disputed_pins]
                if result['status'] == 'unchanged' and not result['confirmed']:
                    result['status'] = 'rejected'
            for row in result['confirmed']:
                key = row['object_id'], row['pin']
                if row['position']['type'] == 'hole':
                    if self.confirmed.get(key, {}).get('hole') != row['position']['hole_id']:
                        self.confirmed[key] = {'hole': row['position']['hole_id'], 'image_id': row['image_id'],
                                               'review_attempt': attempt}
                else:
                    self.confirmed.pop(key, None)
                    if key[0] != self.current and key[0] not in self.queue:
                        self.queue.appendleft(key[0])
            # Disputes about proposed new conflicts stay available until a related edit succeeds.
            history = self.dispute_history.get(self.current, {})
            self.dispute_history[self.current] = {hole: row for hole, row in history.items()
                                                  if not attempted_pins.intersection(row['endpoints'])}
            if not self.dispute_history[self.current]:
                self.dispute_history.pop(self.current)
            self._refresh_disputes(conflicts)
        return result

    def prepare_evidence(self):
        """Make already measured alternatives available to the first scheduling decision."""
        if not self.contact_review or self.contact_review.book is None:
            return
        tools = self.run.observation_tools
        book = self.contact_review.book
        for ident, path in tools.registered_paths():
            roles = tuple(pin['label'] for pin in tools._object(ident)['pins'])
            views = {path['view'], *path['side_coverage']}
            images = [obs for obs, frame in self.run.state.frames.items()
                      if obs in self.run.original_ids and frame['view_id'] in views]
            self.contact_review.record_wire(ident, roles, {
                'kind': 'board_jumper', 'pairs': [], 'spatial_pairs': [path]}, images)
        for obj in self.run.state.current['instances']:
            ident = obj['id']
            if self.contact_review.terminal_review and not self.run.config.get('passive_review_targets'):
                self.contact_review.measure_terminal(obj)
            if ident in self.initial_passive_holes:
                session = self.passive_sessions[ident] = PassiveReview(self, obj)
                book.add_passive(ident, session.observation)
            elif obj['category'] == 'ic' and (pose := tools.registered_dip8(obj)):
                self.board_review.opening_poses[ident] = pose
                book.add('registered_package_footprint', ident, pose)

    def review(self):
        run = self.run
        self.prepare_evidence()
        status, reason = 'finished', 'review_attempt_limit'
        attempt = 1
        while attempt <= self.policy.max_review_attempts:
            if self.used_steps >= self.policy.max_steps:
                reason = 'tool_budget_exhausted'
                break
            initial = None
            if self.current is None:
                if self.board_review and self.board_review.settled():
                    reason = 'evidence_converged'
                    break
                joint = self.board_review.select_joint() if self.board_review else None
                if joint:
                    self.current = joint['keys'][0][0]
                    self.passive = None
                    self.contact_review.joint = joint
                else:
                    initial = self._begin_object(attempt)
                if self.current is None:
                    reason = ('unresolved_no_action' if self.board_review and self.pending()
                              else 'object_review_complete')
                    break
            joint = self.contact_review.joint if self.contact_review else None
            request = self._joint_request(attempt) if joint else self._request(attempt)
            last_track_view = False
            if self.board_review:
                request['board_review_summary'] = self.board_review.summarize()
                if not self.board_review.fixed_schedule:
                    request['next_observation_options'] = self.board_review.offer()
                    request['prompt'] += (' You may add next_observation with object_id and view_id from the listed '
                                          'options alongside this answer to suggest the next useful observation.')
                if self.contact_review.book is not None and not joint:
                    request['prompt'] += (' To correct the current body in one delivered camera, return '
                        '{"relocalize":{"image_id":"...","rect_display":[x0,y0,x1,y1],'
                        '"body_points_display":[[x1,y1],[x2,y2]]}}. You may request a broader window or another view.')
                    rivals = sorted({ident for pair in self.board_review.identity_holds()
                                     if self.current in pair for ident in pair if ident != self.current})
                    if rivals:
                        request['competing_instances'] = rivals
                        request['prompt'] += ' Compare the registered bodies of competing_instances if their ownership is unclear.'
                if not joint and self.board_review.unconfirmed_track(self.current):
                    region = self.board_review.identity_region(self.current)
                    last_track_view = self.board_review.visits[self.current, region] >= 1
                    if last_track_view:
                        request['available_tools'] = ['commit_contacts', 'skip_object']
                        request['prompt'] += (' Final view for this proposed wire. Commit visible endpoints '
                                              'or skip if the insulation cannot be traced. No further crops.')
            observations = [item for _, item in run.recent_observations]
            crops = [delivery for item in observations for delivery in item.deliveries]
            paired = any(len({d.frame['view_id'] for d in item.deliveries}) > 1 for item in observations)
            deliveries = (*run.review_originals, *crops)
            if self.passive:
                deliveries = self.passive.deliveries
                paired = len({d.frame['view_id'] for d in deliveries}) > 1
            if joint:
                deliveries = joint['deliveries']
                paired = len({d.frame['view_id'] for d in deliveries}) > 1
            if self.board_review and not self.passive and not joint:
                actual_ids = {row['frame']['observation'] for row in request['images']}
                deliveries = tuple(item for item in (*run.originals, *crops)
                                   if item.frame['observation'] in actual_ids)
            if self.contact_review:
                if not self.board_review and (run.feedback or {}).get('error_kind') in ('response_format', 'action_parameters'):
                    request['correction'] = 'Reply once in the exact JSON format shown for the same visual task.'
                seen_images = set()
                unique_images = []
                for record in request['images']:
                    key = record.get('marked_sha256', record['sha256'])
                    if key not in seen_images:
                        seen_images.add(key)
                        unique_images.append(record)
                # Different observation IDs may still be cited. Keep their metadata in
                # the request if they refer to distinct frames, even on identical pixels.
                if len({r['frame']['observation'] for r in request['images']}) == len(
                        {r['frame']['observation'] for r in unique_images}):
                    request['images'] = unique_images
                missing_target = (joint and 'affected_links' in joint
                                  and any(not t['image_ids'] for t in request['joint_contact_review']['targets']))
                if not request['images'] or missing_target or self.contact_review.repeated(request):
                    if self.board_review:
                        self.board_review.charge(request, delivered=False)
                    if joint:
                        self.contact_review.joint = None
                        self.reconcile(attempt, joint['compared'],
                                       {'status': 'inconclusive', 'action': 'joint_no_new_request'})
                    self._defer_request(request, 'no_new_request')
                    attempt += not self.board_review
                    continue
                by_image = {item.frame['observation']: item for item in deliveries}
                cached = {}
                for record in request['images']:
                    ident = record['frame']['observation']
                    if ident in by_image:
                        cached.setdefault(ident, []).append(record)
                self.visual_records.update({ident: (by_image[ident], records) for ident, records in cached.items()})
            reply, row, path = run.dispatch(request, deliveries, paired_crops=paired)
            row.update(review_attempt=attempt, tool_step=self.used_steps + 1,
                       review_target=self.current, budget_charged=False)
            if self.board_review:
                self.board_review.charge(request, delivered=bool(reply.raw is not None and reply.delivered),
                                         archive_miss=reply.error == 'no_archived_reply')
                row['observation_task'] = {'kind': 'joint'} if joint else self.board_review.task.public()
                if joint and 'affected_links' in joint:
                    row['observation_task'].update(keys=joint['keys'], candidate_holes=joint['holes'],
                        disputed_keys=joint['disputed_keys'],
                        reasons=[joint['reason']], affected_named_links=len(joint['affected_links']),
                        disputed_pairs=joint['affected_links'])
                wire_frames = {}
                targets = (request['joint_contact_review']['targets'] if joint else
                           [{'object_id': self.current, 'image_ids': [r['frame']['observation']
                                                                     for r in request['images']]}])
                for target in targets:
                    wire_frames.setdefault(target['object_id'], set()).update(target['image_ids'])
                self._record_wires({ident: sorted(frames) for ident, frames in wire_frames.items()})
            if initial is not None:
                row['automatic_package_pose' if self.categories[self.current] in PACKAGE_CATEGORIES
                    and 'inspect_package_pose' in self.policy.tools
                    else 'automatic_overhead'] = initial
            if reply.raw is None and not truncated_response(reply):
                if self.contact_review and reply.error == 'no_archived_reply' and not (
                        reply.dispatched or reply.network_request):
                    row['status'] = 'no_archived_reply'
                    if self.contact_review.book is not None:
                        self.contact_review.book.record_request(request, row)
                    self.contact_review.joint = None
                    self._defer_request(request, reply.error)
                    attempt += 1
                    continue
                row['status'] = 'provider_error'
                status, reason = 'stopped_provider', reply.error
                break
            phase = 'response_format'
            before = dict(self.confirmed)
            passive_before = dict(self.passive_evidence)
            try:
                if truncated_response(reply):
                    self.truncations[self.current] += 1
                    if self.truncations[self.current] >= 2:
                        self.no_progress = 2
                    raise ValueError('The previous response reached the output-token limit before finishing. '
                                     'Return only one short, complete action JSON. Do not include explanations '
                                     'or repeated alternatives; use an observation tool or skip if uncertain.')
                value = run.decode_reply(reply.raw, row)
                save(path / 'raw_reply.json', value)
                option = None
                if self.board_review and isinstance(value, dict):
                    value = dict(value)
                    option = value.pop('next_observation', None)
                normalized = normalize_action_envelope(value, request['available_tools'])
                if normalized != value:
                    save(path / 'normalized_action.json', normalized)
                    row['action_normalization'] = 'arguments_envelope'
                value = normalized
                self.coverage_repairs = set()
                if self.board_review:
                    if isinstance(option, dict) and any(
                        (item['object_id'], item['view_id']) == (option.get('object_id'), option.get('view_id'))
                        for item in request.get('next_observation_options', ())
                    ):
                        self.board_review.preferred = option['object_id'], option.get('view_id')
                    repairs = repair_image_references(value, request, run.state)
                    self.coverage_repairs = {(item['object_id'], item['pin']) for item in repairs}
                    if repairs:
                        save(path / 'normalized_action.json', value)
                        row['citation_repairs'] = repairs
                phase = 'action_parameters'
                if joint:
                    run.feedback = self._apply_joint(attempt, value, request)
                    row['action'] = run.feedback['action']
                elif self.contact_review and self.contact_review.book is not None and set(value) == {'relocalize'}:
                    run.feedback = self.board_review.rebind(self.current, value['relocalize'], request)
                    row['action'] = run.feedback['action']
                elif self.passive:
                    run.feedback = self.passive.apply(attempt, value, request)
                    row['action'] = run.feedback.get('action', 'passive_review')
                else:
                    action, arguments = decode_action(value, request['available_tools'], review_interface=SOM,
                                                      direct_hole_commits=self.policy.direct_hole_commits,
                                                      review_target=request['current_target'])
                    row.update(action=action, arguments=arguments)
                    phase = 'evidence_or_state'
                    run.feedback = self._apply(attempt, action, arguments, request)
            except (*INPUT_ERRORS, OverflowError) as error:
                run.feedback = {'status': 'rejected', 'error_kind': phase, 'error': str(error)}
            outcome = run.feedback['status']
            self.attempts_on_object += 1
            progress = before != self.confirmed or passive_before != self.passive_evidence or outcome == 'observed'
            self.no_progress = 0 if progress else self.no_progress + 1
            charged = outcome in ('applied', 'observed', 'skipped') or (outcome == 'unchanged' and progress)
            self.used_steps += charged
            if getattr(run, 'config', {}).get('formal_trace') and charged and self.used_steps in (4, 8, 12, 24):
                save(run.output / f'step_{self.used_steps:02}.json', run.state.current)
            self.failures[run.feedback.get('error_kind', outcome)] += 1
            row.update(status=outcome, tool_result=run.feedback, scene_version=run.state.version,
                       budget_charged=charged, confirmed_contact_count=len(self.confirmed))
            if self.contact_review and self.contact_review.book is not None:
                if joint and 'affected_links' in joint:
                    self.board_review.update_reasoning()
                    graph = self.board_review.connectivity
                    if graph.complete:
                        expected = set(joint['affected_links'])
                        row['joint_outcome'] = {'connected': sorted(expected & graph.stable),
                                                'still_disputed': sorted(expected & graph.variable),
                                                'disconnected': sorted(expected - graph.stable - graph.variable)}
                self.contact_review.book.record_request(request, row)
            if self.board_review:
                if outcome in ('rejected', 'inconclusive', 'skipped'):
                    self.board_review.defer(request, run.feedback.get('error_kind', outcome))
                # Explicit observations are used in the next request for this target.
                if last_track_view or row.get('action') != 'inspect_marked_holes' or outcome != 'observed':
                    if not self.contact_review.joint:
                        self.current = None
                attempt += 1
                continue
            if self.contact_review and self.contact_review.joint:
                attempt += 1
                continue
            missing = self.pending().get(self.current, [])
            if outcome == 'skipped' or not missing:
                self.completed.append({'object_id': self.current, 'remaining_pins': missing,
                                       'status': 'skipped' if outcome == 'skipped' else 'resolved',
                                       **({'reason': run.feedback['reason']} if outcome == 'skipped' else {})})
                self.current = None
            elif self.no_progress >= 3 or self.attempts_on_object >= 8:
                # One bounded return after other objects. An interface failure is not a visual skip.
                deferred = {'object_id': self.current, 'remaining_pins': missing,
                            'reason': run.feedback.get('error_kind', 'no_information_gain'),
                            'return_scheduled': self.visits[self.current] < 2 and self.truncations[self.current] < 2
                                                and any(ident != self.current and ident in self.pending()
                                                        for ident in self.queue)}
                self.deferred.append(deferred)
                row['deferred_review'] = deferred
                if deferred['return_scheduled']:
                    self.queue.append(self.current)
                self.current = None
            if self.current is None and not any(ident in self.pending() for ident in self.queue):
                reason = 'object_review_complete'
                break
            attempt += 1
        finalization = None
        if self.board_review:
            if status == 'finished' and self.board_review.terminal_review and reason != 'evidence_converged':
                if self.board_review.settled():
                    reason = 'evidence_converged'
            finalization = self.board_review.finalize(self.policy.max_review_attempts + 1)
            if status == 'finished' and reason != 'evidence_converged':
                if not self.pending() and not self.board_review.stop_blockers:
                    reason = 'object_review_complete'
                elif reason in ('review_attempt_limit', 'tool_budget_exhausted'):
                    reason = 'review_budget_exhausted'
                else:
                    reason = 'unresolved_no_action'
        pending = self.pending(include_deferred=True)
        unreviewed = [{'object_id': ident, 'pins': pins.copy()} for ident, pins in pending.items()]
        for (ident, pin), evidence in self.passive_evidence.items():
            if not evidence['independent_support'] and pin not in pending.setdefault(ident, []):
                pending[ident].append(pin)
        run.object_review = {'completed': self.completed, 'current_object': self.current,
                             'not_started': [ident for ident in self.queue if ident in pending],
                             'charged_steps': self.used_steps, 'deferred': self.deferred,
                             'unverified_contacts': [{'object_id': ident, 'pins': pins} for ident, pins in pending.items()],
                             'confirmed_contacts': [{'object_id': ident, 'pin': pin, **evidence}
                                                    for (ident, pin), evidence in self.confirmed.items()],
                             'outcome_counts': dict(self.failures)}
        if self.initial_passive_holes:
            run.object_review['unreviewed_contacts'] = unreviewed
            run.object_review['passive_geometry'] = self.passive_geometry
            run.object_review['passive_pin_evidence'] = [
                {'object_id': ident, 'pin': pin, **self.passive_evidence.get((ident, pin), {
                    'initial_prediction': initial, 'visually_reviewed': False, 'independent_support': False,
                    'contradictions': [], 'insufficient_evidence': True, 'evidence_status': 'preliminary_prediction'})}
                for ident, guesses in self.initial_passive_holes.items() for pin, initial in guesses.items()]
        if self.contact_review:
            report = self.contact_review
            run.object_review['visual_contact_evidence'] = [
                {'object_id': ident, 'pin': pin, 'history': report.history.get((ident, pin), []),
                 'retired': report.retired.get((ident, pin), []), 'decision': report.final.get((ident, pin))}
                for ident, pin in sorted(report.history.keys() | report.retired.keys())]
            run.object_review['wire_tool_evidence'] = report.wires
        if self.board_review:
            report = self.board_review.report()
            if self.contact_review.structured:
                unseen = {}
                for endpoint in report['endpoints']:
                    if not endpoint['completed_observations']:
                        unseen.setdefault(endpoint['object_id'], []).append(endpoint['pin'])
                unreviewed = [{'object_id': ident, 'pins': pins} for ident, pins in unseen.items()]
                run.object_review['confirmed_contacts'] = [
                    {'object_id': row['object_id'], 'pin': row['pin'], **row['decision_source']}
                    for row in report['endpoints'] if row['status'] == 'confirmed']
            run.object_review['global_review'] = {**report, 'finalization': finalization, 'exit_reason': reason}
            run.object_review['unreviewed_contacts'] = unreviewed
        if getattr(run, 'config', {}).get('formal_trace') and self.board_review:
            save(run.output / 'SCHEDULE.json', self.board_review.schedule_log)
            if status == 'finished':
                for step in (4, 8, 12, 24):
                    if step > self.used_steps:
                        save(run.output / f'step_{step:02}.json', run.state.current)
        return status, reason
