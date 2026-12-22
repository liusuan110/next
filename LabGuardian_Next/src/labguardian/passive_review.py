"""Independent review of the two leads in a localized passive component."""

from .contact_review import supports_hole
from .passive_observation import PassiveObservation
from .tool_loop_protocol import SOM, decode_action


VISUAL = {'endpoint_visible', 'bends_into_hole', 'metal_continues', 'obscured', 'unclear'}


class PassiveReview:
    def __init__(self, controller, obj):
        self.controller = controller
        self.run = controller.run
        self.obj = obj
        self.ident = obj['id']
        self.mode = self.run.policy.passive_review
        self.initial = controller.initial_passive_holes[self.ident]
        self.observation = PassiveObservation(self.run.observation_tools, obj, self.run.review_base_view)
        self.per_end = self.mode in ('blind_end', 'blind_active')
        self.followup = None
        self.contact_review = getattr(controller, 'contact_review', None)
        self.rendered = {}
        self.relocalized = self.ident in getattr(controller, 'passive_relocations', set())
        self.identity = next((row for row in self.run.identity_readiness if row['object_id'] == self.ident), {}) \
            if hasattr(self.run, 'identity_readiness') else {}

    def _image(self, view, roles, extra=()):
        key = (view, tuple(roles), tuple(extra))
        if key not in self.rendered:
            self.run.observation_sequence += 1
            delivery, records, candidates = self.observation.render(self.run.observation_sequence, view, roles,
                                                                     include_holes=extra)
            self.rendered[key] = delivery, records, candidates
            self.run.local_tool_events.append({'sequence': self.run.observation_sequence, 'action': 'passive_observation',
                                               'object_id': self.ident, 'pins': roles, 'view': view,
                                               'image_id': delivery.frame['observation'], 'images': len(records)})
        return self.rendered[key]

    def request(self, attempt, pending):
        roles = ([self.followup['pin']] if self.followup else
                 [pending[0]] if self.per_end else pending)
        primary = self.observation.primary
        view = self.followup['view'] if self.followup else primary
        old = self.followup['claim'] if self.followup else None
        extra = (old['hole'],) if old and old['hole'] else ()
        delivery, records, candidates = self._image(view, roles, extra)
        self.deliveries = [delivery]
        records = list(records)
        if self.followup and not self.contact_review:
            original, reference, _ = self._image(primary, roles)
            self.deliveries.insert(0, original)
            records[0:0] = reference
        pin_specs = {}
        for role, rows in candidates.items():
            pin_specs[role] = [{'hole': row['hole'], 'path_in_this_view': row.get('per_view', {}).get(view, {}),
                                **({'basis': row['basis']} if 'basis' in row else {})} for row in rows]
        prompt = ('Locate the board holes actually entered by the requested resistor or capacitor leads. '
                  'Follow bare metal from the body to its insertion. A mark labels a board position; '
                  'the lead may cross it, or an object may hide it. The images include a clean crop. '
                  'Use the labeled copy only to name a hole. See end_direction_in_primary_crop for the two ends, '
                  'and the candidate lists identify their respective corridors. A hole may be outside the marked list. '
                  'Return only JSON: {"contacts":[{"pin":"p1","hole":"a12","image_id":"tool_001_1"}]}. '
                  'Give each requested pin; use null for a hole you cannot see.')
        if self.per_end:
            prompt += (' For this one lead, decide whether the metal continues past a candidate or bends or ends '
                       'at its mouth. Include visual with one of endpoint_visible, bends_into_hole, metal_continues, '
                       'obscured, unclear in the contact row. If it continues past a hole, put that hole in passed_hole '
                       'and give the true endpoint only if visible. If you cannot see it, return null.')
        else:
            prompt = prompt.split('Return only JSON:')[0] + (
                'Submit both leads in one JSON action: {"action":"commit_contacts","arguments":{"edits":['
                '{"pin":"p1","hole_id":"a12"},{"pin":"p2","state":"unknown"}]}}. '
                'Use state unknown for an obscured lead.')
        if self.followup and old:
            prompt += (' Recheck the indicated lead with the complementary crop. You may retain the exact '
                       'first visual answer recorded in comparison when the new view does not resolve it, '
                       'or return null if the evidence remains insufficient. '
                       'Cite the image where you can actually see the claimed endpoint. Each image is evidence '
                       'about this same lead. Verify it belongs to the marked body before changing the hole.')
        prompt += (' If the marked body was a different object, return only '
                   '{"relocalize":{"image_id":"tool_001_1","rect_display":[40,60,120,95],'
                   '"body_points_display":[[65,72],[91,80]]}} using pixels of a supplied image.')
        basis = self.observation._basis()
        directions = {role: self.observation.ends[role]['direction'] for role in roles}
        if basis is not None:
            axis = basis[1]
            axis_text = ('right' if axis[0] > 0 else 'left') if abs(axis[0]) >= abs(axis[1]) else \
                ('down' if axis[1] > 0 else 'up')
            opposite = {'right': 'left', 'left': 'right', 'up': 'down', 'down': 'up'}
            directions = {role: axis_text if sign > 0 else opposite[axis_text] for role, sign in directions.items()}
        request = {'index': len(self.run.rows) + 1, 'stage': 'review', 'agent_architecture': 'tool_loop_v1',
                   'recovery_policy': 'evidence_v2', 'passive_review': self.mode, 'images': records,
                   'current_target': {'object_id': self.ident, 'category': self.obj['category'], 'pins': roles,
                                      'default_image_id': delivery.frame['observation']},
                   'end_direction_in_primary_crop': directions, 'candidates_by_pin': pin_specs,
                   'primary_view': primary, 'active_view': view, 'prompt': prompt,
                   'available_tools': ['commit_contacts'], 'tool_transport': 'json',
                   'review_interface': SOM, 'assume_board_inserted': True, 'direct_hole_commits': True,
                   'remaining_review_attempts': self.run.policy.max_review_attempts - attempt + 1}
        if self.mode == 'pair_control':
            request['initial_contacts'] = self.initial
        if self.per_end and len(candidates[roles[0]]) >= 2:
            request['path_comparison_holes'] = [row['hole'] for row in candidates[roles[0]][:2]]
        if self.followup and old:
            request['comparison'] = {'reasons': self.followup['reasons'], 'first_visual_answer': old}
        return request

    def _reasons(self, pin, claim, view):
        end = self.observation.ends[pin]
        row = next((r for r in end['candidates'] if r['hole'] == claim['hole']), {})
        current = row.get('per_view', {}).get(view, {})
        xy = self.observation.positions[view].get(claim['hole'])
        occluder = xy and any(source['view_id'] == view and source['object'] != self.ident
                              and source['rect_native'][0] < xy[0] < source['rect_native'][2]
                              and source['rect_native'][1] < xy[1] < source['rect_native'][3]
                              for source in self.run.state.sources)
        reasons = []
        reliable = (self.contact_review and supports_hole(claim) and row.get('qualified')
                    and current.get('visibility') == 'shaft_visible' and not current.get('metal_past_hole')
                    and current.get('shaft', 0) >= .60 and current.get('distal', 0) >= .75
                    and current.get('descent', 0) >= .65)
        if end['geometry_status'] != 'single_supported':
            reasons.append('ambiguous_geometry')
        elif self.contact_review and not reliable:
            reasons.append('geometry_claim_not_confirmed')
        if claim['hole'] is None:
            reasons.append('endpoint_not_resolved')
        if current.get('metal_past_hole') or claim['visual'] == 'metal_continues':
            reasons.append('metal_path_continues')
        if not self.contact_review and claim['hole'] != self.initial.get(pin):
            reasons.append('independent_initial_disagreement')
        if (current.get('visibility') == 'weak_or_occluded' or claim['visual'] == 'obscured'
                or (occluder and not reliable)):
            reasons.append('possibly_occluded')
        if self.identity.get('needs_repair') or self.identity.get('consistency_status') == 'cross_view_conflict':
            reasons.append('identity_uncertain')
        if self.contact_review and any(hole == claim['hole'] and key != (self.ident, pin)
                                       for key, hole in self.contact_review.occupied().items()):
            reasons.append('competing_endpoint')
        return reasons

    def _relocalize(self, value, frames, attempt):
        if self.relocalized or not isinstance(value, dict) or set(value) != {'image_id', 'rect_display', 'body_points_display'}:
            raise ValueError('relocalize accepts one new body region with two visible surface marks')
        if not isinstance(value['image_id'], str) or value['image_id'] not in frames:
            raise ValueError('new region must cite a delivered image')
        if not isinstance(value['body_points_display'], list) or len(value['body_points_display']) != 2:
            raise ValueError('new region requires two distinct visible body points')
        state = self.run.state
        old = list(state.sources)
        try:
            state.note_sources([{**value, 'object_id': self.ident}], delivered_ids=set(frames), allow_content_edges=True)
            fresh = state.sources[len(old):]
        finally:
            state.sources[:] = old
        if len(fresh) != 1 or 'body_points_native' not in fresh[0]:
            raise ValueError('new region or body marks are invalid')
        edits = [{'object_id': self.ident, 'pin': pin['label'], 'state': 'unknown'} for pin in self.obj['pins']]
        result = self.run.apply_tool(2 * attempt, 'commit_contacts', {'edits': edits})
        if result['status'] not in ('applied', 'unchanged'):
            return result
        state.sources[:] = [row for row in old if row['object'] != self.ident] + fresh
        tools = self.run.observation_tools
        for key in (self.ident, (self.ident, 'independent_ends')):
            tools._geometry_proofs.pop(key, None)
        for pin in self.observation.roles:
            self.controller.confirmed.pop((self.ident, pin), None)
            self.controller.passive_evidence.pop((self.ident, pin), None)
            if self.contact_review:
                key = self.ident, pin
                self.contact_review.retire(key)
        self.observation = PassiveObservation(tools, self.obj, fresh[0]['view_id'])
        self.controller.passive_geometry[self.ident] = self.observation.proof
        self.rendered.clear()
        self.followup = None
        self.relocalized = True
        if hasattr(self.controller, 'passive_relocations'):
            self.controller.passive_relocations.add(self.ident)
        return {'status': 'observed', 'action': 'relocalized', 'new_body': fresh[0],
                'superseded_sources': [row for row in old if row['object'] == self.ident], 'revisions': result['revisions']}

    def apply(self, attempt, value, request):
        frames = {record['frame']['observation']: record['frame'] for record in request['images']}
        if isinstance(value, dict) and set(value) == {'relocalize'}:
            return self._relocalize(value['relocalize'], frames, attempt)
        if not self.per_end and isinstance(value, dict) and value.get('action') == 'commit_contacts':
            _, args = decode_action(value, ['commit_contacts'], review_interface=SOM,
                                    direct_hole_commits=True, review_target=request['current_target'])
            if any(edit['object_id'] != self.ident or edit.get('state') not in (None, 'unknown')
                   for edit in args['edits']):
                raise ValueError('pair review may only edit board holes of the current body')
            rows = [{'pin': edit['pin'], 'hole': edit.get('hole_id', edit.get('choice_id')),
                     **({'image_id': edit['image_id']} if 'image_id' in edit else {})} for edit in args['edits']]
        else:
            rows = value.get('contacts') if isinstance(value, dict) else None
        roles = request['current_target']['pins']
        if not isinstance(rows, list) or len(rows) != len(roles):
            raise ValueError('return one contact row for each requested pin')
        claims = {}
        for row in rows:
            if (not isinstance(row, dict) or set(row) - {'pin', 'hole', 'image_id', 'visual', 'passed_hole'}
                    or not isinstance(row.get('pin'), str) or row['pin'] not in roles or row['pin'] in claims):
                raise ValueError('return only distinct current-target pins')
            pin = row['pin']
            hole, image = row.get('hole'), row.get('image_id', request['current_target']['default_image_id'])
            visual, passed = row.get('visual', 'unclear'), row.get('passed_hole')
            if self.contact_review and self.followup and self.followup['claim']:
                first = self.followup['claim']
                if (image == first['image_id'] and image not in frames
                        and (hole, visual, passed) == (first['hole'], first['visual'], first['passed_hole'])):
                    frames[image] = self.run.state.frames[image]
            if not isinstance(image, str) or image not in frames or not isinstance(visual, str) or visual not in VISUAL:
                raise ValueError('cite a delivered image and a valid visual answer')
            if passed is not None and (not isinstance(passed, str) or passed not in self.run.images.board):
                raise ValueError('passed_hole must name a calibrated hole')
            if hole is not None and (not isinstance(hole, str) or hole not in self.run.images.board
                                     or self.run.state._hole_visible_in_frame(frames[image], hole) is None):
                raise ValueError('hole must be visible in the cited frame or null')
            if self.per_end and 'visual' not in row:
                raise ValueError('single-end answers must report a visual judgement')
            if self.per_end and (visual in ('obscured', 'unclear') or (visual == 'metal_continues' and (not passed or passed == hole))):
                hole = None
            claims[pin] = {'hole': hole, 'image_id': image, 'visual': visual, 'passed_hole': passed}
            if (self.ident, pin) in getattr(self.controller, 'coverage_repairs', ()):
                claims[pin]['visual'] = 'coverage_only'
        followup = self.followup
        board_review = getattr(self.controller, 'board_review', None)
        if board_review:
            board_review.record_independent({(self.ident, pin): claim for pin, claim in claims.items()})
        comparisons = {}
        for pin, claim in claims.items():
            view = frames[claim['image_id']]['view_id']
            reasons = self._reasons(pin, claim, view)
            if self.contact_review:
                self.contact_review.record((self.ident, pin), claim, self.observation.ends[pin]['candidates'])
            if not followup and self.mode == 'blind_active' and reasons:
                side = self.observation.complement(pin, {view, self.observation.primary}, claim['hole'])
                if side:
                    self.followup = {'pin': pin, 'view': side, 'claim': claim, 'reasons': reasons}
                    if board_review:
                        board_review.complements[self.ident, pin] = self.followup
                        self.controller.reconcile(attempt, {(self.ident, pin): None})
                    return {'status': 'observed', 'action': 'scheduled_complement', **self.followup}
            first = (followup or {}).get('claim') or claim
            distinct_image = first['image_id'] != claim['image_id']
            supported = bool(claim['hole'] and claim['visual'] in ('endpoint_visible', 'bends_into_hole') and
                             'metal_path_continues' not in reasons and distinct_image and first['hole'] == claim['hole'])
            comparisons[pin] = {'initial_prediction': self.initial.get(pin), 'independent_answer': first,
                                'final_answer': claim, 'visually_reviewed': True, 'independent_support': supported,
                                'contradictions': reasons if not supported else [],
                                'insufficient_evidence': not supported,
                                'evidence_status': 'independently_supported' if supported else 'contradiction' if reasons
                                else 'insufficient_evidence',
                                'complement': followup}
        if self.contact_review:
            if board_review:
                for pin in claims:
                    board_review.complements.pop((self.ident, pin), None)
            self.followup = None
            return self.controller.reconcile(attempt, {(self.ident, pin): row for pin, row in comparisons.items()})
        edits = [{'object_id': self.ident, 'pin': pin, 'image_id': claim['image_id'],
                  **({'hole_id': claim['hole']} if claim['hole'] else {'state': 'unknown'})}
                 for pin, claim in claims.items()]
        result = self.run.apply_tool(2 * attempt, 'commit_contacts', {'edits': edits})
        if result['status'] in ('applied', 'unchanged'):
            conflicting = {endpoint for row in self.controller._current_conflicts().values() for endpoint in row['endpoints']}
            for pin, comparison in comparisons.items():
                key = (self.ident, pin)
                if key in conflicting:
                    comparison.update(independent_support=False, insufficient_evidence=True, evidence_status='contradiction')
                    comparison['contradictions'].append('physical_hole_conflict')
                if comparison['independent_support']:
                    self.controller.confirmed[key] = {'hole': claims[pin]['hole'], 'image_id': claims[pin]['image_id'],
                                                      'review_attempt': attempt}
                else:
                    self.controller.confirmed.pop(key, None)
                self.controller.passive_evidence[self.ident, pin] = comparison
            self.followup = None
        return {**result, 'action': 'passive_contact_review', 'pin_evidence': comparisons}
