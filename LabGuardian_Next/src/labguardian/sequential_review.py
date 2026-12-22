"""Schedule Active hole review in the order of the opening inventory."""

from collections import deque

from .files import save
from .reader_encoding import decode_model_reply
from .state import INPUT_ERRORS, contacts
from .tool_loop_protocol import SOM, decode_action


PACKAGE_CATEGORIES = {'ic', 'npn', 'potentiometer'}
MAX_CONSECUTIVE_REJECTIONS = 3


def pending_pins(run):
    conflicts, unresolved = contacts(run.state.current, run.images.board)
    pending = {}
    for ident, pin in (*unresolved, *(endpoint for group in conflicts.values() for endpoint in group)):
        pins = pending.setdefault(ident, [])
        if pin not in pins:
            pins.append(pin)
    return pending


class SequentialReview:
    def __init__(self, run):
        self.run = run
        self.policy = run.policy
        self.queue = deque(obj['id'] for obj in run.state.current['instances'])
        self.categories = {obj['id']: obj['category'] for obj in run.state.current['instances']}
        self.current = None
        self.completed = []
        self.used_steps = 0
        self.side_comparison = None
        self.rejection_streak = 0

    def pending(self):
        return pending_pins(self.run)

    def _begin_object(self, attempt):
        run = self.run
        pending = self.pending()
        while self.queue and self.queue[0] not in pending:
            self.queue.popleft()
        if not self.queue:
            return None
        self.current = self.queue.popleft()
        self.side_comparison = None
        self.rejection_streak = 0
        run.recent_observations.clear()
        run.choices.clear()
        run.tool_result = run.feedback = None
        run.last_duplicate = None
        return self._first_observation(attempt)

    def _first_observation(self, attempt):
        run = self.run
        action = ('inspect_package_pose' if self.categories[self.current] in PACKAGE_CATEGORIES
                  and 'inspect_package_pose' in self.policy.tools else 'inspect_marked_holes')
        args = {'object_id': self.current}
        if action == 'inspect_marked_holes':
            args.update(view_id=run.review_base_view, paired=False)
        try:
            result = run.apply_tool(2 * attempt - 1, action, args)
        except ValueError as error:
            result = {'status': 'local_crop_unavailable', 'error': str(error)}
        return result

    def _request(self, attempt):
        request = self.run.review_request(self.used_steps + 1)
        request.pop('grouped_hole_inspection', None)
        ident = self.current
        images = (self.run.tool_result or {}).get('image_ids', [])
        default = images[0] if len(images) == 1 else None
        if not images and self.run.review_originals:
            default = self.run.review_originals[0].frame['observation']
        target = {'object_id': ident, 'category': self.categories[ident],
                  'pins': self.pending()[ident], 'primary_view': self.run.review_base_view,
                  'default_image_id': default}
        tools = ['commit_contacts', 'inspect_marked_holes', 'skip_object']
        is_package = self.categories[ident] in PACKAGE_CATEGORIES and 'inspect_package_pose' in self.policy.tools
        if is_package:
            tools.append('inspect_package_pose')
        hole_option = ' or hole_id' if self.policy.direct_hole_commits else ''
        request.update(current_target=target, available_tools=tools,
                       remaining_review_attempts=self.policy.max_review_attempts - attempt + 1,
                       prompt=(f'Review only {ident} and the pins in current_target. Board-side leads are assumed '
                               'inserted. Use the provided overhead crop first. Submit every pin you can locate in '
                               f'one commit_contacts call. Each edit gives pin and choice_id{hole_option}. Object ID '
                               'and image ID can be omitted when current_target supplies them. Cite the specific '
                               'image_id if you used another image. If hole or lead ownership is unclear, use '
                               'inspect_marked_holes with a more useful view_id or a larger board window. Missing '
                               'view_id defaults to overhead. You can use a suggested side view if it helps. '
                               'Use inspect_package_pose for an ambiguous package when available. If remaining '
                               'pins cannot be located, call skip_object with a short reason. The program moves to '
                               'the next object after a complete commit or skip. Send one JSON action, for example '
                               '{"action":"commit_contacts","arguments":{"edits":[{"pin":"p1","choice_id":"A"}]}}.'))
        if self.side_comparison:
            request['side_comparison'] = self.side_comparison
            if getattr(self.policy, 'recovery_policy', None) == 'evidence_v2':
                request['prompt'] += (
                    ' The side crop labels both alternatives. A label can lie over an obstruction. '
                    'Check the disputed lead itself. If the side view hides the endpoint and the overhead '
                    'view shows it clearly, keep the overhead choice and cite its overhead_image_id. '
                    'Change the choice only when you can see the endpoint in the image you cite. '
                    'Leave the pin unknown if neither view shows which hole it enters.')
            else:
                request['prompt'] += (' The previous overhead choice disagreed with the geometry candidates. The '
                                      'new side crop shows those alternatives. Trace the selected object in that image. '
                                      'Commit whichever hole the images support, including the original choice if it '
                                      'still fits. If you cannot disambiguate the hole, leave it unknown.')
        if is_package:
            request['prompt'] += (' For this package, start with the delivered pose images and check the complete '
                                  'pin layout. Use the visible flat face and lead paths to distinguish orientations '
                                  'when alternatives are shown. Cite the specific pose image when committing.')
        return request

    def _compare_overhead(self, attempt, edits):
        if self.side_comparison is not None:
            return None
        run = self.run
        for _, item in reversed(run.recent_observations):
            if not any(delivery.frame['view_id'] == run.review_base_view for delivery in item.deliveries):
                continue
            proposal = item.result.get('proposal') or {}
            side = proposal.get('suggested_side_view')
            if side not in run.images.views or side == run.review_base_view:
                continue
            choices = item.result.get('choices', {})
            holes = [choices[key] for key in proposal.get('choice_ids', []) if key in choices]
            if not holes:
                continue
            differences = []
            for edit in edits:
                pin = edit['pin']
                frame = run.state.frames.get(edit.get('image_id'))
                if (not frame or frame['view_id'] != run.review_base_view
                        or pin not in item.result.get('eligible_pins', [])):
                    continue
                hole = edit.get('hole_id')
                if edit.get('choice_id') is not None:
                    match = run.state._delivered_choice(run.choices, run.state.frames, self.current, pin,
                                                        edit['choice_id'], edit.get('image_id'))
                    hole = match['hole_id']
                if hole and hole not in holes and run.state._hole_visible_in_frame(frame, hole) is not None:
                    difference = {'pin': pin, 'overhead_hole': hole}
                    if getattr(self.policy, 'recovery_policy', None) == 'evidence_v2':
                        difference['overhead_image_id'] = frame['observation']
                    differences.append(difference)
            if not differences:
                continue
            compare_holes = list(dict.fromkeys([*(row['overhead_hole'] for row in differences), *holes]))
            side_holes = {row['hole_id'] for row in run.images.projected[side]}
            if not (all(row['overhead_hole'] in side_holes for row in differences)
                    and side_holes.intersection(holes)):
                continue
            visible_comparison = side_holes.intersection(compare_holes)
            already_seen = any(visible_comparison <= {mark['hole_id'] for mark in prior.bindings
                                                       if mark['view_id'] == side}
                               for _, prior in run.recent_observations)
            if already_seen:
                continue
            result = run.apply_tool(2 * attempt, 'inspect_marked_holes', {
                'object_id': self.current, 'view_id': side, 'paired': False,
                'comparison_holes': compare_holes,
            })
            self.side_comparison = {'object_id': self.current, 'overhead_choices': differences,
                                    'geometry_holes': holes, 'view_id': side, 'image_ids': result['image_ids']}
            return {**result, 'side_comparison': self.side_comparison}
        return None

    def _apply(self, attempt, action, arguments, request):
        if action == 'skip_object':
            reason = arguments['reason']
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('skip_object needs a brief reason for leaving these pins unknown')
            return {'status': 'skipped', 'reason': reason.strip()}
        if action == 'commit_contacts':
            visible = {record['frame']['observation'] for record in request['images']}
            target = next(obj for obj in self.run.state.current['instances'] if obj['id'] == self.current)
            board_pins = {pin['label'] for pin in target['pins'] if not pin.get('external')}
            for edit in arguments['edits']:
                if edit['object_id'] != self.current:
                    raise ValueError(f'Review {self.current} only. Earlier objects are already recorded.')
                if edit.get('pin') not in board_pins:
                    raise ValueError(f'Select a board-side pin of {self.current}')
                if edit.get('image_id') is not None and edit['image_id'] not in visible:
                    raise ValueError('Cite a delivered image for the current object')
                if edit.get('state') not in (None, 'unknown'):
                    raise ValueError('Commit a board hole or use unknown for the current object')
            comparison = self._compare_overhead(attempt, arguments['edits'])
            if comparison is not None:
                return comparison
        elif arguments['object_id'] != self.current:
            raise ValueError(f'Observe {self.current} only. Use skip_object if its remaining pins cannot be located.')
        result = self.run.apply_tool(2 * attempt, action, arguments)
        if result['status'] == 'unchanged':
            result['message'] = 'Those values are already stored. Inspect or commit a remaining pin, or skip this object.'
        return result

    def review(self):
        run = self.run
        reason = 'review_attempt_limit'
        status = 'finished'
        for attempt in range(1, self.policy.max_review_attempts + 1):
            if self.used_steps >= self.policy.max_steps:
                reason = 'tool_budget_exhausted'
                break
            initial = None
            if self.current is None:
                initial = self._begin_object(attempt)
                if self.current is None:
                    reason = 'object_review_complete'
                    break
            request = self._request(attempt)
            observations = [item for _, item in run.recent_observations]
            crops = [delivery for item in observations for delivery in item.deliveries]
            paired = any(len({d.frame['view_id'] for d in item.deliveries}) > 1 for item in observations)
            reply, row, path = run.dispatch(request, (*run.review_originals, *crops), paired_crops=paired)
            row.update(review_attempt=attempt, tool_step=self.used_steps + 1, review_target=self.current,
                       budget_charged=False)
            if initial is not None:
                key = 'automatic_package_pose' if self.categories[self.current] in PACKAGE_CATEGORIES else 'automatic_overhead'
                row[key] = initial
            if reply.raw is None:
                row['status'] = 'provider_error'
                status, reason = 'stopped_provider', reply.error
                break
            try:
                value = run.decode_reply(reply.raw, row)
                save(path / 'raw_reply.json', value)
                action, arguments = decode_action(value, request['available_tools'], review_interface=SOM,
                                                  direct_hole_commits=self.policy.direct_hole_commits,
                                                  review_target=request['current_target'])
                row.update(action=action, arguments=arguments)
                run.feedback = self._apply(attempt, action, arguments, request)
            except (*INPUT_ERRORS, OverflowError) as error:
                run.feedback = {'status': 'rejected', 'error': str(error)}
            outcome = run.feedback['status']
            self.rejection_streak = self.rejection_streak + 1 if outcome == 'rejected' else 0
            auto_skip = self.rejection_streak >= MAX_CONSECUTIVE_REJECTIONS
            charged = outcome in ('applied', 'observed', 'skipped')
            self.used_steps += charged
            row.update(status=outcome, tool_result=run.feedback, scene_version=run.state.version,
                       budget_charged=charged)
            pending = self.pending()
            missing = pending.get(self.current, [])
            skipped = outcome == 'skipped' or auto_skip
            if skipped or not missing:
                skip_reason = run.feedback.get('reason')
                if auto_skip:
                    skip_reason = 'consecutive_rejection_limit'
                    row['automatic_skip'] = {'reason': skip_reason, 'consecutive_rejections': self.rejection_streak}
                self.completed.append({'object_id': self.current, 'remaining_pins': missing,
                                       'status': 'skipped' if skipped else 'resolved',
                                       **({'reason': skip_reason} if skipped else {})})
                self.current = None
                if not any(ident in pending for ident in self.queue):
                    reason = 'object_review_complete'
                    break
        pending = self.pending()
        run.object_review = {'completed': self.completed, 'current_object': self.current,
                             'not_started': [ident for ident in self.queue if ident in pending],
                             'charged_steps': self.used_steps}
        return status, reason
