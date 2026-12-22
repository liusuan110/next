"""Execute Route B with one opening and a bounded sequence of explicit actions."""

from collections import defaultdict, deque
import json

from .files import save, sha256
from .geometry import BoardImages
from .instance_assignment import register_instances
from .instance_opening import InstanceOpening, decode_matching_reply
from .initial_contacts import blank_contacts, contact_request, merge_contacts
from .paired_opening import seal_opening
from .reader_encoding import decode_model_reply
from .sequential_review import SequentialReview
from .evidence_review import EvidenceReview
from .som_grounding import opening_marks
from .state import INPUT_ERRORS, compile_report
from .tool_loop_observations import ToolObservations, normalize_rect
from .tool_loop_opening import opening_image_records, opening_request, opening_snapshot, validate_opening
from .tool_loop_protocol import ARCHITECTURE, SOM, ToolPolicy, decode_action
from .tool_loop_state import ToolLoopState
from .tool_loop_response import decode_response, truncated_response


REPLY_ERRORS = (*INPUT_ERRORS, OverflowError)
RECENT_OBSERVATION_LIMIT = 3


def _guided_targets(result):
    return [target for target in result.get('target_observations', [result])
            if target.get('proposal', {}).get('choice_ids')]


def execute_tool_loop(public, output, provider, config):
    policy = ToolPolicy.from_config(config)
    output.mkdir()
    images = BoardImages(public, output / 'images', input_profile=config.get('input_profile'))
    if images.single_photo and (policy.mode not in ('direct', 'fixed') or not policy.instance_opening
                                or not policy.opening_contacts or policy.assume_board_inserted
                                or policy.review_interface != 'pixel' or policy.recovery_policy != 'legacy'):
        raise ValueError('single photo requires the physical single-view discovery and contact policy')
    if policy.fixed_view is not None and policy.fixed_view not in images.views:
        raise ValueError('fixed review camera is absent from the public inputs')
    run = ToolLoopRun(public, output, provider, config, images, policy)
    save(output / 'RUN.json', {'agent_architecture': ARCHITECTURE, 'provider': provider.name,
                               **({'input_profile': config['input_profile']} if images.single_photo else {}),
                               'mode': policy.mode, 'max_tool_steps': policy.max_steps,
                               'fixed_review_view': policy.fixed_view, 'tool_transport': policy.transport,
                               'require_choice_lead': policy.require_choice_lead,
                               'allow_hole_projection': policy.allow_hole_projection,
                               'assume_board_inserted': policy.assume_board_inserted,
                               **({'recovery_policy': policy.recovery_policy} if policy.recovery_policy != 'legacy' else {}),
                               **({'sequential_review': True, 'max_review_attempts': policy.max_review_attempts}
                                  if policy.sequential_review else {}),
                               **({'review_interface': SOM} if policy.review_interface == SOM else {}),
                               **({'som_grounding': True} if policy.som_grounding else {}),
                               **({'instance_opening': True} if policy.instance_opening else {}),
                               **({'opening_contacts': True} if policy.opening_contacts else {}),
                               **({'identity_repair': True} if policy.identity_repair else {}),
                               **({'global_review': True} if policy.global_review else {}),
                               **({'evidence_hypotheses': True} if policy.evidence_hypotheses else {}),
                               **({'evidence_graph': True} if policy.evidence_graph else {}),
                               **({'terminal_review': True} if policy.terminal_review else {}),
                               'model_config': config.get('model_config')})
    status, reason = run.open()
    if config.get('formal_trace'):
        tools = run.observation_tools
        bindings = [{'color': color, 'views': views, 'bindings': assigned}
                    for (color, views), assigned in sorted(tools.wire_assignments.items())]
        save(output / 'OPENING_CACHE.json', {'assignments': bindings,
             'registered_paths': list(tools.registered_paths()) if run.state.current and bindings else []})
        save(output / 'INTERVENTION.json', {'config': config, 'registration_called': run.registration_called})
    if status == 'finished' and policy.max_steps:
        if config.get('disable_spatial_review'):
            run.observation_tools.disable_spatial_paths = True
            run.observation_tools._wire_evidence_cache.clear()
        status, reason = run.review()
    return run.finish(status, reason)


class ToolLoopRun:
    def __init__(self, public, output, provider, config, images, policy):
        self.output, self.provider, self.config = output, provider, config
        self.images, self.policy = images, policy
        self.state = ToolLoopState(images, output / 'states')
        self.originals = images.originals()
        self.opening_records = opening_image_records(self.originals, images.known)
        self.marks_by_image = None
        if policy.som_grounding:
            records, self.marks_by_image = [], {}
            for delivery, record in zip(self.originals, self.opening_records, strict=True):
                record, marks = opening_marks(delivery, record, images.projected[delivery.frame['view_id']])
                records.append(record)
                self.marks_by_image[delivery.frame['observation']] = marks
            self.opening_records = tuple(records)
            save(output / 'OPENING_MARKS.json', self.marks_by_image)
        self.original_ids = {item.frame['observation'] for item in self.originals}
        self.top_first = policy.mode == 'active' and (policy.instance_opening or policy.assume_board_inserted)
        self.observation_tools = ToolObservations(
            self.state, self.originals, public, geometry_guides=self.top_first and policy.review_interface == SOM,
            assume_board_inserted=policy.assume_board_inserted,
            stable_hole_labels=policy.recovery_policy == 'evidence_v2',
            recovery_policy=policy.recovery_policy,
            contact_evidence_review=policy.passive_review == 'blind_active',
            global_review=policy.global_review,
            spatial_jumper_review=policy.evidence_graph and policy.assume_board_inserted,
            terminal_review=policy.terminal_review,
            allowed_views=(policy.fixed_view,) if policy.fixed_view else None)
        self.review_base_view = self.observation_tools.projection.top if self.top_first else policy.fixed_view
        self.review_originals = tuple(item for item in self.originals
                                      if self.review_base_view in (None, item.frame['view_id']))
        self.review_original_records = tuple(record for record in self.opening_records
                                             if self.review_base_view in (None, record['frame']['view_id']))
        self.recent_observations = deque(maxlen=RECENT_OBSERVATION_LIMIT)
        self.rows = []
        self.seen = {}
        self.last_duplicate = None
        self.choices = []
        self.tool_result = None
        self.feedback = None
        self.rejected_hole_conflicts = {}
        self.object_review = None
        self.observation_sequence = 0
        self.local_tool_events = []
        self.registration_called = False
        self.terminal_measurements = 0

    def decode_reply(self, raw, row):
        if self.policy.recovery_policy == 'legacy':
            return decode_model_reply(raw)
        value, receipt = decode_response(raw)
        if receipt:
            row['response_normalization'] = receipt
        return value

    def dispatch(self, request, deliveries, *, paired_crops=False):
        path = self.output / f'round_{request["index"]:03d}'
        path.mkdir()
        save(path / 'request.json', request)
        reply = self.provider.complete(request)
        crop_count = sum(item.frame['observation'] not in self.original_ids for item in deliveries)
        if 'passive_review' in request or 'joint_contact_review' in request:
            crop_count = sum(record['frame']['observation'] not in self.original_ids for record in request['images'])
        row = {'index': request['index'], 'stage': request['stage'],
               'dispatched': reply.dispatched, 'delivered': reply.delivered,
               'network_request': reply.network_request, 'original_usage': reply.receipt or {},
               'images_delivered': len(request['images']), 'crop_images_delivered': crop_count,
               'contains_paired_crops': paired_crops}
        self.rows.append(row)
        if reply.raw is not None:
            raw = path / 'raw_reply.txt'
            raw.write_bytes(reply.raw)
            row['response_sha256'] = sha256(raw)
            self.state.delivered(deliveries)
        if reply.error is not None:
            row['provider_error'] = reply.error
        return reply, row, path

    def open(self):
        if self.policy.instance_opening:
            return self.open_instances()
        error, previous = None, None
        for attempt in ((1,) if self.config.get('single_call') else (1, 2)):
            request = opening_request(attempt, self.opening_records, self.images, self.config,
                                      schema_error=error, previous_reply=previous)
            reply, row, path = self.dispatch(request, self.originals)
            row['opening_attempt'] = attempt
            if reply.raw is None:
                return 'stopped_provider', reply.error
            previous = None
            try:
                previous = self.decode_reply(reply.raw, row)
                save(path / 'raw_reply.json', previous)
                partial = attempt == 2 or self.config.get('single_call', False)
                opening = validate_opening(previous, self.state, self.originals, allow_partial_witnesses=partial,
                                           marks_by_image=self.marks_by_image)
                self.state.apply_action('opening', opening)
            except REPLY_ERRORS as exc:
                error = str(exc)
                row.update(status='invalid_opening', schema_error=error)
            else:
                if attempt == 2:
                    first = self.output / 'round_001' / 'raw_reply.json'
                    if first.is_file():
                        first.rename(first.with_name('parsed_attempt.json'))
                    save(first, previous)
                save(self.output / 'round_001' / 'accepted_opening.json', opening)
                save(self.output / 'round_001' / 'objects.json', opening_snapshot(self.state))
                row.update(status='accepted', scene_version=self.state.version)
                if 'opening_warnings' in opening:
                    row['opening_warnings'] = opening['opening_warnings']
                return 'finished', None
        return 'stopped_invalid_opening', error

    def open_instances(self):
        inventory = InstanceOpening(self.state, self.originals, self.opening_records, self.config)
        error = None
        overview_only = False
        for attempt in (1, 2):
            request = inventory.discovery_request(attempt, error=error, overview_only=overview_only)
            offered = {record['frame']['observation'] for record in request['images']}
            deliveries = tuple(item for item in self.originals if item.frame['observation'] in offered)
            reply, row, path = self.dispatch(request, deliveries)
            row.update(opening_task='discover', opening_attempt=attempt)
            if overview_only:
                row['discovery_scope'] = 'overhead_only'
            if reply.raw is None:
                receipt = reply.receipt or {}
                if (inventory.recovery and attempt == 1 and receipt.get('http_status') == 200
                        and receipt.get('answer_gate') == 'deadline_exceeded'):
                    overview_only = True
                    row['status'] = 'discovery_deadline'
                    continue
                if inventory.recovery and truncated_response(reply) and attempt == 1:
                    error = 'Output was truncated. Return only the compact objects JSON, without explanations.'
                    row.update(status='invalid_opening', schema_error=error)
                    continue
                return 'stopped_provider', reply.error
            try:
                decoded = self.decode_reply(reply.raw, row)
                save(path / 'raw_reply.json', decoded)
                if inventory.recovery:
                    issues, normalizations = inventory.discover_recoverable(decoded, retain=attempt == 2,
                                                                          allowed_images=offered)
                    row.update(discovery_issues=issues, discovery_normalizations=normalizations)
                    if issues and attempt == 1:
                        error = issues
                        row.update(status='partial_inventory', located_instances=len(inventory.anchors))
                        continue
                    if not inventory.anchors and issues:
                        raise ValueError('No usable body observations after discovery repair')
                else:
                    inventory.discover(decoded)
                opening = inventory.opening()
            except REPLY_ERRORS as exc:
                error = str(exc)
                row.update(status='invalid_opening', schema_error=error)
            else:
                row.update(status='inventory_accepted', located_instances=len(inventory.anchors))
                break
        else:
            if inventory.recovery and inventory.anchors:
                opening = inventory.opening()
                row.update(status='retained_partial_inventory', schema_error=error)
            else:
                return 'stopped_invalid_opening', error

        provider_error = None
        if not self.images.single_photo and (inventory.anchors or inventory.leads):
            correction = None
            for attempt in (1, 2):
                request = inventory.matching_request(len(self.rows) + 1, error=correction)
                reply, row, path = self.dispatch(request, self.originals)
                row.update(opening_task='match', match_attempt=attempt)
                if reply.raw is None:
                    if inventory.recovery and truncated_response(reply) and attempt == 1:
                        correction = 'Output was truncated. Return only the compact matching JSON, without explanations.'
                        row.update(status='invalid_matches', schema_error=correction)
                        continue
                    row['status'] = 'matching_unavailable'
                    if attempt == 1:
                        provider_error = reply.error
                    break
                try:
                    if inventory.recovery:
                        try:
                            decoded = self.decode_reply(reply.raw, row)
                            error, repair = None, None
                        except ValueError:
                            decoded, error, repair = decode_matching_reply(reply.raw)
                    else:
                        decoded, error, repair = decode_matching_reply(reply.raw)
                    save(path / 'raw_reply.json', decoded)
                    errors = inventory.match(decoded, retain=attempt == 2)
                    opening = inventory.opening()
                    row.update(status='accepted_with_match_rejections' if errors else 'accepted',
                               cross_view_matches=len(inventory.matches),
                               **({'json_repair': repair, 'schema_error': error} if repair else {}))
                    if errors:
                        row['match_errors'] = errors
                    if inventory.recovery and attempt == 1 and inventory.missing_body_views():
                        correction = {'missing_second_body_view': inventory.missing_body_views(), 'errors': errors}
                        row['status'] = 'partial_matches'
                        continue
                    if repair != 'complete_rows_only':
                        break
                    correction = error
                    row['status'] = 'partial_matches' if inventory.matches else 'invalid_matches'
                except REPLY_ERRORS as exc:
                    correction = str(exc)
                    row.update(status='invalid_matches', schema_error=correction)

        if (not self.images.single_photo and not provider_error
                and (request := inventory.dense_recheck_request(len(self.rows) + 1))):
            reply, row, path = self.dispatch(request, self.originals)
            row['opening_task'] = 'dense_recheck'
            if reply.raw is None:
                row['status'] = 'recheck_unavailable'
            else:
                try:
                    decoded = self.decode_reply(reply.raw, row)
                    save(path / 'raw_reply.json', decoded)
                    errors = inventory.add_dense_recheck(decoded)
                    opening = inventory.opening()
                    row.update(status='accepted_with_recheck_rejections' if errors else 'accepted',
                               added_objects=list(inventory.rechecked_ids), recheck_errors=errors)
                except REPLY_ERRORS as exc:
                    row.update(status='invalid_recheck', schema_error=str(exc))

        request = None
        if not self.images.single_photo and not provider_error:
            request = inventory.witness_request(len(self.rows) + 1)
            opening = inventory.opening()
            row['automatic_surfaces'] = len(inventory.automatic_surfaces)
        if request:
            reply, row, path = self.dispatch(request, ())
            row['opening_task'] = 'witness'
            if reply.raw is None:
                row['status'] = 'witness_unavailable'
            else:
                try:
                    decoded = self.decode_reply(reply.raw, row)
                    save(path / 'raw_reply.json', decoded)
                    errors = inventory.witness(decoded)
                    opening = inventory.opening()
                    row.update(status='accepted_with_witness_rejections' if errors else 'accepted',
                               confirmed_surfaces=len(inventory.surfaces))
                    if errors:
                        row['witness_errors'] = errors
                except REPLY_ERRORS as exc:
                    row.update(status='invalid_witnesses', schema_error=str(exc))

            if inventory.recovery and not self.policy.identity_repair:
                needs = [item for item in inventory.identity_readiness()
                         if item['status'] == 'insufficient_surface_views'
                         and item['object_id'] in request.get('surface_views', {})]
                if needs and (reply.raw is not None or truncated_response(reply)):
                    repair_request = {**request, 'index': len(self.rows) + 1,
                                      'instance_opening_task': 'witness_repair', 'identity_readiness': needs,
                                      'surface_views': {item['object_id']: request['surface_views'][item['object_id']]
                                                        for item in needs},
                                      'prompt': request['prompt'] +
                                      '\nRepair only the listed insufficient_surface_views. Previously accepted '
                                      'surface choices are retained. Check whether the two circle centers really '
                                      'belong to this object rather than a crossing wire. Select another offered '
                                      'pair if needed. Use [] if no offered pair belongs to the object; never guess.'}
                    reply, row, path = self.dispatch(repair_request, ())
                    row['opening_task'] = 'witness_repair'
                    if reply.raw is None:
                        row['status'] = 'witness_repair_unavailable'
                    else:
                        try:
                            decoded = self.decode_reply(reply.raw, row)
                            save(path / 'raw_reply.json', decoded)
                            errors = inventory.witness(decoded, retain=True)
                            opening = inventory.opening()
                            row.update(status='accepted_with_witness_rejections' if errors else 'accepted',
                                       witness_errors=errors, identity_readiness=inventory.identity_readiness())
                        except REPLY_ERRORS as exc:
                            row.update(status='invalid_witness_repair', schema_error=str(exc))

        if self.policy.identity_repair and not provider_error:
            self.repair_opening_identity(inventory)
            opening = inventory.opening()
        if (self.policy.evidence_graph and self.policy.assume_board_inserted
                and not self.policy.fixed_view and not provider_error):
            if not self.config.get('disable_registration'):
                self.registration_called = True
                register_instances(inventory, self.observation_tools)
            opening = inventory.opening()
        records = inventory.decorate('registered_instances')
        if self.policy.opening_contacts and not provider_error:
            opening, provider_error = self.read_initial_contacts(opening, records, inventory.identity_readiness())
        self.state.apply_action('opening', opening)
        if inventory.recovery:
            self.identity_readiness = inventory.identity_readiness()
        if self.policy.global_review:
            inventory.note_identity_competition()
            self.identity_alerts = list(inventory.identity_alerts.values())
        self.review_original_records = tuple(record for record in records
                                             if self.review_base_view in (None, record['frame']['view_id']))
        registry = {**inventory.audit(), 'images': list(records)}
        if self.policy.evidence_graph:
            self.opening_registry = registry
        save(self.output / 'INSTANCE_REGISTRY.json', registry)
        if self.policy.opening_contacts:
            seal_opening(self, opening, registry)
        save(self.output / 'round_001' / 'accepted_opening.json', opening)
        save(self.output / 'round_001' / 'objects.json', opening_snapshot(self.state))
        row['scene_version'] = self.state.version
        return ('stopped_provider', provider_error) if provider_error else ('finished', None)

    def repair_opening_identity(self, inventory):
        request = inventory.identity_repair_request(len(self.rows) + 1, max_attempts=1)
        if request is None:
            return
        reply, row, path = self.dispatch(request, self.originals)
        row['opening_task'] = 'identity_repair'
        if reply.raw is None:
            row['status'] = 'identity_repair_unavailable'
            return
        try:
            value = self.decode_reply(reply.raw, row)
            save(path / 'raw_reply.json', value)
            errors = inventory.repair_identity(value)
            row.update(status='accepted_with_identity_rejections' if errors else 'accepted',
                       identity_errors=errors, identity_readiness=inventory.identity_readiness())
        except REPLY_ERRORS as exc:
            row.update(status='invalid_identity_repair', schema_error=str(exc))
            return
        if not inventory.identity_repair_changed:
            return
        # A new region or explicit regeneration gets a genuinely new candidate menu.
        request = inventory.witness_request(len(self.rows) + 1, regenerate=True)
        if request is None:
            return
        reply, row, path = self.dispatch(request, ())
        row['opening_task'] = 'relocated_witness'
        if reply.raw is None:
            row['status'] = 'relocated_witness_unavailable'
            return
        try:
            value = self.decode_reply(reply.raw, row)
            save(path / 'raw_reply.json', value)
            errors = inventory.witness(value, retain=True)
            row.update(status='accepted_with_witness_rejections' if errors else 'accepted',
                       witness_errors=errors, identity_readiness=inventory.identity_readiness())
        except REPLY_ERRORS as exc:
            row.update(status='invalid_relocated_witness', schema_error=str(exc))

    def read_initial_contacts(self, opening, records, identity_evidence):
        """Give all arms the same explicit contact prediction opportunity before S0."""
        proposal, errors, claimed = blank_contacts(opening), None, set()
        for attempt in (1, 2):
            request = contact_request(len(self.rows) + 1, proposal, records, self.config.get('model_config'),
                                      errors=errors, single_photo=self.images.single_photo)
            request['identity_evidence'] = identity_evidence
            reply, row, path = self.dispatch(request, self.originals)
            row.update(opening_task='initial_contacts', initial_contact_attempt=attempt)
            if reply.raw is None:
                if truncated_response(reply) and attempt == 1:
                    errors = ['Reply was truncated. Return only a compact contacts object.']
                    row.update(status='invalid_initial_contacts', schema_error=errors[0])
                    continue
                row['status'] = 'initial_contacts_unavailable'
                return proposal, reply.error or 'initial_contacts_unavailable'
            try:
                value = self.decode_reply(reply.raw, row)
                save(path / 'raw_reply.json', value)
                proposal, errors, claimed = merge_contacts(proposal, value, self.images.board,
                                                           previous_claims=claimed, allow_open=self.images.single_photo)
                row.update(status='partial_initial_contacts' if errors else 'accepted',
                           contact_errors=errors, initial_pins_reported=len(claimed))
                if not errors:
                    break
            except REPLY_ERRORS as exc:
                errors = [str(exc)]
                row.update(status='invalid_initial_contacts', schema_error=str(exc))
        save(self.output / 'INITIAL_CONTACTS.json', {
            'scene': proposal['scene'], 'reported_pins': [list(key) for key in sorted(claimed)],
            'unresolved_format_errors': errors or [], 'prediction_basis': 'shared_original_images',
            'reviewed': False})
        return proposal, None

    def review_request(self, step):
        som = self.policy.review_interface == SOM
        views = {view: [info['width'], info['height']] for view, info in self.images.views.items()
                 if self.policy.fixed_view in (None, view)}
        regions = defaultdict(dict)
        for source in self.state.sources:
            if source['view_id'] in views:
                regions[source['object']][source['view_id']] = source['rect_native']
        contacts = [{'object_id': obj['id'], 'category': obj['category'],
                     'pins': {pin['label']: pin.get('hole') or pin.get('external') or pin['connection_state']
                              for pin in obj['pins']},
                     **({'opening_region_views': list(regions[obj['id']])} if som
                        else {'opening_regions_native': regions[obj['id']]})}
                    for obj in self.state.current['instances']]
        feedback = self.feedback
        if feedback and feedback['status'] == 'observed':
            feedback = {'status': 'observed', 'image_ids': feedback.get('image_ids', [])}
        report = compile_report(self.state.current, self.images)
        crops = [record for _, item in self.recent_observations for record in item.records]
        recent = [{'action': action, **item.result} for action, item in self.recent_observations
                  if item.result is not self.tool_result]
        pending = {}
        if self.top_first and som:
            for action, item in self.recent_observations:
                if action != 'inspect_marked_holes':
                    continue
                for target in _guided_targets(item.result):
                    proposal = target['proposal']
                    ident = target['object_id']
                    pins = [pin for owner, pin in report['unresolved'] if owner == ident and pin in target['eligible_pins']]
                    if pins:
                        pending[ident] = {'object_id': ident, 'pins': pins, 'image_ids': target['image_ids'],
                                          'choice_ids': proposal['choice_ids'],
                                          'suggested_side_view': proposal.get('suggested_side_view')}
        return {'index': len(self.rows) + 1, 'stage': 'review', 'agent_architecture': ARCHITECTURE,
                **({'review_interface': SOM} if som else {}),
                **({'assume_board_inserted': True} if self.policy.assume_board_inserted else {}),
                **({'direct_hole_commits': True} if self.policy.direct_hole_commits else {}),
                **({'grouped_hole_inspection': True} if self.policy.grouped_hole_inspection else {}),
                'prompt': self.policy.review_prompt(primary_view=self.review_base_view if self.top_first else None),
                'images': [*self.review_original_records, *crops],
                'available_tools': list(self.policy.tools), 'tool_transport': self.policy.transport,
                'available_views': views,
                **({'primary_view': self.review_base_view} if self.top_first else {}),
                'remaining_tool_steps': self.policy.max_steps - step + 1,
                'contacts': contacts, 'scene_version': self.state.version,
                'hole_conflicts': report['conflicts'],
                'rejected_hole_conflicts': list(self.rejected_hole_conflicts.values()),
                'unresolved_pins': [{'object_id': ident, 'pin': pin} for ident, pin in report['unresolved']],
                **({'pending_guided_contacts': list(pending.values())} if pending else {}),
                'recent_tool_observations': recent,
                'latest_observation': self.tool_result, 'previous_action_result': feedback}

    def review(self):
        if self.policy.sequential_review:
            controller = EvidenceReview if self.policy.recovery_policy == 'evidence_v2' else SequentialReview
            return controller(self).review()
        for step in range(1, self.policy.max_steps + 1):
            request = self.review_request(step)
            crops = [delivery for _, item in self.recent_observations for delivery in item.deliveries]
            paired = any(len({delivery.frame['view_id'] for delivery in item.deliveries}) > 1
                         for _, item in self.recent_observations)
            reply, row, path = self.dispatch(request, (*self.review_originals, *crops), paired_crops=paired)
            row['tool_step'] = step
            if reply.raw is None:
                return 'stopped_provider', reply.error
            try:
                decoded = self.decode_reply(reply.raw, row)
                save(path / 'raw_reply.json', decoded)
                action, arguments = decode_action(decoded, self.policy.tools,
                                                  review_interface=self.policy.review_interface,
                                                  grouped_hole_inspection=self.policy.grouped_hole_inspection,
                                                  direct_hole_commits=self.policy.direct_hole_commits)
                row.update(action=action, arguments=arguments)
                if action == 'finish':
                    row.update(status='finished', scene_version=self.state.version)
                    return 'finished', None
                self.feedback = self.apply_tool(step, action, arguments)
            except REPLY_ERRORS as exc:
                self.feedback = {'status': 'rejected', 'error': str(exc)}
            row.update(tool_result=self.feedback, status=self.feedback['status'], scene_version=self.state.version)
            if row.get('action') == 'commit_contacts':
                row['revisions'] = self.feedback.get('revisions', [])
            if self.feedback.get('stop_reason'):
                return 'finished', self.feedback['stop_reason']
        return 'finished', 'tool_budget_exhausted'

    def apply_tool(self, step, action, arguments):
        if action == 'commit_contacts':
            self.last_duplicate = None
            frames = {ident for ident, frame in self.state.frames.items()
                      if self.policy.fixed_view in (None, frame['view_id'])
                      and (self.policy.global_review or not self.top_first or ident not in self.original_ids
                           or frame['view_id'] == self.review_base_view)}
            result = self.state.apply_action(
                action, arguments, choices=self.choices, allowed_frames=frames,
                require_choice_lead=self.policy.require_choice_lead,
                allow_hole_projection=self.policy.allow_hole_projection)
            for conflict in result.get('rejected_hole_conflicts', []):
                self.rejected_hole_conflicts[conflict['hole']] = {**conflict, 'tool_step': step}
            return result

        normalized, key = self.observation_key(action, arguments)
        expanded_repeat = False
        if (self.policy.recovery_policy == 'evidence_v2' and action == 'inspect_marked_holes'
                and normalized.get('window') is None and key in self.seen
                and self.seen[key].result.get('scope') in
                {'entry_endpoint_search', 'entry_board_search', 'wire_body_search'}):
            # Expand once, then reuse the expanded cache on subsequent repeats.
            normalized, key = self.observation_key(action, {**normalized, 'window': {}})
            expanded_repeat = True
        if key in self.seen:
            if action == 'inspect_marked_holes':
                item = self.seen[key]
                cached = (action, item)
                if cached in self.recent_observations:
                    self.recent_observations.remove(cached)
                self.retain_observation(*cached)
                self.tool_result = item.result
                if self.policy.recovery_policy == 'evidence_v2':
                    for choice in item.bindings or item.result.get('choices', {}).values():
                        if choice not in self.choices:
                            self.choices.append(choice)
                image_ids = item.result['image_ids']
                repeated = key == self.last_duplicate
                self.last_duplicate = key
                return {'status': 'duplicate', 'image_ids': image_ids,
                        'cached_choices_ref': 'latest_observation.choices',
                        'message': f'Already rendered in {", ".join(image_ids)}. Do not repeat this call. '
                                   'Use the cached choices to commit, expand window cols, or inspect another target.',
                        **({'stop_reason': 'repeated_observation'} if self.policy.som_grounding and repeated else {})}
            return {'status': 'duplicate', 'message': 'This observation was already rendered. Use its retained images '
                    'if available, or choose a different target, view, or tool.'}
        self.last_duplicate = None
        if self.policy.recovery_policy == 'evidence_v2':
            self.observation_sequence += 1
            step = self.observation_sequence
        observation = getattr(self.observation_tools, action)(step, **normalized)
        if expanded_repeat:
            observation.result['request_normalization'] = 'expanded_repeated_wire_search_once'
        if self.policy.recovery_policy == 'evidence_v2':
            self.local_tool_events.append({'sequence': step, 'action': action, 'arguments': normalized,
                                           'image_ids': observation.result.get('image_ids', []),
                                           'views': list(dict.fromkeys(item.frame['view_id'] for item in observation.deliveries))})
        self.seen[key] = observation
        if observation.deliveries:
            self.retain_observation(action, observation)
        self.tool_result = observation.result
        self.choices.extend(observation.bindings or self.tool_result.get('choices', {}).values())
        return {**self.tool_result, 'status': 'observed'}

    def retain_observation(self, action, observation):
        # Keep the new observation and the older images that together cover the
        # most still-unresolved guided pins. Ties retain the newer evidence.
        if self.policy.grouped_hole_inspection and len(self.recent_observations) == self.recent_observations.maxlen:
            unresolved = {(obj['id'], pin['label']) for obj in self.state.current['instances'] for pin in obj['pins']
                          if pin.get('connection_state') == 'unknown'}
            coverage = []
            for name, item in (*self.recent_observations, (action, observation)):
                covered = {(target['object_id'], pin) for target in _guided_targets(item.result)
                           for pin in target['eligible_pins']} if name == 'inspect_marked_holes' else set()
                coverage.append(covered & unresolved)
            remove = max(range(len(self.recent_observations)),
                         key=lambda index: len(set().union(*coverage[:index], *coverage[index + 1:])))
            del self.recent_observations[remove]
        self.recent_observations.append((action, observation))

    def observation_key(self, action, arguments):
        args = dict(arguments)
        if action == 'inspect_region':
            targets = args['target_ids']
            if not isinstance(targets, list) or any(not isinstance(item, str) for item in targets):
                raise ValueError('target_ids must be an array of opening object IDs')
            paired = args.setdefault('paired', False)
            if type(paired) is not bool or (self.policy.fixed_view is not None and paired):
                raise ValueError('paired must be boolean and is available only in Active')
            args['target_ids'] = sorted(set(targets))
        elif action == 'inspect_marked_holes' and 'target_ids' in args:
            if not self.policy.grouped_hole_inspection:
                raise ValueError('grouped inspection is unavailable in this mode')
            targets = args['target_ids'] = sorted(args['target_ids'])
        else:
            targets = [args['object_id']]
        objects = {obj['id'] for obj in self.state.current['instances']}
        if any(not isinstance(item, str) or item not in objects for item in targets):
            raise ValueError('target must name an opening object ID')
        view, rect = args.get('view_id'), ()
        if action != 'inspect_package_pose':
            if self.policy.fixed_view is not None and view != self.policy.fixed_view:
                raise ValueError(f'Fixed only permits view {self.policy.fixed_view}')
            if action == 'inspect_marked_holes':
                if not isinstance(view, str) or view not in self.images.views:
                    raise ValueError('view_id must name a calibrated view')
                paired = args.get('paired')
                if ('paired' in args and type(paired) is not bool) or (self.policy.fixed_view is not None and paired):
                    raise ValueError('paired must be boolean and is available only in Active')
                if self.policy.assume_board_inserted or not self.policy.grouped_hole_inspection:
                    paired = args.setdefault('paired', False)
                scope = json.dumps({'pin': args.get('pin'), 'window': args.get('window'),
                                    'comparison_holes': args.get('comparison_holes')}, sort_keys=True)
                return args, (action, view, tuple(targets), scope, paired)
            rect = tuple(normalize_rect(self.images, view, args['rect_native']))
            args['rect_native'] = list(rect)
        key = (action, view, rect, tuple(sorted(set(targets))))
        if action == 'inspect_region':
            key += (args['paired'],)
        elif action == 'show_pin_candidates':
            key += (json.dumps(args['focus_points'], sort_keys=True),)
        return args, key

    def finish(self, status, reason):
        current = self.state.current
        if current is None:
            save(self.output / 'round_001' / 'objects.json', opening_snapshot(self.state))
            save(self.output / 'states' / 'S0.json', None)
        else:
            save(self.output / 'prediction.json', current)
        save(self.output / 'timeline.json', self.rows)
        dispatched = [row for row in self.rows if row['dispatched']]
        crop_packets = [row for row in dispatched if row['delivered'] and row['crop_images_delivered']]
        result = {'status': status, 'reason': reason, 'version': None if current is None else self.state.version,
                  'raw': current, 'processed': current,
                  'electrical': None if current is None else compile_report(current, self.images),
                  'recorded_dispatches': len(dispatched), 'delivered_crops': len(crop_packets),
                  'network_requests': sum(row['network_request'] for row in self.rows),
                  'delivered_images': sum(row['images_delivered'] for row in dispatched),
                  'delivered_crop_images': sum(row['crop_images_delivered'] for row in crop_packets),
                  'paired_crops_delivered': sum(row['contains_paired_crops'] for row in crop_packets),
                  **({'object_review': self.object_review} if self.object_review is not None else {})}
        if self.policy.recovery_policy == 'evidence_v2':
            finalization = (self.object_review or {}).get('global_review', {}).get('finalization') or {}
            if result['electrical'] is not None and 'connectivity' in finalization:
                # The contact-only graph remains reproducible from raw. The consensus
                # can additionally contain connections that require no exact hole.
                result['electrical']['consensus'] = finalization['connectivity']
            result['workflow_accounting'] = {
                'provider_requests': len(dispatched),
                'opening_requests': sum(row['stage'] == 'opening' for row in dispatched),
                'review_requests': sum(row['stage'] == 'review' for row in dispatched),
                'local_observations_rendered': len(self.local_tool_events),
                'response_normalizations': sum('response_normalization' in row for row in self.rows),
                'review_failures': sum(row.get('status') == 'rejected' for row in self.rows),
                'network_requests': result['network_requests'],
            }
            if self.object_review is not None:
                result['review_coverage'] = {
                    'all_board_contacts_reviewed': not self.object_review.get('unreviewed_contacts',
                                                                               self.object_review['unverified_contacts']),
                    'unverified_contact_count': sum(len(item['pins']) for item in self.object_review['unverified_contacts']),
                    'confirmed_contact_count': len(self.object_review['confirmed_contacts']),
                    'electrical_accuracy': 'requires_independent_scoring',
                }
            save(self.output / 'TOOL_EVENTS.json', self.local_tool_events)
        if self.config.get('formal_trace'):
            result['terminal_measurements'] = self.terminal_measurements
        save(self.output / 'RESULT.json', result)
        return result
