"""Create one auditable run from opening through postprocessing."""
import json

from .electrical import CATALOG
from .files import save, sha256
from .geometry import BoardImages
from .object_continuity import ObjectContinuity, OPENING_PROMPT, OPENING_PROMPT_COMPACT, OPENING_PROMPT_LITE, REVIEW_PROMPT
from .observation_planner import plan_observation
from .opening_wire_contacts import PROMPT as OPENING_WIRE_PROMPT, commit_wire_contacts, without_wire_holes
from .reader_encoding import (decode_model_reply, normalize_unambiguous_opening_fields,
                              normalize_unambiguous_review_fields, strip_internal_evidence_fields)
from .state import INPUT_ERRORS, SceneState, compile_report
from .strategy import Strategy, fixed_view_action
from .trimmer import complete_trimmer, estimate
from .tool_loop_protocol import ARCHITECTURE
from .visual_prompting import (build_candidate_choices, build_route_prompt, complementary_crop_spec,
                               render_calibrated_crop_guides, render_candidate_marks,
                               resolve_choice_observations_audited, slim_review_request)
from .wire_pairing import PAIR_PROMPT, PAIR_ROUTE, WirePairingReview, apply_opening_wire_pairing


def _crop_box_fn(review, state):
    from .focus import _rect
    import numpy as np
    views = state.images.views
    pitches = review.router.planner.pitches

    def make_rect(view, pts):
        cam = views[view]['camera']
        arr = np.asarray(pts, dtype=float).reshape(-1, 2)
        if not len(arr):
            return None
        return _rect(arr, cam['width'], cam['height'], pitches[view], wire=False, ordered=True)

    return make_rect


def _collect_proposals(review, state, row):
    instances = {obj['id']: obj for obj in state.current['instances']} if state.current else {}
    for key in ('spatial_red_jumpers', 'occluded_jumpers', 'scope_probe_contacts'):
        section = row.get(key)
        if not isinstance(section, dict):
            continue
        for ident, item in section.items():
            if not isinstance(item, dict) or not item.get('candidate_holes'):
                continue
            for pin in instances.get(ident, {}).get('pins', ()):
                review.proposed_candidate_holes[ident][pin['label']].update(item['candidate_holes'])
    passive = row.get('passive_leads')
    if isinstance(passive, dict):
        for ident, item in passive.items():
            holes_map = item.get('candidate_holes') if isinstance(item, dict) else None
            if isinstance(holes_map, dict):
                for role, holes in holes_map.items():
                    review.proposed_candidate_holes[ident][role].update(holes)
    groups = row.get('to92_group_inference')
    if isinstance(groups, dict):
        for ident, item in groups.items():
            holes_map = item.get('proposed_holes') if isinstance(item, dict) else None
            if isinstance(holes_map, dict):
                for role, holes in holes_map.items():
                    review.proposed_candidate_holes[ident][role].update(holes)


def execute(public, output, provider, config, prompts, *, normalize_reply=None, wire_pairing_evidence=None):
    if config.get('agent_architecture') == ARCHITECTURE:
        from .tool_loop import execute_tool_loop
        return execute_tool_loop(public, output, provider, config)
    if 'agent_architecture' in config:
        raise ValueError(f'unknown agent_architecture: {config["agent_architecture"]!r}')
    strategy = Strategy(config['mode'], config.get('plan', []))
    component_aware = strategy.mode == 'component_aware'
    max_calls, max_crops = config['max_calls'], config['max_crops']
    require_entry_evidence = config.get('require_entry_evidence', component_aware)
    revise_certified = config.get('revise_certified', False)
    discover_bodies = config.get('discover_resistor_sources', False)
    bind_resistors = config.get('bind_resistors_by_contact', False)
    verify_jumpers = config.get('verify_jumper_contacts', False)
    verify_crossing_jumper_identity = config.get('verify_crossing_jumper_identity', False)
    export_physical_jumpers = config.get('export_physical_jumper_overlay', False)
    adaptive_instrument_views = config.get('adaptive_instrument_views', False)
    retain_object_context = config.get('retain_object_context', False)
    seek_unresolved_contacts = config.get('seek_unresolved_contacts', False)
    ground_visual_notes = config.get('ground_visual_notes', False)
    transfer_black_body = config.get('transfer_black_body', False)
    verify_split_seats = config.get('verify_split_jumper_seats', False)
    recover_occluded_seats = config.get('recover_occluded_jumper_seats', False)
    verify_to92_contacts = config.get('verify_to92_contacts', False)
    verify_to92_base = config.get('verify_to92_base', False)
    to92_pinout = config.get('to92_pinout')
    to92_opening_entry_observations = config.get('to92_opening_entry_observations', False)
    infer_to92_groups = config.get('infer_to92_groups', False)
    to92_opening_target = config.get('to92_opening_target')
    verify_disc_contacts = config.get('verify_disc_contacts', False)
    verify_marked_resistors = config.get('verify_marked_resistors', False)
    verify_passive_leads = config.get('verify_passive_leads', False)
    verify_scope_probe_contacts = config.get('verify_scope_probe_contacts', False)
    infer_package_contacts = config.get('infer_package_contacts', False)
    verify_dip8_notch_rgb = config.get('verify_dip8_notch_rgb', False)
    prioritize_named_connections = config.get('prioritize_named_connections', False)
    fixed_review_view = config.get('fixed_review_view')
    opening_wire_contacts = config.get('opening_wire_contacts', False)
    verify_wire_pairing = config.get('verify_opening_wire_pairing', False)
    refine_archived_wire_precision = config.get('refine_archived_wire_precision', False)
    spatial_red_jumpers = config.get('verify_spatial_red_jumpers', False)
    occluded_jumpers = config.get('verify_occluded_jumpers', False)
    neutral_jumpers = config.get('verify_neutral_jumpers', False)
    iterative_review = config.get('iterative_evidence_review', False)
    vlm_visual_agent = config.get('vlm_visual_agent', False)
    visual_candidate_marks = config.get('visual_candidate_marks', vlm_visual_agent)
    paired_local_views = config.get('paired_local_views', vlm_visual_agent)
    route_scoped_prompts = config.get('route_scoped_prompts', vlm_visual_agent)
    retain_raw_wire_marks = config.get('retain_raw_wire_marks', vlm_visual_agent)
    clean_visual_marks = config.get('clean_visual_marks', vlm_visual_agent)
    cv_as_proposals_only = config.get('cv_as_proposals_only', vlm_visual_agent)
    allow_group_candidates = config.get('allow_group_candidates', vlm_visual_agent)
    lightweight_opening = config.get('lightweight_opening', False)
    compact_opening_boxes = config.get('compact_opening_boxes', False)
    calibrated_crop_guides = config.get('calibrated_crop_guides', False)
    require_choice_lead = config.get('require_choice_lead', True)
    allow_hole_projection = config.get('allow_hole_projection', False)
    if type(lightweight_opening) is not bool or (lightweight_opening and not component_aware):
        raise ValueError('lightweight_opening requires component-aware review')
    if any(type(flag) is not bool for flag in (compact_opening_boxes, calibrated_crop_guides,
                                              require_choice_lead, allow_hole_projection)):
        raise ValueError('visual-tool options must be booleans')
    if (compact_opening_boxes or calibrated_crop_guides) and not component_aware:
        raise ValueError('compact_opening_boxes and calibrated_crop_guides require component-aware review')
    if lightweight_opening and compact_opening_boxes:
        raise ValueError('lightweight_opening and compact_opening_boxes are mutually exclusive')
    if (type(max_calls) is not int or type(max_crops) is not int or max_calls < 1 or max_crops < 0
            or (strategy.mode == 'direct' and (max_calls, max_crops) != (1, 0))):
        raise ValueError('invalid call or crop budget')
    if type(require_entry_evidence) is not bool:
        raise ValueError('require_entry_evidence must be a boolean')
    if type(opening_wire_contacts) is not bool or (opening_wire_contacts and not component_aware):
        raise ValueError('opening_wire_contacts requires component-aware review')
    if type(verify_wire_pairing) is not bool or (verify_wire_pairing and not retain_object_context):
        raise ValueError('verify_opening_wire_pairing requires retained object context')
    if type(refine_archived_wire_precision) is not bool or (refine_archived_wire_precision and not verify_wire_pairing):
        raise ValueError('refine_archived_wire_precision requires archived input pairing')
    if type(spatial_red_jumpers) is not bool or (spatial_red_jumpers and not iterative_review):
        raise ValueError('verify_spatial_red_jumpers requires iterative evidence review')
    if type(occluded_jumpers) is not bool or (occluded_jumpers and not iterative_review):
        raise ValueError('verify_occluded_jumpers requires iterative evidence review')
    if type(neutral_jumpers) is not bool or (neutral_jumpers and not occluded_jumpers):
        raise ValueError('verify_neutral_jumpers requires occluded jumper verification')
    if type(iterative_review) is not bool or (iterative_review and not retain_object_context):
        raise ValueError('iterative evidence review requires retained object context')
    if type(revise_certified) is not bool or (revise_certified and not component_aware):
        raise ValueError('revise_certified requires component-aware review')
    if type(discover_bodies) is not bool or (discover_bodies and not component_aware):
        raise ValueError('discover_resistor_sources requires component-aware review')
    if type(bind_resistors) is not bool or (bind_resistors and not discover_bodies):
        raise ValueError('bind_resistors_by_contact requires resistor body discovery')
    if type(verify_jumpers) is not bool or (verify_jumpers and not component_aware):
        raise ValueError('verify_jumper_contacts requires component-aware review')
    if type(verify_crossing_jumper_identity) is not bool or (verify_crossing_jumper_identity and not retain_object_context):
        raise ValueError('verify_crossing_jumper_identity requires retained object context')
    if type(export_physical_jumpers) is not bool or (export_physical_jumpers and not verify_jumpers):
        raise ValueError('export_physical_jumper_overlay requires jumper contact verification')
    if type(adaptive_instrument_views) is not bool or (adaptive_instrument_views and not component_aware):
        raise ValueError('adaptive_instrument_views requires component-aware review')
    if type(retain_object_context) is not bool or (retain_object_context and not component_aware):
        raise ValueError('retain_object_context requires component-aware review')
    if type(seek_unresolved_contacts) is not bool or (seek_unresolved_contacts and not retain_object_context):
        raise ValueError('seek_unresolved_contacts requires retained object context')
    if type(ground_visual_notes) is not bool or (ground_visual_notes and not retain_object_context):
        raise ValueError('ground_visual_notes requires retained object context')
    if type(transfer_black_body) is not bool or (transfer_black_body and not (ground_visual_notes and seek_unresolved_contacts)):
        raise ValueError('transfer_black_body requires visual-note grounding and unresolved-contact review')
    if type(verify_split_seats) is not bool or (verify_split_seats and not (ground_visual_notes and verify_jumpers)):
        raise ValueError('verify_split_jumper_seats requires grounded visual notes and jumper verification')
    if type(recover_occluded_seats) is not bool or (recover_occluded_seats and not verify_split_seats):
        raise ValueError('recover_occluded_jumper_seats requires split jumper seat verification')
    if type(verify_to92_contacts) is not bool or (verify_to92_contacts and not retain_object_context):
        raise ValueError('verify_to92_contacts requires retained object context')
    if type(verify_to92_base) is not bool or (verify_to92_base and not verify_to92_contacts):
        raise ValueError('verify_to92_base requires outer-contact verification')
    if to92_pinout is not None and (to92_pinout != '2N3904' or not retain_object_context or verify_to92_contacts):
        raise ValueError('to92_pinout requires retained-object review and replaces legacy TO-92 verification')
    for option in (to92_opening_entry_observations, infer_to92_groups):
        if type(option) is not bool or (option and to92_pinout is None):
            raise ValueError('TO-92 direct observations and group inference require the package pose')
    if to92_opening_target is not None and not (isinstance(to92_opening_target, str) and to92_opening_target.strip()
                                                and (to92_opening_entry_observations or infer_to92_groups)):
        raise ValueError('TO-92 opening target requires a name and an enabled opening method')
    if type(verify_disc_contacts) is not bool or (verify_disc_contacts and not retain_object_context):
        raise ValueError('verify_disc_contacts requires retained object context')
    if type(verify_marked_resistors) is not bool or (verify_marked_resistors and not retain_object_context):
        raise ValueError('verify_marked_resistors requires retained object context')
    if type(verify_passive_leads) is not bool or (verify_passive_leads and not retain_object_context):
        raise ValueError('verify_passive_leads requires retained object context')
    if type(verify_scope_probe_contacts) is not bool or (verify_scope_probe_contacts and not retain_object_context):
        raise ValueError('verify_scope_probe_contacts requires retained object context')
    if type(infer_package_contacts) is not bool or (infer_package_contacts and not component_aware):
        raise ValueError('infer_package_contacts requires component-aware review')
    if type(verify_dip8_notch_rgb) is not bool or (verify_dip8_notch_rgb and not infer_package_contacts):
        raise ValueError('verify_dip8_notch_rgb requires rigid package contact inference')
    visual_flags = (vlm_visual_agent, visual_candidate_marks, paired_local_views, route_scoped_prompts,
                    retain_raw_wire_marks, clean_visual_marks, cv_as_proposals_only, allow_group_candidates)
    if any(type(flag) is not bool for flag in visual_flags):
        raise ValueError('VLM visual agent options must be booleans')
    if any(visual_flags) and not component_aware:
        raise ValueError('VLM visual agent options require component-aware review')
    if (retain_raw_wire_marks or clean_visual_marks) and not retain_object_context:
        raise ValueError('retain_raw_wire_marks and clean_visual_marks require retained object context')
    if type(prioritize_named_connections) is not bool or (prioritize_named_connections and not component_aware):
        raise ValueError('prioritize_named_connections requires component-aware review')
    if fixed_review_view is not None and not (
        isinstance(fixed_review_view, str) and component_aware and max_calls >= 2 and max_crops >= 1
    ):
        raise ValueError('fixed_review_view requires a component-aware review with budget for at least one follow-up')
    output.mkdir()
    images = BoardImages(public, output / 'images')
    if fixed_review_view is not None and fixed_review_view not in images.views:
        raise ValueError('fixed review camera is absent from the public inputs')
    originals = images.originals()
    if component_aware:
        from .component_review import ComponentReview, ComponentSceneState
        state = ComponentSceneState(images, output / 'states')
        review = ComponentReview(public, state, originals, revise_certified=revise_certified,
                                 discover_resistor_sources=discover_bodies, bind_resistors_by_contact=bind_resistors,
                                 verify_jumper_contacts=verify_jumpers, adaptive_instrument_views=adaptive_instrument_views,
                                 verify_marked_resistors=verify_marked_resistors,
                                 infer_package_contacts=infer_package_contacts,
                                 prioritize_named_connections=prioritize_named_connections,
                                 propose_cv_only=cv_as_proposals_only)
    else:
        state = SceneState(images, output / 'states')
        review = None
    continuity = (ObjectContinuity(state, output, review.router.planner, ground_visual_notes=ground_visual_notes,
                                   prefer_distal_fragments=verify_split_seats,
                                   plan_from_committed_evidence=iterative_review,
                                   retain_raw_wire_marks=retain_raw_wire_marks,
                                   clean_visual_marks=clean_visual_marks,
                                   bundled_identity_routes=lightweight_opening,
                                   pending_identity_only=lightweight_opening,
                                   admit_first_crop_body_marks=lightweight_opening)
                  if retain_object_context else None)
    wire_review = WirePairingReview(state, review.router.planner) if iterative_review and verify_wire_pairing else None
    transistor = None
    if to92_pinout is not None:
        from .to92_pose import To92ContactReview
        transistor = To92ContactReview(state, originals, review.router, to92_pinout)
    save(output / 'RUN.json', {'provider': provider.name, 'mode': strategy.mode,
                              'model_config': config.get('model_config'),
                              'require_entry_evidence': require_entry_evidence,
                              **({'opening_wire_contacts': True} if opening_wire_contacts else {}),
                              **({'verify_opening_wire_pairing': True} if verify_wire_pairing else {}),
                              **({'verify_spatial_red_jumpers': True} if spatial_red_jumpers else {}),
                              **({'verify_occluded_jumpers': True} if occluded_jumpers else {}),
                              **({'verify_neutral_jumpers': True} if neutral_jumpers else {}),
                              **({'iterative_evidence_review': True} if iterative_review else {}),
                              **({'fixed_review_view': fixed_review_view} if fixed_review_view is not None else {}),
                              **({'revise_certified': revise_certified, 'discover_resistor_sources': discover_bodies,
                                  'bind_resistors_by_contact': bind_resistors, 'verify_jumper_contacts': verify_jumpers,
                                  'adaptive_instrument_views': adaptive_instrument_views,
                                  'retain_object_context': retain_object_context,
                                  **({'verify_crossing_jumper_identity': True} if verify_crossing_jumper_identity else {}),
                                  **({'seek_unresolved_contacts': True} if seek_unresolved_contacts else {}),
                                  **({'ground_visual_notes': True} if ground_visual_notes else {}),
                                  **({'transfer_black_body': True} if transfer_black_body else {}),
                                  **({'verify_split_jumper_seats': True} if verify_split_seats else {}),
                                  **({'recover_occluded_jumper_seats': True} if recover_occluded_seats else {}),
                                  **({'verify_to92_contacts': True} if verify_to92_contacts else {}),
                                  **({'verify_to92_base': True} if verify_to92_base else {}),
                                  **({'to92_pinout': to92_pinout} if transistor else {}),
                                  **({'to92_opening_entry_observations': True} if to92_opening_entry_observations else {}),
                                  **({'infer_to92_groups': True} if infer_to92_groups else {}),
                                  **({'to92_opening_target': to92_opening_target} if to92_opening_target else {}),
                                  **({'verify_disc_contacts': True} if verify_disc_contacts else {}),
                                  **({'verify_marked_resistors': True} if verify_marked_resistors else {}),
                                  **({'verify_passive_leads': True} if verify_passive_leads else {}),
                                  **({'verify_scope_probe_contacts': True} if verify_scope_probe_contacts else {}),
                                  **({'infer_package_contacts': True} if infer_package_contacts else {}),
                                  **({'verify_dip8_notch_rgb': True} if verify_dip8_notch_rgb else {}),
                                  **({'prioritize_named_connections': True} if prioritize_named_connections else {}),
                                  **({'vlm_visual_agent': True} if vlm_visual_agent else {}),
                                  **({'visual_candidate_marks': True} if visual_candidate_marks else {}),
                                  **({'paired_local_views': True} if paired_local_views else {}),
                                  **({'route_scoped_prompts': True} if route_scoped_prompts else {}),
                                  **({'retain_raw_wire_marks': True} if retain_raw_wire_marks else {}),
                                  **({'clean_visual_marks': True} if clean_visual_marks else {}),
                                  **({'cv_as_proposals_only': True} if cv_as_proposals_only else {}),
                                  **({'allow_group_candidates': True} if allow_group_candidates else {}),
                                  **({'lightweight_opening': True} if lightweight_opening else {}),
                                  **({'compact_opening_boxes': True} if compact_opening_boxes else {}),
                                  **({'calibrated_crop_guides': True} if calibrated_crop_guides else {}),
                                  **({'require_choice_lead': False} if not require_choice_lead else {}),
                                  **({'allow_hole_projection': True} if allow_hole_projection else {}),
                                  'export_physical_jumper_overlay': export_physical_jumpers}
                                 if component_aware else {}),
                              'max_calls': max_calls, 'max_crops': max_crops, 'plan': strategy.plan})
    rows, calls, crops, network_requests = [], 0, 0, 0
    total_delivered_images, total_crop_images, paired_crops_delivered = 0, 0, 0
    action = None
    deliveries = originals
    original_ids = {item.frame['observation'] for item in originals}
    next_obs = 4
    active_choices = []
    status, reason = 'finished', None
    hints, route = {}, None
    for index in range(1, max_calls + 1):
        stage = 'opening' if index == 1 else 'review'
        row = {'index': index, 'stage': stage, 'observation': action, 'delivered': False, 'dispatched': False}
        rows.append(row)
        turn = output / f'round_{index:03}'
        turn.mkdir()
        request = {'index': index, 'stage': stage, 'prompt': prompts[stage],
                   'observation': action, 'images': [delivery.record() for delivery in deliveries],
                   'catalog': CATALOG, 'given_external': images.known, 'model_config': config.get('model_config')}
        if state.current is not None:
            request.update(scene_version=state.version, scene=state.current, remaining_crops=max_crops - crops,
                           previous_revision=rows[-2].get('revisions', []))
        delivered_choices = []
        if continuity is not None and stage == 'review':
            request['object_context'] = continuity.request_context(route)
            request['images'] = continuity.decorate(deliveries, route, f'round_{index:03d}_marked')
        if stage == 'review' and calibrated_crop_guides:
            guided_records = []
            for delivery, rec in zip(deliveries, request['images']):
                if delivery.frame['observation'] not in original_ids:
                    view_id = delivery.frame['view_id']
                    rec = render_calibrated_crop_guides(
                        delivery, images.projected.get(view_id, ()),
                        f'round_{index:03d}_guides', base_record=rec,
                    )
                guided_records.append(rec)
            request['images'] = guided_records
        if stage == 'review' and visual_candidate_marks and active_choices:
            marked_records = []
            for delivery, rec in zip(deliveries, request['images']):
                if delivery.frame['observation'] not in original_ids:
                    rec, marked = render_candidate_marks(
                        delivery, active_choices, f'round_{index:03d}_choices', base_record=rec)
                    delivered_choices.extend(marked)
                marked_records.append(rec)
            request['images'] = marked_records
        pair_review = wire_review is not None and route is not None and route['route'] == PAIR_ROUTE
        transistor_review = transistor is not None and route is not None and route['route'] == 'to92_lead_contact'
        housing_review = transistor is not None and route is not None and route['route'] == 'to92_housing'
        if stage == 'review' and route_scoped_prompts:
            request['prompt'] = build_route_prompt(
                prompts['review'], route, action,
                continuity_prompt=REVIEW_PROMPT if continuity is not None else '',
                pair_prompt=PAIR_PROMPT if pair_review else '',
                infer_package_contacts=infer_package_contacts,
                infer_to92_groups=infer_to92_groups,
                candidate_choices=delivered_choices,
                require_choice_lead=require_choice_lead,
            )
            if wire_review is not None and pair_review:
                request['retained_wire_ends'] = wire_review.context(route)
            if review is not None:
                request.update(component_route=route, package_geometry=hints,
                               verified_contacts=state.verified_contacts)
            if transistor_review:
                request['to92_pose'] = route['to92_pose']
            slim_review_request(request, route, delivered_choices)
        else:
            if verify_jumpers:
                request['prompt'] += ('\nFor a board-to-board jumper you can identify, include a body_sources record with '
                                      'object_id, image_id, rect_display, and body_points_display. Supply two to five '
                                      'distinct image points on the same visible insulation inside that rectangle. '
                                      'Use the delivered image coordinates and omit an uncertain view or wire.')
            if continuity is not None:
                if stage == 'opening':
                    if lightweight_opening:
                        request['prompt'] = OPENING_PROMPT_LITE
                        request['lightweight_opening'] = True
                    elif compact_opening_boxes:
                        request['prompt'] = OPENING_PROMPT_COMPACT
                        request['compact_opening_boxes'] = True
                    else:
                        request['prompt'] = OPENING_PROMPT
                else:
                    request['prompt'] += REVIEW_PROMPT
            if stage == 'opening' and not cv_as_proposals_only and (
                    discover_bodies or verify_jumpers or verify_disc_contacts or verify_passive_leads):
                request['prompt'] += (
                    '\nCalibrated visual-geometry tools assist exact hole snapping and multi-view contact alignment. '
                    'Focus on accurate component categories, visible/approximate holes, DIP8/trimmer landmarks, and '
                    'compact body_sources boxes (rect_display) without stressing over sub-pixel lead precision.'
                )
            if stage == 'opening' and opening_wire_contacts:
                request['prompt'] += OPENING_WIRE_PROMPT
            if wire_review is not None:
                request['prompt'] += PAIR_PROMPT
                if pair_review:
                    request['retained_wire_ends'] = wire_review.context(route)
                    request['prompt'] += '\n' + action['question']
            if review is not None and stage == 'review':
                request.update(component_route=route, package_geometry=hints,
                               verified_contacts=state.verified_contacts)
                if not (infer_package_contacts and route['route'] == 'package_geometry'):
                    request['prompt'] += ('\nUse the component route to focus this review. A supported package fit gives pose and pin order. '
                                          'A package projection does not establish contact. Leave conflicting placement unresolved. '
                                          'For a lead, connect the same object to its actual entry across the included views. '
                                          'Use the delivered observation ID and insertion pixel in the evidence record for each changed contact. '
                                          'For DIP8 use replace_object with an empty pins array and chip_pose. Key each changed contact evidence '
                                          'by its nominal physical site from chip_pose.contacts in the observation pin field.')
            if infer_package_contacts:
                request['prompt'] += ('\nFor a rigid DIP8 or blue three-pin trimmer, report its full housing in each visible view. '
                                      'For DIP8 orientation, report evidence.package_landmarks entries with object_id, image_id, '
                                      'kind "notch" or "pin_1_mark", and point_display. For a visibly raised or tilted package, '
                                      'report evidence.package_seating with object_id, image_id and status "raised" or "tilted". '
                                      'The calibrated program infers the standard footprint from a seated package. '
                                      'Do not guess or search for buried individual pins during package review.')
            if transistor_review:
                request['to92_pose'] = route['to92_pose']
                request['prompt'] += ('\nFor this transistor, use the geometry labels E (emitter), B (base) and C (collector) by the housing. '
                                      'Give a fresh body_sources mark for the transistor. For each set_contact, include exactly one '
                                      'supported observation with object_id, pin, image_id, lead_px and entry_px. In the same '
                                      'oblique image, give lead_px near the labeled lead root and entry_px on the actual metal '
                                      'seating point. Omit any edit for which the same lead cannot be traced to a visibly occupied hole.')
            if infer_to92_groups and (transistor_review or housing_review or (iterative_review and stage == 'opening')):
                request['prompt'] += ('\nIf only a distal part of a leg is visible, preserve its visible evidence separately. In '
                                      'evidence.to92_segments give object_id, pin, image_id, root_px on its own visible metal '
                                      'beside the package, and tail_px with two points on the lowest continuous segment, '
                                      'ordered toward the board. Omit any point whose visibility or ownership is uncertain.')
        if delivered_choices:
            row['candidate_choices_offered'] = [
                {k: item[k] for k in ('choice_id', 'object_id', 'role', 'hole_id', 'image_id')}
                for item in delivered_choices]
        row['images_delivered'] = len(request['images'])
        row['crop_images_delivered'] = sum(
            1 for item in deliveries if item.frame['observation'] not in original_ids)
        save(turn / 'request.json', request)
        reply = provider.complete(request)
        calls += int(reply.dispatched)
        network_requests += int(getattr(reply, 'network_request', False))
        crops += int(stage == 'review' and reply.delivered)
        if reply.dispatched:
            total_delivered_images += row['images_delivered']
            total_crop_images += row['crop_images_delivered']
            if row['crop_images_delivered'] > 1:
                paired_crops_delivered += 1
        row.update(dispatched=reply.dispatched, delivered=reply.delivered,
                   original_usage=reply.receipt or {}, crops_after=crops)
        if review is not None and stage == 'review' and reply.delivered:
            review.history.append(action)
        if reply.raw is None:
            status, reason = 'stopped_provider', reply.error
            break
        record = turn / 'raw_reply.json'
        with record.open('xb') as stream:
            stream.write(reply.raw)
        row['response_sha256'] = sha256(record)
        state.delivered(deliveries)
        value = None
        try:
            value = strip_internal_evidence_fields(decode_model_reply(reply.raw))
            raw_ev = value.get('evidence')
            if stage == 'review' and 'evidence' in value and raw_ev is not None and not isinstance(raw_ev, dict):
                raise ValueError('evidence must be a JSON object')
            if (stage == 'review' and isinstance(raw_ev, dict) and 'observations' in raw_ev
                    and raw_ev['observations'] is not None and not isinstance(raw_ev['observations'], list)):
                raise ValueError('evidence.observations must be an array')
            if stage == 'opening':
                opening_norm = normalize_unambiguous_opening_fields(value)
                if opening_norm:
                    row['opening_field_normalizations'] = opening_norm
            elif stage == 'review':
                single_target = (route.get('action') or {}).get('object_id') if isinstance(route, dict) else None
                review_norm = normalize_unambiguous_review_fields(value, single_target=single_target)
                if review_norm:
                    row['review_field_normalizations'] = review_norm
            if normalize_reply is not None:
                row['reply_encoding_normalizations'] = normalize_reply(value, stage)
            frames = {item.frame['observation']: item.frame for item in deliveries}
            if stage == 'review' and visual_candidate_marks and delivered_choices:
                value, choice_audit = resolve_choice_observations_audited(
                    value, delivered_choices, frames, state, require_lead=require_choice_lead)
                if choice_audit:
                    row['choice_resolution_audit'] = choice_audit
            current_images = set(frames)
            identity_claims = value.get('body_sources', [])
            if continuity is not None and isinstance(identity_claims, list):
                identity_claims = [claim for claim in identity_claims if isinstance(claim, dict)
                                   and isinstance(claim.get('image_id'), str) and claim['image_id'] in current_images]
            if stage == 'opening':
                opening = state.open(without_wire_holes(value) if opening_wire_contacts else value)
                if review is not None:
                    row['opening'] = opening
                    row['opening_body_evidence'] = review.note_opening_sources(
                        value, **({'delivered_ids': current_images} if continuity or infer_package_contacts else {}))
                if opening_wire_contacts:
                    row['opening_wire_contacts'] = commit_wire_contacts(
                        state, value.get('opening_wire_contacts'), current_images)
            elif review is not None and route.get('route') == 'resistor_identity':
                row['identity_body_sources'] = review.note_body_identity(identity_claims, action)
                row['identity_contact_edits_ignored'] = len(value['edits']) if isinstance(value.get('edits'), list) else 0
            elif review is not None and route.get('route') == 'jumper_identity':
                row['identity_body_sources'] = review.note_jumper_identity(identity_claims, route)
                row['identity_contact_edits_ignored'] = len(value['edits']) if isinstance(value.get('edits'), list) else 0
            elif continuity is not None and (route.get('route') == 'object_identity' or housing_review):
                row['continuity'] = continuity.register_target(value, route, deliveries)
            elif pair_review:
                row['pair_contact_edits_ignored'] = len(value['edits']) if isinstance(value.get('edits'), list) else 0
            else:
                targeted = review is not None and route.get('route') in {'resistor_opposite_terminal', 'resistor_named_contacts'}
                evidence = (value.get('evidence') or {}) if require_entry_evidence or targeted else None
                edits = value['edits']
                if transistor_review:
                    edits, row['continuity'] = transistor.review_edits(
                        value, route, deliveries, continuity, allow_group_candidates=allow_group_candidates)
                    evidence = value.get('evidence') or {}
                elif continuity is not None:
                    edits, row['continuity'] = continuity.review_edits(
                        value, route, deliveries, allow_group_candidates=allow_group_candidates,
                        require_lead=require_choice_lead)
                    evidence = value.get('evidence') or {}
                elif targeted:
                    allowed_pos = {'hole', 'pixel', 'hole_candidates'} if allow_group_candidates else {'hole', 'pixel'}
                    edits = [edit for edit in edits if isinstance(edit, dict) and edit.get('op') == 'set_contact'
                             and edit.get('object_id') == action['object_id'] and edit.get('label') in route['target_roles']
                             and (edit.get('position') or {}).get('type') in allowed_pos]
                    row['out_of_scope_contact_edits_ignored'] = len(value['edits']) - len(edits)
                dispute = iterative_review and route.get('waiting_contact')
                if dispute:
                    reconciliation = continuity.reconcile_occupied_wire(edits, evidence, current_images, route)
                    row['occupied_contact_resolution'] = reconciliation or {'status':'no_confirmed_claimant_update'}
                    row['revisions'] = row['occupied_contact_resolution'].get('receipts', [])
                else:
                    row['revisions'] = state.revise(edits, evidence=evidence,
                                                    evidence_image_ids=current_images,
                                                    require_atomic=transistor_review
                                                    and 'displaced_outer_contact' in row['continuity'],
                                                    allow_group_candidates=allow_group_candidates,
                                                    allow_hole_projection=allow_hole_projection)
                    if iterative_review and row.get('continuity', {}).get('status') == 'marked_object_confirmed':
                        continuity.defer_occupied_contacts(edits, row['revisions'], evidence, current_images)
                if transistor_review:
                    transistor.register_contacts(route['target'], edits, row['revisions'])
                if continuity is None:
                    state.note_sources(value.get('body_sources', []))
        except INPUT_ERRORS as error:
            row['update_error'] = str(error)
            if stage == 'opening':
                status, reason = 'invalid_submission', str(error)
                break
        row['version'] = state.version
        proposal = value.get('next_observation') if isinstance(value, dict) else None
        if review is not None:
            try:
                if infer_package_contacts and isinstance(value, dict):
                    raw_target = action.get('object_id') if action else None
                    pkg_confirmed = (
                        stage == 'review'
                        and isinstance(route, dict)
                        and route.get('route') == 'package_geometry'
                        and row.get('continuity', {}).get('status') in {'marked_object_confirmed', 'registered_body_marks'}
                    )
                    pkg_target = raw_target if (stage == 'opening' or pkg_confirmed) else None
                    if pkg_confirmed and raw_target and isinstance(identity_claims, list):
                        state.note_sources([claim for claim in identity_claims if claim.get('object_id') == raw_target],
                                           delivered_ids=current_images)
                    if stage == 'opening' or pkg_target is not None:
                        row['package_writeback'] = review.resolve_packages(
                            value, current_images, target=pkg_target,
                            opening=stage == 'opening', use_notch_rgb=verify_dip8_notch_rgb)
                support, audit = review.verify()
                hints = review.package_hints()
                row.update(version=state.version, contact_verification=audit, package_geometry=hints)
                evidence = value.get('evidence') if isinstance(value, dict) and isinstance(value.get('evidence'), dict) else None
                if continuity is not None and stage == 'review':
                    evidence = continuity.remember_terminal_observations(value, row, route, deliveries)
                if continuity is not None:
                    continuity.note_jumper_matches(audit.get('jumper_verification', {}).get('matches', {}), review.jumper_geometry)
                    continuity.note_package_housing(hints, review.trimmer)
                    continuity.ground_wire_marks()
                    if transfer_black_body:
                        continuity.transfer_black_wire_marks()
                    if verify_split_seats:
                        row['split_jacket_seats'] = review.verify_split_jumper_seats(
                            continuity.wire_marks, continuity.wire_claim_checks,
                            allow_occluded_ends=recover_occluded_seats, propose_only=cv_as_proposals_only)
                        row['version'] = state.version
                    if verify_to92_contacts:
                        row['to92_outer_contacts'] = review.verify_to92_contacts(prefer_top_anchor=verify_to92_base)
                        row['version'] = state.version
                    if verify_to92_base:
                        row['to92_base_contact'] = review.verify_to92_base()
                        row['version'] = state.version
                    if verify_disc_contacts:
                        row['disc_contacts'] = review.verify_disc_contacts(propose_only=cv_as_proposals_only)
                        row['version'] = state.version
                    if stage == 'opening' and verify_wire_pairing:
                        bundle = wire_pairing_evidence if wire_pairing_evidence is not None else value.get('wire_pairing')
                        row['wire_pairing'] = apply_opening_wire_pairing(
                            state, bundle, originals,
                            refine_precision=refine_archived_wire_precision and wire_pairing_evidence is not None)
                        row['version'] = state.version
                opening_measurement_only = stage == 'opening' and max_calls == 1 and (
                    to92_opening_entry_observations or infer_to92_groups)
                fitted = None
                if iterative_review:
                    if continuity.pending_contact_conflicts:
                        row['pending_contact_conflicts'] = continuity.revisit_occupied_contacts()
                    if wire_review is not None and isinstance(value, dict):
                        row['retained_wire_ends'] = wire_review.remember(evidence, deliveries, route)
                    if stage == 'opening' and verify_crossing_jumper_identity:
                        row['crossing_jumper_identity'] = continuity.register_crossing_jumper_identity()
                    if stage == 'opening' and (spatial_red_jumpers or occluded_jumpers):
                        accepted_cores = {} if occluded_jumpers else None
                        if spatial_red_jumpers:
                            from .spatial_jumpers import verify_spatial_red_jumpers
                            row['spatial_red_jumpers'] = verify_spatial_red_jumpers(
                                state, originals, review.router.planner, accepted_cores=accepted_cores,
                                propose_only=cv_as_proposals_only)
                        if occluded_jumpers:
                            from .occluded_jumpers import verify_occluded_jumpers
                            row['occluded_jumpers'] = verify_occluded_jumpers(
                                state, originals, review.router.planner, accepted_cores,
                                include_neutral=neutral_jumpers, propose_only=cv_as_proposals_only)
                    if transistor is not None:
                        fitted = transistor.fit_poses()
                        if stage == 'opening' and to92_opening_entry_observations:
                            row['to92_opening_entries'] = transistor.opening_entries(
                                value, deliveries, continuity, target=to92_opening_target)
                        if infer_to92_groups and (stage == 'opening' or transistor_review or housing_review):
                            scope = request['component_route'] if transistor_review or housing_review else {}
                            row['to92_group_inference'] = transistor.group_entries(
                                evidence, deliveries,
                                target=scope.get('target', to92_opening_target),
                                retain_segments=True, propose_only=cv_as_proposals_only,
                                **({'roles':scope['target_roles']} if scope else {}))
                    if stage == 'opening' and verify_passive_leads:
                        from .passive_leads import verify_passive_leads as measure_passive_leads
                        row['passive_leads'] = measure_passive_leads(
                            state, originals, review.router.planner, propose_only=cv_as_proposals_only)
                    if stage == 'opening' and verify_scope_probe_contacts:
                        from .scope_probe import verify_scope_probes
                        row['scope_probe_contacts'] = verify_scope_probes(
                            state, originals, review.router.planner, propose_only=cv_as_proposals_only)
                    row['version'] = state.version
                if transistor is not None and not iterative_review:
                    fitted = transistor.fit_poses()
                    if stage == 'opening' and to92_opening_entry_observations:
                        row['to92_opening_entries'] = transistor.opening_entries(
                            value, deliveries, continuity, target=to92_opening_target)
                        row['version'] = state.version
                    if infer_to92_groups and (stage == 'opening' or transistor_review):
                        scope = request['component_route'] if transistor_review else {}
                        role_scope = {'roles':scope['target_roles']} if transistor_review else {}
                        target = scope.get('target') if transistor_review else to92_opening_target
                        row['to92_group_inference'] = transistor.group_entries(
                            evidence, deliveries, target=target,
                            propose_only=cv_as_proposals_only, **role_scope)
                        row['version'] = state.version
                if transistor is not None:
                    row['to92_pose'] = transistor.poses.copy()
                if cv_as_proposals_only:
                    _collect_proposals(review, state, row)
                route = None
                if not opening_measurement_only:
                    route, menu = plan_observation(
                        review, hints, support, proposal if isinstance(proposal, dict) else None, evidence,
                        continuity=continuity, transistor=transistor, fitted=fitted, wire_review=wire_review,
                        seek_unresolved=seek_unresolved_contacts, iterative=iterative_review, fallback=strategy.next(crops),
                        fixed_review_view=fixed_review_view)
                    row['observation_menu'] = menu
                action = route['action'] if route is not None else None
                row['next_component_route'] = route
                if continuity is not None:
                    if stage == 'opening' and verify_crossing_jumper_identity and not iterative_review:
                        row['crossing_jumper_identity'] = continuity.register_crossing_jumper_identity()
                    continuity.record(turn, row)
                    if stage == 'opening':
                        row['opening_object_views'] = continuity.decorate(originals, None, 'opening_marked', all_objects=True)
            except INPUT_ERRORS as error:
                row['review_error'] = str(error)
                status, reason = 'stopped_review_error', str(error)
                break
        else:
            action = strategy.next(crops, proposal)
        if action is None:
            break
        if crops >= max_crops or calls >= max_calls or index == max_calls:
            status, reason = 'stopped_budget', 'observation_or_request_budget_exhausted'
            break
        try:
            if fixed_review_view is not None:
                action = fixed_view_action(action, fixed_review_view, review.router.planner)
                route = {**route, 'action': action}
            planned_candidate_holes = None
            if review is not None and 'observation_menu' in row:
                row['observation_menu']['scheduled_view'] = action['view']
                row['observation_menu']['scheduled_rect'] = action['rect']
                sel = row['observation_menu'].get('selected_index')
                if sel is not None:
                    planned_candidate_holes = row['observation_menu']['candidates'][sel].get('candidate_holes')
            if not planned_candidate_holes and isinstance(route, dict):
                planned_candidate_holes = route.get('candidate_holes')
            scale = (1 if continuity is not None and route.get('route') == 'object_identity'
                     and route.get('reason') != 'cross_view_body_swap' else 2)
            crop = images.render(f'obs_{next_obs:02d}', action['view'], action['rect'], scale)
            next_obs += 1
            deliveries = [*originals, crop]
            if (paired_local_views and fixed_review_view is None and review is not None
                    and route is not None and (route.get('route') != 'object_identity'
                                               or route.get('reason') == 'cross_view_body_swap')):
                pair_spec = complementary_crop_spec(
                    route, state, _crop_box_fn(review, state),
                    transistor=transistor, candidate_holes=planned_candidate_holes)
                if pair_spec is not None:
                    pair_crop = images.render(f'obs_{next_obs:02d}', pair_spec['view'], pair_spec['rect'], scale)
                    next_obs += 1
                    deliveries.append(pair_crop)
                    if 'observation_menu' in row:
                        row['observation_menu']['paired_view'] = pair_spec['view']
                        row['observation_menu']['paired_rect'] = pair_spec['rect']
            active_choices = (
                build_candidate_choices(route, state, planned_candidate_holes)
                if visual_candidate_marks and route is not None
                and route.get('route') not in {
                    'object_identity', 'jumper_identity', 'resistor_identity',
                    'to92_housing', 'package_geometry', 'resolve_wire_pair'}
                else []
            )
            if active_choices and isinstance(row.get('next_component_route'), dict):
                row['next_component_route']['candidate_choices'] = active_choices
        except INPUT_ERRORS as error:
            status, reason = 'stopped_observation', str(error)
            break

    raw = state.current
    if continuity is not None:
        continuity.finish()
    processed = raw
    electrical = None
    overlay = None
    trimmer = {'status': 'no_submission'}
    if raw is not None:
        if review is not None:
            processed, trimmer = review.finish()
        else:
            processed, trimmer = complete_trimmer(raw, estimate(public), images.board, state.sources)
        electrical = compile_report(processed, images)
        save(output / 'prediction.json', processed)
        if export_physical_jumpers:
            overlay = review.physical_jumper_overlay(processed)
            save(output / 'physical_jumper_overlay.json', overlay)
    save(output / 'timeline.json', rows)
    result = {'status': status, 'reason': reason, 'version': None if raw is None else state.version,
              'raw': raw, 'processed': processed, 'trimmer': trimmer, 'electrical': electrical,
              **({'physical_jumper_overlay': overlay} if overlay is not None else {}),
              'recorded_dispatches': calls, 'delivered_crops': crops, 'network_requests': network_requests,
              'delivered_images': total_delivered_images, 'delivered_crop_images': total_crop_images,
              'paired_crops_delivered': paired_crops_delivered}
    save(output / 'RESULT.json', result)
    return result
