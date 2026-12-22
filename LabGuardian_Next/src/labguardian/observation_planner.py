"""Collect observations after writeback and choose one from the whole-board menu."""

from math import dist, hypot

from .chip_pose import footprint_choices, templates
from .electrical import LEGACY_DIP8
from .observation_impact import ConnectionImpact
from .strategy import fixed_view_action


def _delivered_action_key(action):
    return (
        action.get('object_id'),
        action.get('view'),
        tuple(action.get('rect') or ()),
        tuple(action.get('seek_roles') or ()),
        action.get('question'),
        action.get('body_id'),
        action.get('track_id'),
        tuple(action.get('wire_end_ids') or ()),
    )


IDENTITY_ROUTES = {'object_identity', 'jumper_identity', 'resistor_identity', 'resolve_wire_pair', 'to92_housing'}
PACKAGE_PLACEMENT = {'marked_end', 'package_footprint', 'screw_and_footprint'}
NON_PIN_ROLES = {'orientation', 'footprint', 'seating'}
CAMERA_PREFERENCE = {'v05': 3, 'v04': 2, 'v01': 1}


def _targets(route):
    action = route['action']
    ident = route.get('target') or action.get('object_id')
    return [ident] if ident else route.get('inventory_candidates', [])


def _package_blocked(route, hint, roles):
    purpose = route.get('package_purpose')
    if purpose in PACKAGE_PLACEMENT:
        return False
    view_hint = hint.get('by_view', {}).get(route['action']['view'], {})
    visible = view_hint.get('visible_roles')
    if visible is not None and purpose == 'contact_seating':
        return not set(roles).intersection(visible)
    if purpose == 'package_seating' and hint.get('seating', {}).get('status') == 'seated_geometry_supported':
        return True
    visibility = hint.get('nominal_contacts_with_unblocked_underside_ray')
    unresolved = set(hint.get('unresolved_roles', ()))
    # Whole-package seating can establish a footprint even with every individual mouth hidden.
    return purpose != 'package_seating' and visibility is not None and not any(
        unresolved.intersection(visible_roles) for visible_roles in visibility.values())


def _visibility(route):
    score = route.get('score_components', {})
    view = route['action']['view']
    if (score.get('observed_entry_in_view') or view in route.get('observed_entry_views', ())
            or route.get('visible_verified_ends', 0) >= 2):
        return 3
    if (score.get('same_lead_view_pair') or score.get('native_package_landmarks')
            or score.get('marked_end_detail_pixels') or score.get('measured_package')
            or score.get('anchored_other_views') or score.get('role_marks_in_view')
            or route.get('body_marks_in_view', 0) or route.get('visible_verified_ends', 0)
            or route.get('waiting_contact')
            or route['route'] in {'resistor_opposite_terminal', 'resistor_named_contacts', 'to92_lead_contact'}
            or route.get('reason') == 'check_ends_after_registering_the_same_wire_in_two_views'):
        return 2
    return 0 if route['route'] == 'shared_fallback' or route.get('reason') == 'opening_object_has_no_location' else 1


def _view_quality(route, evidence, proposal):
    """Preserve device-specific visual clarity and landmark quality across views."""
    action = route['action']
    view = action['view']
    rect = action.get('rect') or [0, 0, 0, 0]
    area = max(0, (rect[2] - rect[0]) * (rect[3] - rect[1]))
    closeness = float(evidence.get('proposal_closeness', 0.))
    if not closeness and isinstance(proposal, dict) and proposal.get('view') == view:
        p_rect = proposal.get('rect')
        if isinstance(p_rect, list) and len(p_rect) == 4 and area > 0:
            iw = max(0, min(rect[2], p_rect[2]) - max(rect[0], p_rect[0]))
            ih = max(0, min(rect[3], p_rect[3]) - max(rect[1], p_rect[1]))
            closeness = (iw * ih) / area
    proposal_match = (isinstance(proposal, dict) and proposal.get('view') == view
                      and (proposal.get('object_id') in (None, *_targets(route)) or closeness >= .25))
    landmarks = evidence.get('native_package_landmarks') or ()
    return (
        not evidence.get('previously_unclear', False),
        -int(evidence.get('prior_unclear_roles_in_view', 0)),
        bool(evidence.get('inverted_outer_roles', False)),
        bool(evidence.get('continue_partial_device', False)),
        bool(evidence.get('terminal_jacket_in_view', False)),
        bool(evidence.get('complementary_roles')),
        bool(evidence.get('distal_fragment_in_crop', False)),
        bool(evidence.get('complementary_mouth_view', False)),
        round(float(evidence.get('marked_end_frontality', 0.)), 4),
        round(float(evidence.get('marked_end_detail_pixels', 0.)), 2),
        int('screw' in landmarks),
        len(landmarks),
        bool(evidence.get('corridor_unoccluded', True)),
        int(evidence.get('metal_near_anchors', 0)),
        round(float(evidence.get('corridor_clarity', 0.)), 4),
        round(float(evidence.get('separation_ratio', 0.)), 4),
        round(float(evidence.get('flat_side_frontality', 0.)), 4),
        int(route.get('visible_verified_ends', 0)),
        round(float(evidence.get('component_tube_fraction', 0.)), 4),
        bool(evidence.get('in_entry_views', False)),
        bool(evidence.get('in_shape_views', False)),
        round(float(evidence.get('visual_strength', 0.)), 4),
        len(evidence.get('role_marks_in_view', ())),
        int(route.get('body_marks_in_view', 0)),
        bool(proposal_match),
        round(closeness, 4),
        bool(evidence.get('different_view', False)),
        bool(evidence.get('oblique_view', False)),
        -int(evidence.get('native_crop_pixels', area)),
        CAMERA_PREFERENCE.get(view, 0),
    )


def _pending_contacts(state, hints):
    contacts = {}
    recorded_by_id = {obj['id']: obj for obj in (getattr(state, 'recorded', None) or state.current)['instances']}
    for obj in state.current['instances']:
        ident = obj['id']
        recorded = recorded_by_id.get(ident, obj)
        is_chip = obj.get('category') == 'ic' or obj.get('category') in LEGACY_DIP8
        pose_contacts = (recorded.get('chip_pose') or {}).get('contacts') if is_chip else None
        for pin in obj['pins']:
            if pin.get('external') or pin.get('connection_state') == 'open':
                continue
            hole = pin.get('hole')
            alternatives = set(pin.get('hole_candidates') or ())
            groups = {state.images.board[item] for item in alternatives if item in state.images.board}
            if hole is None:
                status = 'exact_hole_unresolved' if len(groups) == 1 else 'contact_unresolved'
            elif pin['label'] in hints.get(ident, {}).get('contrary_contacts', {}):
                status = 'conflicting_contact'
            else:
                continue
            contacts[ident, pin['label']] = status
        if is_chip and isinstance(pose_contacts, dict):
            for site, assigned in pose_contacts.items():
                if assigned is None and (ident, site) not in contacts:
                    contacts[ident, site] = 'contact_unresolved'
    return contacts


def _local_board_hypotheses(state, obj, inventory_obj, occupied):
    """Propose one free hole per nearby conductive group using top/lead anchors first."""
    holes_meta = getattr(state.images, 'holes', None)
    projected = getattr(state.images, 'projected', None)
    if not holes_meta or not projected:
        return []
    board = state.images.board
    centers = {row['hole_id']: row['center'] for row in holes_meta}
    active_groups = {board[pin['hole']] for item in state.current['instances']
                     for pin in item['pins'] if pin.get('hole') in board}
    anchor_worlds = []
    for pin in obj.get('pins', ()):
        if pin.get('hole') in centers:
            anchor_worlds.append(centers[pin['hole']])
    if not anchor_worlds and inventory_obj:
        views = getattr(state.images, 'views', None)
        top_view = (max(views, key=lambda v: views[v]['camera']['worldFromCamera'][13])
                    if isinstance(views, dict) and views else None)
        sources = list(inventory_obj.get('sources', ()))
        lead_samples = [
            (source.get('view_id'), xy)
            for source in sources
            for xy in source.get('lead_points_native', {}).values()
        ]
        if lead_samples:
            chosen_samples = lead_samples
        else:
            top_sources = [s for s in sources if s.get('view_id') == top_view] if top_view else []
            body_sources = top_sources or sources
            chosen_samples = []
            for source in body_sources:
                view = source.get('view_id')
                pts = list(source.get('body_points_native') or ())
                if not pts and source.get('rect_native'):
                    x0, y0, x1, y1 = source['rect_native']
                    pts = [[(x0 + x1) / 2, (y0 + y1) / 2]]
                for xy in pts[:3]:
                    chosen_samples.append((view, xy))
        sample_worlds = []
        for view, xy in chosen_samples:
            if view not in projected or not projected[view]:
                continue
            nearest = min(projected[view], key=lambda row: dist(xy, row['xy']))
            if nearest['hole_id'] in centers:
                sample_worlds.append(centers[nearest['hole_id']])
        if sample_worlds:
            if obj.get('category') not in {'wire', 'scope_probe'} and len(sample_worlds) > 1:
                anchor_worlds.append({
                    'x': sum(pt['x'] for pt in sample_worlds) / len(sample_worlds),
                    'z': sum(pt['z'] for pt in sample_worlds) / len(sample_worlds),
                })
            else:
                anchor_worlds.extend(sample_worlds)
    if not anchor_worlds:
        return []
    reach = 11.0 if obj.get('category') in {'wire', 'scope_probe'} else 7.2
    chosen_by_group = {}
    for hole_id, center in centers.items():
        if hole_id in occupied or hole_id not in board:
            continue
        gap = min(hypot(center['x'] - ref['x'], center['z'] - ref['z']) for ref in anchor_worlds)
        if gap > reach:
            continue
        group = board[hole_id]
        # Rank strictly by physical proximity first so local holes under the device are not crowded out.
        key = (round(gap, 2), group not in active_groups, hole_id)
        if group not in chosen_by_group or key < chosen_by_group[group][0]:
            chosen_by_group[group] = (key, hole_id)
    ranked = sorted(chosen_by_group.values(), key=lambda item: item[0])
    return [hole_id for _, hole_id in ranked[:10]]


def _package_impact(state, impact, ident, hint):
    if hint.get('holes'):
        return impact.for_assignments(ident, [hint['holes']])['affected_named_pair_count']
    sites = hint.get('nominal_sites') or ()
    holes_meta = getattr(state.images, 'holes', None)
    if sites and holes_meta:
        centers = {row['hole_id']: row['center'] for row in holes_meta}
        _, choices, _ = footprint_choices(dict.fromkeys(sites), templates(holes_meta), centers)
        if choices:
            return impact.for_assignments(ident, choices)['affected_named_pair_count']
    return 0


def choose_observation(state, routes, hints, inventory, history, *, prioritize_named_connections,
                       proposal=None, proposed_holes=None, fixed_review_view=None, fixed_planner=None):
    """Rank view actions from any producer. Keep the audit out of the dispatched route."""
    objects_by_id = {obj['id']: obj for obj in state.current['instances']}
    pins = {obj['id']: {pin['label']: pin for pin in obj['pins']} for obj in state.current['instances']}
    inventory_by_id = {obj['object_id']: obj for obj in inventory}
    proposed_holes = proposed_holes or {}
    occupied = {pin['hole'] for obj in state.current['instances'] for pin in obj['pins'] if pin.get('hole')}
    pending = _pending_contacts(state, hints)
    pending_targets = {ident for ident, _ in pending}
    impact = (ConnectionImpact(state.current, state.images, include_group_contacts=True)
              if prioritize_named_connections else None)
    missing_identity = {obj['object_id'] for obj in inventory
                        if not [s for s in obj['sources']
                                if not s.get('ungrounded') and s.get('kind') != 'public_external_identity']
                        and any(not pin['external'] and pin['state'] != 'open' for pin in obj['roles'])}
    history_keys = {_delivered_action_key(prev) for prev in history if isinstance(prev, dict)}
    candidates, seen = [], set()
    for route in routes:
        if route is None:
            continue
        action = route['action']
        view, rect = action['view'], action['rect']
        targets, roles = _targets(route), list(route.get('target_roles', ()))
        kind = route['route']
        key = (kind, tuple(targets), tuple(roles), view, tuple(rect), action.get('track_id'),
               action.get('body_id'), tuple(action.get('wire_end_ids', ())))
        if key in seen:
            continue
        seen.add(key)
        evidence = route.get('score_components', {})
        identity = kind in IDENTITY_ROUTES
        ungrounded_targets = len(set(targets) & missing_identity)
        has_pending_target = not targets or bool(set(targets) & pending_targets)
        is_swap = route.get('reason') == 'cross_view_body_swap'
        identity_blocking = identity and (
            kind != 'object_identity'
            or is_swap
            or ((bool(ungrounded_targets) or bool(route.get('withheld_marker_ids'))) and has_pending_target)
        )
        targeted = {(ident, role) for ident in targets for role in roles if role not in NON_PIN_ROLES}
        resolving_package_pose = kind == 'package_geometry' and bool(set(roles) & NON_PIN_ROLES)
        if resolving_package_pose:
            targeted.update((ident, role) for ident in targets for role in hints.get(ident, {}).get('unresolved_roles', ()))
        unresolved = {item for item in targeted if pending.get(item) in {'contact_unresolved', 'conflicting_contact'}}
        precision_only = evidence.get('topology_relevance') == 'precision_only' or (
            bool(targeted) and all(pending.get(item) == 'exact_hole_unresolved' for item in targeted))
        alternatives = {}
        pair_count = None
        route_candidate_holes = {role: set(holes) for role, holes in (route.get('candidate_holes') or {}).items()}
        if len(targets) == 1 and targets[0] in proposed_holes:
            for role, holes in proposed_holes[targets[0]].items():
                route_candidate_holes.setdefault(role, set()).update(holes)
        if len(targets) == 1 and not identity:
            ident, = targets
            if kind == 'package_geometry' and resolving_package_pose:
                if impact is not None:
                    pair_count = _package_impact(state, impact, ident, hints.get(ident, {}))
            else:
                fallback_holes = None
                for _, role in sorted(targeted):
                    holes = set(route_candidate_holes.get(role, ()))
                    holes.update(pins.get(ident, {}).get(role, {}).get('hole_candidates') or ())
                    if hole := hints.get(ident, {}).get('holes', {}).get(role):
                        holes.add(hole)
                    if not holes and (ident, role) in unresolved and ident in objects_by_id:
                        if fallback_holes is None:
                            fallback_holes = _local_board_hypotheses(
                                state, objects_by_id[ident], inventory_by_id.get(ident), occupied)
                        holes.update(fallback_holes)
                    if holes:
                        alternatives[role] = sorted(holes)
                if impact is not None:
                    pair_count = impact.summarize(ident, alternatives)['affected_named_pair_count']
        else:
            alternatives = {role: sorted(holes) for role, holes in route_candidate_holes.items() if holes}
        delivered_action = action
        fixed_unavailable = False
        if fixed_review_view is not None and fixed_planner is not None:
            try:
                delivered_action = fixed_view_action(action, fixed_review_view, fixed_planner)
            except ValueError:
                fixed_unavailable = True
        withheld = route.get('planning_withheld_reason')
        if kind == 'package_geometry' and targets and _package_blocked(route, hints.get(targets[0], {}), roles):
            withheld = 'package_target_not_visible'
        elif fixed_unavailable:
            withheld = 'fixed_camera_crop_unavailable'
        elif not withheld and route['requires_shared_fallback']:
            withheld = 'target_has_no_supported_local_region'
        elif not withheld and (
            action in history
            or delivered_action in history
            or _delivered_action_key(delivered_action) in history_keys
        ):
            withheld = 'same_question_and_crop_already_delivered'
        elif (not withheld and kind == 'object_identity' and targets
              and not (set(targets) & pending_targets)
              and route.get('reason') == 'dark_body_mark_near_hole_mouth'):
            withheld = 'object_contacts_already_settled'
        tier = _visibility(route)
        electrical_conflict = evidence.get('topology_relevance') == 'different_group'
        contested = bool(route.get('waiting_contact') or route.get('contested_holder') or action.get('contested_hole'))
        route_blocking = bool(unresolved or identity_blocking or contested
                              or resolving_package_pose or electrical_conflict)
        impact_priority = (pair_count or 0) if prioritize_named_connections else 0
        view_rank = _view_quality(route, evidence, proposal)
        rank = (
            kind != 'shared_fallback',
            not precision_only or bool(pair_count),
            tier > 0,
            route_blocking and tier >= 2,
            bool(contested) and tier >= 2,
            impact_priority > 0 if (prioritize_named_connections and route_blocking and tier >= 2) else False,
            impact_priority if (prioritize_named_connections and route_blocking and tier >= 2) else 0,
            tier,
            bool(contested),
            route_blocking,
            impact_priority,
            ungrounded_targets,
            len(unresolved),
            len(targeted),
            *view_rank,
        )
        candidates.append((rank, route, {
            'object_ids': targets, 'route': kind, 'target_roles': roles, 'view': view, 'rect': rect,
            **({'delivered_view': delivered_action['view'], 'delivered_rect': delivered_action['rect']}
               if fixed_review_view is not None and not fixed_unavailable else {}),
            'reason': route.get('reason'), 'visibility_tier': tier, 'identity_blocking': identity_blocking,
            'unresolved_roles': sorted(role for _, role in unresolved), 'estimated_named_pair_changes': pair_count,
            'candidate_holes': alternatives,
            'ranking': list(rank), 'withheld': withheld,
            **{key: action[key] for key in ('wire_end_ids', 'body_id', 'track_id') if key in action},
        }))

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    selected = next((i for i, (_, _, entry) in enumerate(candidates) if entry['withheld'] is None), None)
    report = {
        'pending_contacts': [{'object_id': ident, 'role': role, 'status': status}
                             for (ident, role), status in sorted(pending.items())],
        'objects_without_supported_identity': sorted(missing_identity),
        'candidates': [entry for _, _, entry in candidates],
        'selected_index': selected,
    }
    if selected is None:
        return None, report
    route = dict(candidates[selected][1])
    route.pop('body_marks_in_view', None)
    return route, report


def plan_observation(review, hints, support, proposal, evidence, *, continuity=None,
                     transistor=None, fitted=None, wire_review=None, seek_unresolved=False, iterative=False,
                     fallback=None, fixed_review_view=None):
    history, crop = review.history, review.router._crop
    inventory = continuity.inventory() if continuity is not None else []
    managed = {obj['id'] for obj in fitted[1]} if fitted is not None else set()
    routes = []
    proposed_transistors = set()
    for route in review.observation_routes(hints, support, proposal, evidence):
        ident = route['action'].get('object_id')
        if ident in managed and route['route'] == 'cross_view_contact':
            if not route['requires_shared_fallback']:
                proposed_transistors.add(ident)
            routes.append({**route, 'planning_withheld_reason': 'transistor_requires_package_specific_evidence'})
        elif continuity is not None:
            routes.extend(continuity.ground_observation_routes(route, inventory, history, crop))
        else:
            routes.append(route)
    if continuity is not None:
        routes.extend(continuity.observation_routes(inventory, history, crop, seek_unresolved=seek_unresolved))
    if transistor is not None:
        routes.extend(transistor.observation_routes(history, fitted, use_retained_segments=iterative,
                                                     proposed_targets=proposed_transistors))
    if wire_review is not None:
        routes.extend(wire_review.observation_routes(history, crop))
    if fallback is not None:
        routes.append({'action': fallback, 'route': 'shared_fallback', 'reason': 'no_supported_target_specific_region',
                       'requires_shared_fallback': False})
    trimmer_seating = (review.trimmer or {}).get('seating', {})
    recorded_seating = getattr(review, 'package_seating', {})
    planning_hints = {}
    for ident, hint in hints.items():
        seat = recorded_seating.get(ident) or (trimmer_seating if 'association_basis' in hint else {})
        planning_hints[ident] = {**hint, 'seating': seat} if seat else hint
    return choose_observation(review.state, routes, planning_hints, inventory, history,
                              prioritize_named_connections=review.prioritize_named_connections,
                              proposal=proposal, proposed_holes=getattr(review, 'proposed_candidate_holes', None),
                              fixed_review_view=fixed_review_view,
                              fixed_planner=review.router.planner if fixed_review_view is not None else None)
