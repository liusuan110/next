"""Identify TO-92 lead roots from the housing and plan visual contact review."""

from math import dist

import numpy as np

from .contact_verifier import observed_frames, readers
from .geometry import to_native
from .rulers import geometry_frame, require_content
from .state import INPUT_ERRORS, indexed_entries
from .to92_group import infer_groups
from .to92_review import _flat_face, _local_body_mask, _project, relocate_to92_silhouette


ROLES = ('emitter', 'base', 'collector')
ROUTE = 'to92_lead_contact'
HOUSING_ROUTE = 'to92_housing'
OUTER_ROLES = ('emitter', 'collector')


def _pose(top, sides, marks, plane, reader, *, planner=None, body_regions=None, use_side_silhouettes=False):
    top_view = top.metadata['view_id']
    if top_view not in marks:
        return None
    center_mark = np.mean(marks[top_view], axis=0)
    pitch = top.local_pitch(center_mark)
    offsets = np.array([[x, y] for x in (-.1, 0, .1) for y in (-.1, 0, .1)])
    shade = float(np.median(top.sample(center_mark + pitch * offsets).mean(axis=1)))
    # Board holes can touch the housing in silhouette. Isolate the shade of
    # the housing roof around the observed mark before fitting the flat edge.
    body = _local_body_mask(top, [np.array([center_mark])], pitch, housing_shade=shade)
    if body is None:
        body = _local_body_mask(top, [np.array([center_mark])], pitch)
    if body is None:
        return None
    face = _flat_face(body, top, plane, reader, pitch)
    if face is None:
        return None
    center, normal, chord, _, outward = face
    across = np.cross([0., 1., 0.], outward)
    # Observe the package height from the parallax of the same housing, using the
    # known molding height. Keep the entry holes completely out of this fit.
    witnesses, relocated = [], []
    for view, frame in sides.items():
        region = (body_regions or {}).get(view)
        if use_side_silhouettes and planner is not None and region is not None:
            candidate = relocate_to92_silhouette(top, body, frame, planner, reader)
            left, upper, right, lower = region
            if candidate is not None and left <= candidate[0] <= right and upper <= candidate[1] <= lower:
                witnesses.append((frame, np.asarray(candidate)))
                relocated.append(view)
            continue
        if view not in marks:
            continue
        samples = marks[view]
        point = np.mean(samples, axis=0)
        local_pitch = frame.local_pitch(point)
        if any(dist(point, sample) > .7 * local_pitch for sample in samples):
            region = (body_regions or {}).get(view)
            if planner is None or region is None:
                return None
            # Roof and housing wall marks need not be close to one centroid.
            # Use a unique raw-image silhouette located from the overhead fit.
            candidate = relocate_to92_silhouette(top, body, frame, planner, reader)
            left, upper, right, lower = region
            if candidate is None or dist(candidate, point) > .65 * local_pitch:
                return None
            if any(not (left <= x <= right and upper <= y <= lower) for x, y in [*samples, candidate]):
                return None
            pixels = frame.sample(np.asarray(samples))
            if (np.ptp(pixels, axis=1) > .13).any() or (pixels.mean(axis=1) > .57).any():
                return None
            point = np.asarray(candidate)
            relocated.append(view)
        witnesses.append((frame, point))
    if not witnesses:
        return None
    def height_error(gap):
        cap = reader.ray_at_height(top, center, plane + gap + 1.42)
        middle = cap - [0, .71, 0]
        return max(dist(_project(frame, middle), point) / frame.local_pitch(point)
                   for frame, point in witnesses)

    gap = min(np.linspace(.3, 2.4, 43), key=height_error)
    if height_error(gap) > .65:
        return None
    edge = reader.ray_at_height(top, chord, plane + gap + 1.42)
    # Known 2N3904 package geometry. Measure the lead origins under the body
    # relative to the flat molding face and the calibrated scale.
    origin = edge - .53 * outward - [0, 1.42, 0]
    return {'board_height': plane, 'body_gap_pitches': float(gap), 'top_view': top_view,
            'body_center_native': center.tolist(), 'flat_face_native': chord.tolist(),
            'outward_native': normal.tolist(), 'flat_face_outward_world': outward.tolist(),
            **({'relocated_housing_views': relocated} if relocated else {}),
            'root_world': {role: (origin + .50 * offset * across).tolist()
                           for role, offset in zip(ROLES, (-1, 0, 1))}}


def lead_group_hypotheses(holes, base, directions, pitch, *, limit=2):
    """Propose adjacent board-hole triplets with a reversible 2N3904 layout."""
    ordered = sorted(holes.items())
    names, coordinates = zip(*ordered)
    points = np.asarray(coordinates)[:, [0, 2]]
    base = np.asarray(base)[[0, 2]]
    local = [index for index, error in enumerate(np.linalg.norm(points - base, axis=1)) if error <= 1.65 * pitch]
    layouts = []
    for direction in directions:
        span = np.asarray(direction)[[0, 2]]
        length = np.linalg.norm(span)
        if length < .01:
            continue
        span = span * (pitch / length)
        for middle in local:
            first, last = [int(np.linalg.norm(points - (points[middle] + sign * span), axis=1).argmin())
                           for sign in (-1, 1)]
            if (len({first, middle, last}) != 3 or np.linalg.norm(points[last] - points[middle] - span) > .24 * pitch
                    or np.linalg.norm(points[first] - points[middle] + span) > .24 * pitch):
                continue
            error = np.linalg.norm(points[middle] - base)
            layouts.append((error, (names[first], names[middle], names[last])))
    ranked = list(dict.fromkeys(group for _, group in sorted(layouts)))[:limit]
    return [{'orientation': orientation, 'holes': dict(zip(ROLES, ordered_holes, strict=True))}
            for group in ranked for orientation, ordered_holes in (('along_axis', group), ('reversed', group[::-1]))]


def _view_pose(pose, frame):
    roots = {role: np.asarray(world) for role, world in pose['root_world'].items()}
    base = roots['base']
    direction = np.asarray(frame.view['camera']['worldFromCamera'][12:15]) - base
    direction[1] = 0
    face_score = float(direction @ pose['flat_face_outward_world'] / np.linalg.norm(direction))
    # Mark only the short segment by the molding. The model traces from here
    # and reports visible metal seating, which painting a root cannot establish.
    near, metal = {}, 0
    corridor_samples = []
    gap = pose['body_gap_pitches']
    lower_depths = np.linspace(min(.55, .45 * gap), max(.60, .92 * gap), 10)
    for role, root in roots.items():
        depth = np.linspace(.10, min(.65, .52 * gap), 12)
        band = np.array([_project(frame, root - [0, offset, 0]) for offset in depth])
        rgb = frame.sample(band)
        shade = rgb.mean(axis=1)
        plausible = (shade >= .48) & (np.ptp(rgb, axis=1) <= .16)
        # Front/back parallax and the housing lip can hide the exact root.
        # When visible, place the guide on the nearby segment of the shaft.
        seen = np.flatnonzero(plausible[:-1] & plausible[1:])
        near[role] = band[seen[0] + 1 if len(seen) else -1].tolist()
        metal += bool(len(seen))
        lower_band = np.array([_project(frame, root - [0, offset, 0]) for offset in lower_depths])
        if all(frame.contains(xy) for xy in lower_band):
            lower_rgb = frame.sample(lower_band)
            lower_shade = lower_rgb.mean(axis=1)
            lower_chroma = np.ptp(lower_rgb, axis=1)
            # Penalize saturated jumper wires or heavy dark bodies crossing the lower lead corridor.
            blocked = ((lower_chroma >= .24) & (lower_rgb.max(axis=1) >= .36)) | (lower_shade < .16)
            corridor_samples.append(1.0 - float(np.mean(blocked)))
    if any(not frame.contains(point) for point in near.values()):
        return None
    pitch = frame.local_pitch(near['base'])
    separation = min(dist(near['base'], near[role]) for role in ('emitter', 'collector'))
    if separation < .28 * pitch:
        return None
    corridor_clarity = round(float(np.mean(corridor_samples)) if corridor_samples else 1.0, 4)
    feet = [base + [x, pose['board_height'] - base[1], z] for x in (-2.2, 2.2) for z in (-2.2, 2.2)]
    vicinity = np.asarray([_project(frame, position) for position in feet])
    return {'proximal_native': near, 'separation_native': separation, 'pitch_native': pitch,
            'seat_search_rect_native': [*vicinity.min(axis=0).tolist(), *vicinity.max(axis=0).tolist()],
            'body_top_native': _project(frame, base + [0, 1.42, 0]).tolist(),
            'metal_near_anchors': metal, 'flat_side_frontality': face_score,
            'corridor_clarity': corridor_clarity}


def _outer_alignment(top, pose, holes):
    seats = [top.holes.get(holes[role]) for role in OUTER_ROLES]
    if any(point is None for point in seats):
        return None
    roots = [_project(top, pose['root_world'][role]) for role in OUTER_ROLES]
    seat_axis, root_axis = seats[1] - seats[0], roots[1] - roots[0]
    scale = np.linalg.norm(seat_axis) * np.linalg.norm(root_axis)
    return float((seat_axis @ root_axis) / scale) if scale else None


class To92ContactReview:
    def __init__(self, state, originals, router, part):
        self.state, self.originals, self.router, self.part = state, originals, router, part
        self.frames = {}
        self.poses = {}
        self.segment_frames = {}
        self.segment_claims = []

    def supports(self, obj):
        return obj['category'] == 'npn' and (obj.get('model_id') or self.part).upper() == self.part

    def opening_entries(self, value, deliveries, continuity, *, target=None):
        """Apply the regular direct-entry gate to explicit observations in a first read."""
        evidence = value.get('evidence') or {}
        entries = indexed_entries(evidence)
        receipts = {}
        for ident, pose in self.poses.items():
            if pose['status'] != 'roles_assigned' or (target is not None and ident != target):
                continue
            edits = [{'op':'set_contact','object_id':ident,'label':role} for role in ROLES
                     if (ident, role) in entries and (entries[ident,role] or {}).get('status') == 'supported']
            route = {'target':ident,'target_roles':ROLES,'to92_pose':pose}
            accepted, checks = self.review_edits({**value,'target_id':ident,'edits':edits},route,deliveries,continuity)
            committed = self.state.revise(accepted,evidence=evidence,evidence_image_ids={
                image.frame['observation'] for image in deliveries},require_atomic='displaced_outer_contact' in checks)
            if committed:
                self.register_contacts(ident,accepted,committed)
            receipts[ident] = {**checks,'revisions':committed}
        return receipts

    def group_entries(self, evidence, deliveries, *, target=None, roles=ROLES, retain_segments=False, propose_only=False):
        claims = evidence.get('to92_segments', []) if isinstance(evidence,dict) else []
        if not isinstance(claims,list):
            claims = []
        frames = {image.frame['observation']:image.frame for image in deliveries}
        if retain_segments:
            self.segment_frames.update(frames)
            for claim in claims[:48]:
                if (isinstance(claim, dict) and isinstance(claim.get('image_id'), str)
                        and claim['image_id'] in frames and claim.get('pin') in roles
                        and (target is None or claim.get('object_id') == target) and claim not in self.segment_claims):
                    self.segment_claims.append(claim)
            claims, frames = self.segment_claims, self.segment_frames
        receipts = {ident:infer_groups(self.state,ident,pose,frames,claims,roles,self.frames,propose_only=propose_only)
                    for ident,pose in self.poses.items() if target is None or ident==target}
        if retain_segments:
            for ident, receipt in receipts.items():
                receipt['retained_segments'] = [claim for claim in claims if claim.get('object_id') == ident]
        return receipts

    def fit_poses(self):
        state = self.state
        objects = [obj for obj in state.current['instances'] if self.supports(obj)]
        if not objects:
            return None, objects
        if not self.frames:
            kernels, _ = readers()
            reader = kernels['trace_evidence']
            self.frames = observed_frames(state.images, self.originals, reader.Frame)
        else:
            reader = readers()[0]['trace_evidence']
        top_name = self.router.planner.top
        top = next(frame for frame in self.frames.values() if frame.metadata['view_id'] == top_name)
        sides = {frame.metadata['view_id']: frame for frame in self.frames.values() if frame is not top}
        plane = float(np.median([hole['center']['y'] for hole in state.images.holes]))
        for obj in objects:
            ident = obj['id']
            marks = {}
            for source in state.sources:
                if source['object'] == ident and source.get('body_points_native'):
                    marks.setdefault(source['view_id'], []).extend(source['body_points_native'])
            pose = _pose(top, sides, marks, plane, reader)
            if pose is None:
                self.poses[ident] = {'status': 'housing_pose_unresolved'}
                continue
            views = {view: check for view, frame in sides.items() if (check := _view_pose(pose, frame))}
            self.poses[ident] = dict(pose, status='roles_assigned', part=self.part, by_view=views)
        return top, objects

    def _needs_housing(self, obj):
        verified = getattr(self.state, 'verified_contacts', {}).get(obj['id'], {})
        return any(
            not pin.get('external')
            and pin.get('connection_state') != 'open'
            and (pin.get('hole') is None or verified.get(pin['label']) != pin.get('hole'))
            for pin in obj.get('pins', ())
        )

    def observation_routes(self, history, fitted, *, use_retained_segments, proposed_targets):
        for obj in fitted[1]:
            if (use_retained_segments and self.poses[obj['id']]['status'] != 'roles_assigned'
                    and self._needs_housing(obj)):
                yield from self.housing_routes(obj['id'], history)
        for _, route in self.ranked_lead_routes(history, fitted, use_retained_segments=use_retained_segments,
                                                preferred_targets=proposed_targets):
            yield route

    def ranked_lead_routes(self, history, fitted, *, use_retained_segments, preferred_targets):
        top, objects = fitted
        state = self.state
        last_target = history[-1].get('object_id') if history else None
        options = []
        occupied = {pin['hole'] for item in state.current['instances'] for pin in item['pins'] if pin.get('hole')}
        world_holes = [(row['hole_id'], row['center']) for row in state.images.holes if row['hole_id'][0] in 'abcdefghij']
        for obj in objects:
            ident = obj['id']
            pose = self.poses[ident]
            if pose['status'] != 'roles_assigned':
                continue
            views = pose['by_view']
            pins = {pin['label']: pin for pin in obj['pins']}
            locked = state.verified_contacts.get(ident, {})
            roles = [role for role in ROLES if not pins[role].get('external')
                     and pins[role].get('connection_state') != 'open' and role not in locked
                     and (not use_retained_segments or not pins[role].get('hole_candidates'))]
            if not roles:
                continue
            missing = sum(not pins[role].get('hole') for role in roles)
            alignment = _outer_alignment(top, pose, {role: pins[role].get('hole') for role in OUTER_ROLES})
            inverted = alignment is not None and alignment < 0
            selected = ident in preferred_targets
            continue_partial = ident == last_target and bool(locked) and missing > 0
            if not (missing or inverted or selected):
                continue
            candidate_holes = {}
            for role in roles:
                rx, _, rz = pose['root_world'][role]
                own_old = pins[role].get('hole')
                local_holes = [hid for hid, center in world_holes
                               if (hid == own_old or hid not in occupied)
                               and ((center['x'] - rx) ** 2 + (center['z'] - rz) ** 2) <= 2.35 ** 2]
                if local_holes:
                    candidate_holes[role] = sorted(local_holes)
            for view, check in views.items():
                if any(action.get('object_id') == ident and action.get('view') == view
                       and set(roles) <= set(action.get('seek_roles', roles)) for action in history):
                    continue
                bounds = check['seat_search_rect_native']
                local = [check['body_top_native'], *check['proximal_native'].values(), bounds[:2], bounds[2:]]
                rect = self.router._crop(view, local)
                if rect is None:
                    continue
                clarity = check.get('corridor_clarity', 1.0)
                unoccluded = clarity >= .72
                action = {'object_id': ident, 'view': view, 'rect': rect, 'seek_roles': roles,
                          'question': 'Follow each labeled lead next to the same transistor housing to its '
                                      'actual hole mouth. The labels identify the lead roots only. '
                                      'For each supported contact, give the proximal lead_px and the entry_px '
                                      'in the same oblique image. Return no edit for an occluded or crossing lead.'}
                score = (inverted, continue_partial, selected, missing, unoccluded, check['metal_near_anchors'],
                         round(clarity, 2), check['separation_native'], check['flat_side_frontality'])
                route = {'route': ROUTE, 'target': ident, 'target_roles': roles, 'action': action,
                         'reason': 'housing_pin_order_then_inspect_seating',
                         'requires_shared_fallback': False, 'to92_pose': self.poses[ident],
                         'candidate_holes': candidate_holes,
                         'score_components': {
                             'inverted_outer_roles': inverted,
                             'continue_partial_device': continue_partial,
                             'corridor_unoccluded': unoccluded,
                             'corridor_clarity': clarity,
                             'metal_near_anchors': check['metal_near_anchors'],
                             'separation_ratio': round(check['separation_native'] / check['pitch_native'], 4),
                             'flat_side_frontality': round(check['flat_side_frontality'], 4),
                             'native_crop_pixels': (rect[2] - rect[0]) * (rect[3] - rect[1]),
                         }}
                options.append((score, route))
        return sorted(options, key=lambda option: option[0], reverse=True)

    def plan(self, history, chosen, *, fitted=None):
        measured = self.fit_poses() if fitted is None else fitted
        objects = measured[1]
        selected = (chosen or {}).get('action', {}).get('object_id')
        if fitted is not None:
            for obj in objects:
                if (self.poses[obj['id']]['status'] != 'roles_assigned'
                        and self._needs_housing(obj) and (chosen is None or selected == obj['id'])):
                    if recovery := next(self.housing_routes(obj['id'], history), None):
                        return recovery
        options = self.ranked_lead_routes(history, measured, use_retained_segments=fitted is not None,
                                          preferred_targets={selected})
        # Finish a partly confirmed transistor with an unused view, then let
        # the shared router resume its ranking of the other components.
        best = max(options, key=lambda option: option[0], default=None)
        if best is not None and (any(best[0][:3]) or chosen is None or chosen['requires_shared_fallback']):
            return best[1]
        if (chosen or {}).get('action', {}).get('object_id') in {obj['id'] for obj in objects}:
            return None
        return chosen

    def housing_routes(self, ident, history):
        prior_housing = [row for row in history if row.get('object_id') == ident and row.get('seek_housing')]
        obj = next((item for item in self.state.current['instances'] if item['id'] == ident), None)
        all_assigned = bool(obj) and all(
            pin.get('hole') is not None or pin.get('external') or pin.get('connection_state') == 'open'
            for pin in obj.get('pins', ())
        )
        # If all pins are already assigned and at least one housing recheck still failed to fit, stop burning budget.
        if prior_housing and all_assigned:
            return
        used = {row['view'] for row in prior_housing}
        sources = [source for source in self.state.sources if source['object'] == ident
                   and source.get('view_id') not in used and source.get('body_points_native')]
        for source in sources:
            view = source['view_id']
            points = source['body_points_native']
            if bounds := source.get('rect_native'):
                points = [*points, bounds[:2], bounds[2:]]
            rect = self.router._crop(view, points)
            if rect is None:
                continue
            action = {'object_id':ident, 'view':view, 'rect':rect, 'seek_housing':True,
                      'question':'Find the same transistor housing in each original. Report fresh body_sources for its visible '
                                 'body. Save any confidently owned lead segments separately. Return no contact edits.'}
            yield {'route':HOUSING_ROUTE, 'target':ident, 'target_roles':ROLES, 'action':action,
                   'inventory_candidates':[ident], 'reason':'recheck_housing_before_using_retained_segments',
                   'requires_shared_fallback':False}

    def register_contacts(self, ident, edits, receipts):
        confirmed = self.state.verified_contacts.setdefault(ident, {})
        current = next(obj for obj in self.state.current['instances'] if obj['id'] == ident)
        holes = {pin['label']: pin['hole'] for pin in current['pins']}
        for receipt in receipts:
            if receipt['status'] in {'applied', 'unchanged'}:
                confirmed.update((edits[number - 1]['label'], holes[edits[number - 1]['label']])
                                 for number in receipt['edits'] if holes[edits[number - 1]['label']] is not None)

    def _displaced_outer_contact(self, route, accepted, attempted, entries, frames):
        target, pose = route['target'], route['to92_pose']
        supported = [edit for edit in accepted if edit['label'] in OUTER_ROLES]
        if len(supported) != 1:
            return None
        claim, = supported
        role = claim['label']
        sibling = next(label for label in OUTER_ROLES if label != role)
        observation = entries.get((target, sibling))
        if (sibling not in route['target_roles'] or sibling in attempted
                or ((target, sibling) in entries and (not observation or observation.get('status') != 'uncertain'))):
            return None
        if any(label in self.state.verified_contacts.get(target, {}) for label in OUTER_ROLES):
            return None
        device = next(obj for obj in self.state.current['instances'] if obj['id'] == target)
        old_holes = {pin['label']: pin.get('hole') for pin in device['pins']}
        top, = [frame for frame in self.frames.values() if frame.metadata['view_id'] == pose['top_view']]
        alignment = _outer_alignment(top, pose, old_holes)
        # Only withdraw a seat when the recorded outside roles strongly
        # contradict the independently recovered direction of this housing.
        if alignment is None or alignment > -.70:
            return None
        position = claim['position']
        hole = self.state.images.locate(frames[position['image_id']], position['xy'])['hole']
        if hole is None or hole != old_holes[sibling]:
            return None
        return {'released_role': sibling, 'supported_role': role, 'contested_hole': hole,
                'old_role_alignment': round(alignment, 4)}

    def review_edits(self, value, route, deliveries, continuity, *, allow_group_candidates=False):
        target = route['target']
        claims = value.get('body_sources')
        evidence = value.get('evidence')
        if not claims and isinstance(evidence, dict):
            claims = evidence.get('body_sources')
        receipt, _ = continuity.confirm_target({**value, 'body_sources': claims}, target, deliveries)
        frames = {item.frame['observation']: item.frame for item in deliveries}
        entries = indexed_entries(evidence)
        roles = set(route['target_roles'])
        accepted, rejected, attempted = [], {}, set()
        if not isinstance(value.get('edits'), list) or len(value['edits']) > 64:
            raise ValueError('edits must be an array of at most 64 entries')
        for index, edit in enumerate(value['edits'], 1):
            role = edit.get('label') if isinstance(edit, dict) else None
            if (not isinstance(role, str) or role not in roles or edit.get('object_id') != target
                    or edit.get('op') != 'set_contact'):
                rejected[index] = 'out_of_scope'
            elif receipt['status'] != 'marked_object_confirmed':
                rejected[index] = receipt['reason']
            else:
                attempted.add(role)
                entry = entries.get((target, role))
                pos = edit.get('position')
                if isinstance(pos, dict) and pos.get('type') == 'hole_candidates' and allow_group_candidates:
                    holes = pos.get('holes')
                    if not isinstance(holes, list) or not holes or any(not isinstance(h, str) for h in holes):
                        rejected[index] = 'invalid_hole_candidates'
                        continue
                    reason = self._contact_reason(entry, role, route['to92_pose'], frames)
                    if reason:
                        rejected[index] = reason
                        continue
                    measured_hole = self.state.images.locate(frames[entry['image_id']], entry['entry_px'])['hole']
                    if measured_hole is not None and measured_hole not in holes:
                        rejected[index] = 'entry_outside_hole_candidates'
                        continue
                    accepted.append(edit)
                    continue
                reason = self._contact_reason(entry, role, route['to92_pose'], frames)
                if reason:
                    rejected[index] = reason
                else:
                    accepted.append({'op': 'set_contact', 'object_id': target, 'label': role,
                                     'position': {'type': 'pixel', 'image_id': entry['image_id'],
                                                  'xy': entry['entry_px']}})
        result = {**receipt, 'withheld_edits': rejected}
        if accepted and len(accepted) < 64:
            released = self._displaced_outer_contact(route, accepted, attempted, entries, frames)
            if released:
                accepted.append({'op': 'set_contact', 'object_id': target, 'label': released['released_role'],
                                 'position': {'type': 'unknown'}})
                result['displaced_outer_contact'] = released
        return accepted, result

    @staticmethod
    def _contact_reason(entry, role, pose, frames):
        if entry is None or entry.get('status') != 'supported':
            return 'no_unique_supported_entry'
        try:
            frame = frames[entry['image_id']]
            if (entry.get('lead_image_id') or entry['image_id']) != entry['image_id']:
                return 'proximal_lead_and_entry_need_one_view'
            check = pose['by_view'][frame['view_id']]
            transform = geometry_frame(frame)
            require_content(frame, entry['entry_px'])
            seat = to_native(transform, entry['entry_px'])
            x0, y0, x1, y1 = check['seat_search_rect_native']
            if not (x0 <= seat[0] <= x1 and y0 <= seat[1] <= y1):
                return 'entry_outside_package_vicinity'
            require_content(frame, entry['lead_px'])
            lead = to_native(transform, entry['lead_px'])
            if dist(lead, seat) < .22 * check['pitch_native']:
                return 'lead_and_seat_not_distinct'
            distances = {label: dist(lead, point) for label, point in check['proximal_native'].items()}
            other = min(distance for label, distance in distances.items() if label != role)
            if distances[role] > .6 * check['separation_native'] or other - distances[role] < .14 * check['separation_native']:
                return 'proximal_lead_does_not_match_geometry'
        except INPUT_ERRORS:
            return 'missing_or_invalid_measurement'
        return None
