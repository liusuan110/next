"""Carry the same physical object and its observed features across reviews."""
from collections import defaultdict
from math import dist
import re

import numpy as np

from PIL import Image, ImageDraw, ImageFont

from .crossing_jumper_identity import confirm_crossing_jumpers
from .electrical import INSTRUMENTS, LEGACY_DIP8
from .files import save, sha256
from .geometry import to_display, to_native
from .jumper_contacts import distal_jacket_fragment
from .opening_wire_contacts import SOURCE_KIND as OPENING_WIRE_END_SOURCE
from .rulers import geometry_frame, require_content
from .spatial_jumpers import SOURCE_KIND as SPATIAL_WIRE_SOURCE
from .occluded_jumpers import SOURCE_KIND as OCCLUDED_WIRE_SOURCE
from .state import INPUT_ERRORS
from .visual_prompting import extract_wire_colors
from .wire_pairing import SOURCE_KIND as PAIRED_WIRE_SOURCE, distance_to_segment


OPENING_PROMPT = (
    "Recover the actual breadboard assembly from the three full board images. Return a finish action, "
    "a complete scene and a brief inventory_review for this opening round. Use the public category "
    "catalog and supplied external identities, with every catalog pin. Preserve actual miswirings. "
    "Leave uncertain contacts unknown with empty hole and external values. This is the opening of a "
    "multi-step review. Give every distinct physical object a stable scene ID. "
    "Describe distinguishing features and relative location for lookalikes, such as left red jumper or "
    "right red jumper. Beside scene and inventory_review, return body_sources for every object you can "
    "visually locate. Each item uses object_id, image_id, rect_display [left,top,right,bottom], and "
    "body_points_display (one to five points on the same body, at least two on the insulation for each wire). "
    "When distinct leads can be seen, also give lead_points_display mapping each scene pin label to a "
    "point on its own visible lead near the body or insulation. Use delivered image coordinates. "
    "Give a separate item for each camera that visibly shows the same body. Leave ambiguous marks out. "
    "An unknown contact never prevents including a visible object and its body marks."
)
OPENING_PROMPT_LITE = (
    "Recover the actual breadboard assembly from the three full board images. Return a finish action, "
    "a complete scene and a concise inventory_review object such as {\"summary\": \"...\"}. Use the public "
    "category catalog and supplied external identities, with every catalog pin. Preserve actual miswirings. "
    "Leave uncertain contacts unknown with null hole and external values. Give every distinct physical "
    "object a stable scene ID (describe lookalikes by color and relative location). Keep this opening concise: "
    "omit body_sources on opening for ordinary components, and only include compact body_sources "
    "(object_id, image_id, rect_display) for a rigid DIP8 or trimmer housing or an uncertain lookalike needing follow-up."
)
OPENING_PROMPT_COMPACT = (
    "Recover the actual breadboard assembly from the three full board images. Return a finish action, "
    "a complete scene and an inventory_review object such as {\"summary\": \"...\"}. Use the public category "
    "catalog and supplied external identities, with every catalog pin. Preserve actual miswirings. "
    "Leave uncertain contacts unknown with null hole and external values. Give every distinct physical "
    "object a stable scene ID (describe lookalikes by color and relative location). Keep body_sources compact: "
    "give one item per visible object and camera using object_id, image_id, and rect_display [left,top,right,bottom]; "
    "body_points_display and lead_points_display are optional and not required."
)
REVIEW_PROMPT = (
    "\nContinue the prior observation using object_context and the persistent scene IDs. The outlined "
    "circles and labels mark previously observed body or lead features in the same pixel frame. They "
    "are visual context only. Match the marked body or insulation in the current images before tracing "
    "its own lead to a real insertion. Keep the same object_id and pin labels. For a named target return "
    "target_id and a fresh body_sources mark on the same visible feature in one of the marked image slots. "
    "If that terminal already has a labeled lead mark, include lead_px on the same lead feature with "
    "the entry observation. When the feature is visible in another delivered image, include lead_image_id "
    "for that image and keep image_id and entry_px for the actual insertion. "
    "If ownership or seating is uncertain, return no edit for it. "
    "Follow the current observation question and use previous_turn to avoid repeating a rejected claim."
)


def inside(point, rect):
    x, y = point
    return rect[0] <= x < rect[2] and rect[1] <= y < rect[3]


def within_anchor_span(point, a, b):
    direction = np.subtract(b, a)
    position = np.dot(np.subtract(point, a), direction)
    return 0 <= position <= np.dot(direction, direction)


def body_points(source):
    if source.get('body_points_native'):
        return source['body_points_native']
    point = source.get('point_native')
    if point is not None:
        return [point]
    rect = source.get('rect_native')
    return [[(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2]] if rect is not None else []


class ObjectContinuity:
    def __init__(self, state, output, planner, *, ground_visual_notes=False, prefer_distal_fragments=False,
                 plan_from_committed_evidence=False, retain_raw_wire_marks=False, clean_visual_marks=False,
                 bundled_identity_routes=False, pending_identity_only=False, admit_first_crop_body_marks=False):
        self.state, self.output, self.planner = state, output, planner
        self.pitches = planner.pitches
        self.ground_visual_notes = ground_visual_notes
        self.prefer_distal_fragments = prefer_distal_fragments
        self.plan_from_committed_evidence = plan_from_committed_evidence
        self.retain_raw_wire_marks = retain_raw_wire_marks
        self.clean_visual_marks = clean_visual_marks
        self.bundled_identity_routes = bundled_identity_routes
        self.pending_identity_only = pending_identity_only
        self.admit_first_crop_body_marks = admit_first_crop_body_marks
        self.history = []
        self.jumper_tracks = {}
        self.unbound_tracks = {}
        self.track_samples = {}
        self.grounded_tracks = {}
        self.pending_contact_conflicts = {}
        self.package_marks = []
        self.terminal_observations = {}
        self.wire_marks = []
        self.wire_claim_checks = []
        self.crossing_jumper_identity = {}
        self.last_snapshot = None

    def known_anchors(self):
        scene = {obj['id']: obj for obj in self.state.current['instances']}
        anchors = []
        for index, row in enumerate(self.state.images.known.get('external_identity_evidence', []), 1):
            ident, view = row['object_id'], row['view_id']
            if ident in scene and any(pin.get('external') == row['external'] for pin in scene[ident]['pins']):
                anchors.append({'id': f'external_{index:03}', 'object': ident, 'view_id': view,
                                'point_native': row['anchor_native'], 'kind': 'public_external_identity'})
        return anchors

    def inventory(self):
        state = self.state
        anchors = defaultdict(list)
        geometry = set()
        wire_ids = {obj['id'] for obj in state.current['instances'] if obj['category'] == 'wire'}
        body = [source for source in state.sources
                if source['object'] not in wire_ids or source.get('kind') in (
                    OPENING_WIRE_END_SOURCE, PAIRED_WIRE_SOURCE, SPATIAL_WIRE_SOURCE, OCCLUDED_WIRE_SOURCE)]
        for source in [*body, *self.wire_marks, *self.known_anchors(), *self.jumper_tracks.values(), *self.package_marks]:
            if not body_points(source):
                continue
            key = (source['object'], source['view_id'], str(body_points(source)), str(source.get('lead_points_native')))
            if key not in geometry:
                anchors[source['object']].append(source)
                geometry.add(key)
        if self.retain_raw_wire_marks:
            covered_wire_views = {(ident, src['view_id']) for ident in wire_ids for src in anchors[ident]}
            for source in state.sources:
                ident = source['object']
                if ident in wire_ids and (ident, source['view_id']) not in covered_wire_views and body_points(source):
                    anchors[ident].append({**source, 'ungrounded': True})
        objects = [{'object_id': obj['id'], 'category': obj['category'],
                 **{key: obj[key] for key in ('description', 'notes') if isinstance(obj.get(key), str)},
                 'sources': anchors[obj['id']],
                 'roles': [{'label': pin['label'], 'state': pin.get('connection_state'),
                            'hole': pin.get('hole'), 'external': pin.get('external'),
                            'verified': pin.get('hole') is not None and verified.get(pin['label']) == pin['hole']}
                           for pin in obj['pins']]}
                for obj in state.current['instances']
                for verified in [getattr(state, 'verified_contacts', {}).get(obj['id'], {})]]
        if self.plan_from_committed_evidence:
            self.attach_crossing_sources(objects)
        return objects

    def record(self, turn, row):
        known_round = row['index']
        for source in self.state.sources:
            source.setdefault('first_seen_round', known_round)
        summary = {key: row[key] for key in ('index', 'stage', 'version', 'observation', 'update_error',
                   'continuity', 'revisions', 'identity_body_sources', 'next_component_route', 'package_writeback', 'split_jacket_seats',
                   'to92_outer_contacts', 'to92_base_contact', 'disc_contacts', 'opening_wire_contacts',
                   'wire_pairing', 'retained_wire_ends', 'to92_group_inference', 'pending_contact_conflicts',
                   'spatial_red_jumpers', 'occluded_jumpers') if key in row}
        audits = row.get('contact_verification', {})
        summary['program_updates'] = {key: audits[key] for key in ('independent_receipts', 'joint_receipt',
            'certified_revisions', 'region_resistor_pair_receipts') if key in audits}
        if audits.get('jumper_verification', {}).get('revisions'):
            summary['program_updates']['jumpers'] = audits['jumper_verification']['revisions']
        self.history.append(summary)
        objects = self.inventory()
        if not self.plan_from_committed_evidence:
            self.attach_crossing_sources(objects)
        snapshot = {'round': known_round, 'scene_version': self.state.version, 'objects': objects,
                    'history': self.history, 'observed_terminals': list(self.terminal_observations.values()),
                    'wire_claim_checks': self.wire_claim_checks}
        if self.crossing_jumper_identity:
            snapshot['crossing_jumper_identity'] = self.crossing_jumper_identity
        save(turn / 'objects.json', snapshot)
        self.last_snapshot = snapshot

    def attach_crossing_sources(self, objects):
        for obj in objects:
            proof = self.crossing_jumper_identity.get(obj['object_id'])
            if proof and proof['status'] == 'confirmed' and (
                    sorted(role['hole'] or '' for role in obj['roles']) == sorted(proof['recorded_holes'])):
                obj['sources'].extend(proof['sources'])

    def register_crossing_jumper_identity(self):
        """Record evidence for existing wire IDs, separate from contact edits and target selection."""
        existing = [*self.wire_marks, *self.jumper_tracks.values()]
        state = self.state
        self.crossing_jumper_identity = confirm_crossing_jumpers(
            state.current, state.sources, state.images, state.frames, existing=existing)
        return self.crossing_jumper_identity

    def finish(self):
        if self.last_snapshot is not None:
            save(self.output / 'object_inventory.json', self.last_snapshot)

    def proposed_sources(self, claims, deliveries):
        state = self.state
        start = len(state.sources)
        state.note_sources(claims, delivered_ids={d.frame['observation'] for d in deliveries})
        accepted = state.sources[start:]
        del state.sources[start:]
        return accepted

    def ground_wire_marks(self):
        """Only show wire markers derived from observed insulation pixels."""
        self.grounded_tracks = {}
        candidates, checks = defaultdict(list), []
        wires = {obj['id']: obj for obj in self.state.current['instances'] if obj['category'] == 'wire'}
        for source in self.state.sources:
            ident, view = source['object'], source['view_id']
            obj = wires.get(ident)
            points = source.get('body_points_native', [])
            if obj is None or len(points) < 2:
                continue
            allowed_colors = {'black', 'red', 'orange', 'yellow', 'green', 'blue'}
            text = ' '.join(obj[key] for key in ('id', 'description', 'notes') if isinstance(obj.get(key), str))
            colors = extract_wire_colors(text, allowed=allowed_colors)
            if not colors and self.ground_visual_notes and isinstance(obj.get('visual_notes'), str):
                colors = extract_wire_colors(obj['visual_notes'], allowed=allowed_colors)
            matched = []
            if len(colors) == 1 and view in self.planner.hsv:
                color, = colors
                pitch = self.pitches[view]
                for track in self.planner.tracks(view, color):
                    distances, indexes = track.tree.query(points)
                    valid = distances <= .38 * pitch
                    near = track.tree.data[indexes[valid]]
                    if len(near) >= 2 and max(np.ptp(near, axis=0)) >= .55 * pitch:
                        matched.append((track, near.tolist()))
            checked = {'source_id': source['id'], 'object_id': ident, 'view_id': view,
                       'reported_body_points_native': points,
                       'status': 'unconfirmed_insulation' if not matched else 'competing_tracks'}
            if self.ground_visual_notes and len(colors) == 1:
                checked['color'], = colors
            checks.append(checked)
            if len(matched) == 1:
                track, near = matched[0]
                candidates[ident].append((source, checked, color, track, near))
        owners = defaultdict(set)
        for ident, records in candidates.items():
            for source, _, _, track, _ in records:
                owners[source['view_id'], id(track)].add(ident)
        grounded = []
        for ident, records in candidates.items():
            unique = [record for record in records
                      if owners[record[0]['view_id'], id(record[3])] == {ident}]
            if not unique:
                continue
            origin, _, color, reference, _ = max(unique, key=lambda row: (
                row[0]['view_id'] == self.planner.top, len(row[4])))
            for source, checked, _, track, near in unique:
                view = source['view_id']
                if view != origin['view_id'] and self.planner._target_track(
                    view, color, self.planner.bands(origin['view_id'], view, reference.samples), track
                ) is not track:
                    checked['status'] = 'cross_view_identity_unconfirmed'
                    continue
                if view == origin['view_id'] and track is not reference:
                    continue
                checked['status'] = 'confirmed_insulation'
                if self.ground_visual_notes:
                    if color == 'black':
                        holes = self.state.images.projected[view]
                        checked['near_dark_hole'] = any(dist(point, hole['xy']) <= self.pitches[view] * .25
                                                        for point in near for hole in holes)
                self.track_samples[source['id']] = track.samples
                self.grounded_tracks[source['id']] = track
                grounded.append({**source, 'kind': 'rgb_supported_wire_mark', 'body_points_native': near,
                                 'track_rect_native': list(track.bounds)})
        self.wire_marks, self.wire_claim_checks = grounded, checks

    def _uncertain_black_wires(self):
        checks = {row['source_id']: row for row in self.wire_claim_checks if 'source_id' in row}
        grouped = defaultdict(list)
        for mark in self.wire_marks:
            if checks.get(mark['id'], {}).get('color') == 'black':
                grouped[mark['object']].append(mark)
        for ident, markers in grouped.items():
            unclear = [mark for mark in markers if checks[mark['id']].get('near_dark_hole')]
            clear = [mark for mark in markers if not checks[mark['id']].get('near_dark_hole')]
            if unclear and len({mark['view_id'] for mark in clear}) < 2:
                yield ident, markers, clear, unclear

    def transfer_black_wire_marks(self):
        """Add corroborated body markers without changing any recorded contacts."""
        frames = {row['view_id']: row['observation'] for row in self.state.frames.values() if row['display_scale'] == 1}
        owners = defaultdict(set)
        black_claims = defaultdict(list)
        for check in self.wire_claim_checks:
            if check.get('color') == 'black' and check.get('reported_body_points_native'):
                black_claims[check['view_id']].append((check['object_id'], check['reported_body_points_native']))
        for mark in self.wire_marks:
            owners[mark['view_id'], tuple(mark['track_rect_native'])].add(mark['object'])
        for ident, markers, clear, _ in list(self._uncertain_black_wires()):
            source = max(clear or markers, key=lambda item: item['view_id'] == self.planner.top)
            origin = source['view_id']
            reference = next((track for track in self.planner.tracks(origin, 'black')
                              if tuple(track.bounds) == tuple(source['track_rect_native'])), None)
            if reference is None:
                continue
            existing = {mark['view_id'] for mark in markers}
            alternatives = sorted(set(frames) - {origin}, key=lambda view: (view in existing, view == self.planner.top, view))
            for other in alternatives:
                pair = self.planner.dark_wire_correspondence(origin, reference, other)
                if not pair or any(owners[view, track.bounds] - {ident} for view, track, _ in pair):
                    continue
                # A crossing can merge two jackets into one RGB component. Even a partial
                # mark from a second wire is enough to withhold automatic transfer.
                rivals = sorted({owner for view, track, _ in pair for owner, points in black_claims[view]
                                 if owner != ident and min(track.tree.query(points)[0]) <= .38 * self.pitches[view]})
                if rivals:
                    self.wire_claim_checks.append({'object_id': ident, 'view_id': origin, 'paired_view_id': other,
                                                   'status': 'reciprocal_track_shared_by_rival_marks', 'rivals': rivals})
                    continue
                for view, track, marks in pair:
                    mark_id = f'{source["id"]}_rgb_pair_{view}'
                    self.wire_marks.append({'id': mark_id, 'object': ident, 'view_id': view, 'observation': frames[view],
                                            'kind': 'cross_view_rgb_wire_mark', 'body_points_native': marks,
                                            'track_rect_native': list(track.bounds),
                                            'first_seen_round': len(self.history) + 1})
                    self.track_samples[mark_id] = track.samples
                    owners[view, track.bounds].add(ident)
                    self.wire_claim_checks.append({'source_id': mark_id, 'object_id': ident, 'view_id': view,
                                                   'paired_view_id': other if view == origin else origin,
                                                   'color': 'black', 'status': 'reciprocal_raised_track'})
                break

    def note_jumper_matches(self, matches, geometry):
        if geometry is None:
            return
        frames, menus, traces, _ = geometry
        for menu in menus:
            track = traces[menu['id']]
            if menu.get('ambiguous_views') or not track.get('source'):
                continue
            # Only reuse cameras where the measured track is shared by BOTH end caps.
            ends = track['ends']
            views = set(ends[0].get('whole_jacket_caps', {})) & set(ends[1].get('whole_jacket_caps', {}))
            views.add(track['source'])
            marks = [self.track_mark(menu['id'], w, frames[obs].metadata['view_id'], obs)
                     for obs in sorted(views) if obs in frames for w in menu['witnesses']
                     if w['view_id'] == frames[obs].metadata['view_id']]
            self.unbound_tracks.setdefault(menu['id'], marks)
        # Rebuild from mutually unique matches. A disputed match never supplies an anchor.
        bound = {}
        for ident, match in matches.items():
            locked = self.state.verified_contacts.get(ident, {})
            for mark in self.unbound_tracks.get(match['track_id'], []):
                observation = mark['observation']
                ends = traces[match['track_id']]['ends']
                by_hole = {end['hole']: end['caps'][observation] for end in ends
                           if end['status'] == 'verified' and observation in end['caps']}
                roles = {role: by_hole[hole] for role, hole in locked.items() if hole in by_hole}
                bound[ident, mark['view_id']] = {**mark, 'object': ident, 'lead_points_native': roles}
        self.jumper_tracks = bound

    def note_package_housing(self, hints, estimate):
        """Save the observed housing pixels where the geometry uniquely assigns them."""
        if not estimate:
            return
        ident = next((ident for ident, hint in hints.items() if hint.get('association_basis') in
                      {'unique_multiview_housing', 'observed_body_region', 'retained_contact'}), None)
        if ident is None:
            return
        originals = {frame['view_id']: frame['observation'] for frame in self.state.frames.values()
                     if frame['display_scale'] == 1 and frame['observation'] in {'obs_01', 'obs_02', 'obs_03'}}
        marks = []
        for view, detection in estimate['visual'].items():
            if detection and view in originals:
                marks.append({'id': f'package_{view}', 'object': ident, 'view_id': view,
                              'observation': originals[view], 'kind': 'matched_package_housing',
                              'rect_native': detection['box'],
                              **({'point_native': detection['screw']} if detection.get('screw') is not None else {})})
        self.package_marks = marks

    def track_mark(self, track_id, witness, view, observation):
        path = witness['trace_samples_native']
        points = [path[(len(path) - 1) * fraction // 4] for fraction in (1, 2, 3)]
        ident = f'{track_id}_{view}'
        self.track_samples[ident] = np.asarray(path)
        return {'id': ident, 'view_id': view, 'observation': observation,
                'body_points_native': points, 'kind': 'matched_jumper_insulation',
                'first_seen_round': len(self.history) + 1}

    def unresolved_contact_routes(self, objects, history, crop):
        """Request another look at real body pixels when no hole hypothesis exists."""
        tried = defaultdict(set)
        for action in history:
            for role in action.get('seek_roles', ()):
                tried[action.get('object_id'), role].add(action['view'])
        colors = {row['source_id']: row.get('color') for row in self.wire_claim_checks if 'source_id' in row}
        instances = {obj['id']: obj for obj in self.state.current['instances']}
        options = []
        for obj in objects:
            ident, category = obj['object_id'], obj['category']
            if category in {'ic', 'potentiometer', *LEGACY_DIP8, *INSTRUMENTS}:
                continue
            instance = instances[ident]
            retained_holes = [pin['hole'] for pin in instance['pins'] if pin.get('hole')]
            unresolved = {pin['label'] for pin in instance['pins']
                          if not (pin.get('hole') or pin.get('external') or pin.get('hole_candidates'))
                          and pin.get('connection_state') != 'open'}
            if not unresolved:
                continue
            marks = defaultdict(list)
            for mark in obj['sources']:
                if category == 'wire' and mark.get('kind') not in {
                    'rgb_supported_wire_mark', 'matched_jumper_insulation', 'public_external_identity'
                } and not (self.retain_raw_wire_marks and mark.get('ungrounded')):
                    continue
                if mark.get('body_points_native') or mark.get('track_rect_native'):
                    marks[mark['view_id']].append(mark)
            for view, view_marks in marks.items():
                roles = sorted(role for role in unresolved if view not in tried[ident, role])
                if not roles:
                    continue
                points, lead_roles = [], set()
                distal_region = None
                for mark in view_marks:
                    points.extend(body_points(mark))
                    for rect in (mark.get('rect_native'), mark.get('track_rect_native')):
                        if rect:
                            points.extend((rect[:2], rect[2:]))
                    samples = self.track_samples.get(mark.get('id'))
                    if samples is not None:
                        points.extend(samples.tolist())
                    color = colors.get(mark.get('id'))
                    if (self.prefer_distal_fragments and category == 'wire' and len(retained_holes) == 1
                            and color and color != 'black' and mark.get('track_rect_native')):
                        known = next((hole['xy'] for hole in self.state.images.projected[view]
                                      if hole['hole_id'] == retained_holes[0]), None)
                        if known is not None:
                            hint = distal_jacket_fragment(self.planner, view, mark['track_rect_native'], color, known)
                            if hint:
                                distal_region = hint
                    for role, point in mark.get('lead_points_native', {}).items():
                        if role in roles:
                            lead_roles.add(role)
                            points.append(point)
                anchored_other_views = sorted(set(marks) - {view})
                if category == 'wire':
                    # An occluder can split the RGB track. Cover the projected path of the
                    # same insulation from other views as search context, never as an entry.
                    for other in anchored_other_views:
                        for mark in marks[other]:
                            samples = self.track_samples.get(mark.get('id'))
                            if samples is not None:
                                for band in self.planner.bands(other, view, samples):
                                    points.extend(band.tolist())
                    if distal_region:
                        points.extend(distal_region)
                else:
                    # The seat can be outside the housing box. Include neighbouring board pixels.
                    margin = self.pitches[view] * 1.5
                    points.extend(([min(x for x, _ in points) - margin, min(y for _, y in points) - margin],
                                   [max(x for x, _ in points) + margin, max(y for _, y in points) + margin]))
                rect = crop(view, points)
                if not rect:
                    continue
                fewer_attempts = -min(len(tried[ident, role]) for role in roles)
                prior_unclear = sum(self.terminal_observations.get((ident, role, view), {}).get('status') in {
                    'uncertain', 'unclear', 'occluded', 'ambiguous', 'unknown', 'passed_above', 'wrong_object'
                } for role in roles)
                pixels = (rect[2] - rect[0]) * (rect[3] - rect[1])
                has_grounded_wire = category != 'wire' or any(
                    not mark.get('ungrounded') for mark in view_marks)
                score = (fewer_attempts, has_grounded_wire, -prior_unclear, bool(distal_region), bool(anchored_other_views), category == 'wire', len(lead_roles),
                         view != self.planner.top, len(roles), -pixels)
                role_text = ', '.join(roles)
                action = {'object_id': ident, 'view': view, 'rect': rect, 'seek_roles': roles,
                          'question': f'Register {ident} in the other views before inspecting this crop. '
                                      f'For {role_text}, follow its own physical lead from the body or insulation '
                                      'to the metal seating point. Use another delivered view to resolve overlaps. '
                                      'If the lead or the hole is obscured, report which view and leave the contact unchanged.'}
                options.append((score, {'route': 'cross_view_contact', 'action': action, 'target': ident,
                                        'target_roles': roles, 'reason': 'seek_insertion_from_observed_body',
                                        'requires_shared_fallback': False,
                                        'source_view': next(iter(anchored_other_views), view),
                                        'score_components': {'anchored_other_views': anchored_other_views,
                                                             'role_marks_in_view': sorted(lead_roles),
                                                             'oblique_view': view != self.planner.top,
                                                             **({'distal_fragment_in_crop': True} if distal_region else {}),
                                                             'prior_unclear_roles_in_view': prior_unclear,
                                                             'native_crop_pixels': pixels,
                                                             'without_hole_candidates': True}}))
        return [route for _, route in sorted(options, key=lambda option: option[0], reverse=True)]

    def black_wire_identity_routes(self, history, crop):
        """Reobserve dark marks that can be explained by an ordinary hole mouth."""
        previous = {(ident, action['view']) for action in history for ident in action.get('register_ids', ())}
        options = []
        for ident, markers, clear, unclear in self._uncertain_black_wires():
            searched_ends = any(action.get('object_id') == ident and action.get('seek_roles') for action in history)
            if self.plan_from_committed_evidence and searched_ends and len({mark['view_id'] for mark in markers}) >= 2:
                continue
            source = max(clear or markers, key=lambda mark: len(body_points(mark)))
            samples = self.track_samples[source['id']]
            for row in self.state.sources:
                view = row['view_id']
                if (row['object'] != ident or (ident, view) in previous or view == source['view_id']
                        or any(mark['view_id'] == view for mark in clear) or not row.get('rect_native')):
                    continue
                bounds = row['rect_native']
                region = [bounds[:2], bounds[2:]]
                for band in self.planner.bands(source['view_id'], view, samples):
                    region.extend(band.tolist())
                rect = crop(view, region)
                if not rect:
                    continue
                retry_view = any(mark['view_id'] == view for mark in unclear)
                action = {'view': view, 'rect': rect, 'register_ids': [ident],
                          'question': f'Locate the same black jumper {ident} in this crop and the originals. '
                                      'Return two or more distinct points on its raised insulation, away from dark hole mouths '
                                      'and shadows. Preserve the object ID. Return only body_sources and no contact edits.'}
                score = (not retry_view, view != self.planner.top, -(rect[2] - rect[0]) * (rect[3] - rect[1]))
                options.append((score, {'route': 'object_identity', 'action': action, 'target_roles': [],
                                        'inventory_candidates': [ident], 'requires_shared_fallback': False,
                                        'withheld_marker_ids': sorted({mark['id'] for mark in unclear}),
                                        'reason': 'dark_body_mark_near_hole_mouth'}))
        return [route for _, route in sorted(options, key=lambda option: option[0], reverse=True)]

    def unresolved_contact_route(self, objects, history, crop):
        return next(iter(self.unresolved_contact_routes(objects, history, crop)), None)

    def black_wire_identity_route(self, history, crop):
        return next(iter(self.black_wire_identity_routes(history, crop)), None)

    def next_route(self, route, history, crop, *, seek_unresolved=False):
        objects = self.inventory()
        if self.plan_from_committed_evidence and (conflict := next(self.contested_wire_routes(objects, history, crop), None)):
            return conflict
        if self.plan_from_committed_evidence and (end_review := next(self.registered_wire_end_routes(objects, history, crop), None)):
            return end_review
        if seek_unresolved and (not route or route['requires_shared_fallback'] or
                                route.get('score_components', {}).get('topology_relevance') == 'precision_only'):
            search = next(iter(self.unresolved_contact_routes(objects, history, crop)), None)
            if search:
                return search
            if self.ground_visual_notes:
                identity = next(iter(self.black_wire_identity_routes(history, crop)), None)
                if identity:
                    return identity
        route = self.ground_observation_route(route, objects, history, crop)
        if route and not route['requires_shared_fallback']:
            return route
        return next(self.identity_routes(objects, history, bundled=True), route)

    def cross_view_body_swap_routes(self, objects, history, crop):
        """Detect same-category pairs whose body marks appear mutually swapped in one view."""
        projected = getattr(self.state.images, 'projected', None)
        if not projected:
            return
        tried_swaps = {(tuple(sorted(action.get('register_ids', ()))), view)
                       for action in history for view in action.get('swap_views', ())}
        by_category = defaultdict(list)
        for obj in objects:
            if obj.get('category') and len(obj.get('sources', ())) >= 1:
                by_category[obj['category']].append(obj)
        by_id = {obj['object_id']: obj for obj in objects}
        proj_map = {v: {r['hole_id']: r['xy'] for r in rows} for v, rows in projected.items()}
        for category, group in by_category.items():
            # Restrict cross-view swap checks to compact physical bodies; 1D jumper marks slide along curves.
            if category in {'wire', 'scope_probe', 'function_generator'} or len(group) < 2:
                continue
            for idx, first in enumerate(group):
                for second in group[idx + 1:]:
                    a_id, b_id = first['object_id'], second['object_id']
                    pair_key = tuple(sorted((a_id, b_id)))
                    views_a = {s['view_id']: s for s in first['sources'] if body_points(s)}
                    views_b = {s['view_id']: s for s in second['sources'] if body_points(s)}
                    common_views = sorted(views_a.keys() & views_b.keys())
                    for view in common_views:
                        if (pair_key, view) in tried_swaps or view not in self.pitches:
                            continue
                        pitch = self.pitches[view]
                        pts_a, pts_b = body_points(views_a[view]), body_points(views_b[view])
                        ca = [sum(p[0] for p in pts_a) / len(pts_a), sum(p[1] for p in pts_a) / len(pts_a)]
                        cb = [sum(p[0] for p in pts_b) / len(pts_b), sum(p[1] for p in pts_b) / len(pts_b)]
                        if dist(ca, cb) < 1.2 * pitch:
                            continue
                        # Signal 1: resolved hole projections sit on the opposite object's mark.
                        holes_a = [r['hole'] for r in first.get('roles', ()) if r.get('hole') in proj_map.get(view, {})]
                        holes_b = [r['hole'] for r in second.get('roles', ()) if r.get('hole') in proj_map.get(view, {})]
                        swapped = False
                        if holes_a and holes_b:
                            px_a = [proj_map[view][h] for h in holes_a]
                            px_b = [proj_map[view][h] for h in holes_b]
                            pa = [sum(p[0] for p in px_a) / len(px_a), sum(p[1] for p in px_a) / len(px_a)]
                            pb = [sum(p[0] for p in px_b) / len(px_b), sum(p[1] for p in px_b) / len(px_b)]
                            if (dist(pa, pb) >= 1.2 * pitch
                                    and dist(ca, pb) + 0.6 * pitch < dist(ca, pa)
                                    and dist(cb, pa) + 0.6 * pitch < dist(cb, pb)):
                                swapped = True
                        # Signal 2: strict-majority cross-view epipolar band swap across other views.
                        if not swapped and hasattr(self.planner, 'bands'):
                            other_views = [ov for ov in common_views if ov != view]
                            if other_views and not (len(other_views) == 1 and getattr(self.planner, 'top', None) == view):
                                votes = 0
                                for ov in other_views:
                                    b_a = [pt for band in self.planner.bands(ov, view, body_points(views_a[ov])) for pt in band]
                                    b_b = [pt for band in self.planner.bands(ov, view, body_points(views_b[ov])) for pt in band]
                                    if not b_a or not b_b:
                                        continue
                                    daa = min(dist(ca, pt) for pt in b_a)
                                    dab = min(dist(ca, pt) for pt in b_b)
                                    dbb = min(dist(cb, pt) for pt in b_b)
                                    dba = min(dist(cb, pt) for pt in b_a)
                                    if dab + 0.6 * pitch < daa and dba + 0.6 * pitch < dbb:
                                        votes += 1
                                swapped = votes > len(other_views) / 2
                        if not swapped:
                            continue
                        region = [*pts_a, *pts_b]
                        rect = crop(view, region)
                        if rect is None:
                            continue
                        withheld = sorted({s['id'] for s in (views_a[view], views_b[view]) if 'id' in s})
                        action = {
                            'view': view,
                            'rect': rect,
                            'register_ids': list(pair_key),
                            'swap_views': [view],
                            'question': (
                                f'Cross-view identity check: in {view}, body_sources for {pair_key[0]} and '
                                f'{pair_key[1]} appear swapped relative to their pins/other views. '
                                'Confirm which physical body belongs to each ID and return corrected body_sources '
                                'for both objects with edits: [].'
                            ),
                        }
                        yield {
                            'route': 'object_identity',
                            'action': action,
                            'target_roles': [],
                            'inventory_candidates': list(pair_key),
                            'withheld_marker_ids': withheld,
                            'requires_shared_fallback': False,
                            'reason': 'cross_view_body_swap',
                        }

    def observation_routes(self, objects, history, crop, *, seek_unresolved=False):
        yield from self.cross_view_body_swap_routes(objects, history, crop)
        if self.plan_from_committed_evidence:
            yield from self.contested_wire_routes(objects, history, crop)
            yield from self.contested_holder_routes(objects, history, crop)
            yield from self.registered_wire_end_routes(objects, history, crop)
        if seek_unresolved:
            yield from self.unresolved_contact_routes(objects, history, crop)
            if self.ground_visual_notes:
                yield from self.black_wire_identity_routes(history, crop)
        yield from self.identity_routes(objects, history, bundled=self.bundled_identity_routes,
                                        pending_only=self.pending_identity_only)

    def ground_observation_routes(self, route, objects, history, crop):
        grounded = self.ground_observation_route(route, objects, history, crop, redirect=False)
        if grounded is not None:
            yield grounded
            return
        yield {**route, 'planning_withheld_reason': 'wire_identity_not_grounded_in_this_view'}
        action = route['action']
        ident = action['object_id']
        target = next(obj for obj in objects if obj['object_id'] == ident)
        tried = {item['view'] for item in history if item.get('object_id') == ident}
        for mark in target['sources']:
            view = mark['view_id']
            if view in tried or mark.get('kind') not in {'rgb_supported_wire_mark', 'matched_jumper_insulation'}:
                continue
            native = body_points(mark)
            if bounds := mark.get('track_rect_native'):
                native = [*native, bounds[:2], bounds[2:]]
            if rect := crop(view, native):
                yield {**route, 'action': {**action, 'view': view, 'rect': rect},
                       'source_view': action['view'], 'reason': 'inspect_rgb_supported_wire_body',
                       'requires_shared_fallback': False, 'score_components': {}}

    def ground_observation_route(self, route, objects, history, crop, *, redirect=True):
        if route and route['route'] == 'cross_view_contact':
            action = route['action']
            target = next(obj for obj in objects if obj['object_id'] == action.get('object_id'))
            readable = [mark for mark in target['sources']
                        if mark.get('kind') in {'rgb_supported_wire_mark', 'matched_jumper_insulation'}]
            if target['category'] == 'wire' and not any(mark['view_id'] == action['view'] for mark in readable):
                previous = {(item.get('object_id'), item['view']) for item in history}
                option = next((mark for mark in readable if (target['object_id'], mark['view_id']) not in previous),
                              None) if redirect else None
                if option:
                    view = option['view_id']
                    bounds = option.get('track_rect_native')
                    native = option['body_points_native']
                    rect = crop(view, [*native, bounds[:2], bounds[2:]] if bounds else native)
                    if rect:
                        return {**route, 'action': {**action, 'view': view, 'rect': rect},
                                'requires_shared_fallback': False, 'reason': 'inspect_rgb_supported_wire_body'}
                if not any(mark['kind'] == 'public_external_identity' for mark in target['sources'] if 'kind' in mark):
                    route = None
        if route and not route['requires_shared_fallback']:
            return route
        if route and route['route'] == 'cross_view_contact':
            action = route['action']
            target = next(obj for obj in objects if obj['object_id'] == action.get('object_id'))
            if any(mark['view_id'] == action['view'] and any(
                    inside(point, action['rect']) for point in body_points(mark)) for mark in target['sources']):
                return {**route, 'requires_shared_fallback': False, 'reason': 'continue_from_registered_body_mark'}
        return route

    def identity_routes(self, objects, history, *, bundled=False, pending_only=False):
        def _has_visual_location(obj):
            return any(s.get('body_points_native') or s.get('rect_native') for s in obj['sources'])

        def _needs_grounding(obj):
            if pending_only:
                if _has_visual_location(obj) or not obj['roles']:
                    return False
                return any(role['state'] != 'open' and not role['external'] and role['hole'] is None
                           for role in obj['roles'])
            if obj['sources'] or not obj['roles']:
                return False
            return any(role['state'] != 'open' and not role['external'] and not role['verified']
                       for role in obj['roles'])

        ids = {obj['object_id'] for obj in objects if _needs_grounding(obj)}
        ids -= {ident for past in history for ident in past.get('register_ids', [])}
        if not ids:
            return
        images = self.state.images
        view, camera = max(images.views.items(), key=lambda item: item[1]['camera']['worldFromCamera'][13])
        for selected in [sorted(ids)] if bundled else [[ident] for ident in sorted(ids)]:
            action = {'view': view, 'rect': [0, 0, camera['width'], camera['height']],
                      'register_ids': selected,
                      'question': 'Locate the listed IDs in the original views. Return only body_sources and no '
                                  'contact edits. Distinguish lookalikes by their visible positions. Leave ambiguous IDs unmarked.'}
            yield {'route': 'object_identity', 'action': action, 'target_roles': [], 'inventory_candidates': selected,
                   'requires_shared_fallback': False, 'reason': 'opening_object_has_no_location'}

    def registered_wire_end_routes(self, objects, history, crop):
        """After a body-only review, inspect the anchored wire's remaining contact questions."""
        if not history or not history[-1].get('register_ids'):
            return
        selected = set(history[-1]['register_ids'])
        for obj in objects:
            ident = obj['object_id']
            if ident not in selected or obj['category'] != 'wire':
                continue
            by_view = defaultdict(list)
            for mark in obj['sources']:
                if mark.get('kind') in ('rgb_supported_wire_mark', 'matched_jumper_insulation'):
                    by_view[mark['view_id']].extend(body_points(mark))
                    if box := mark.get('track_rect_native'):
                        by_view[mark['view_id']].extend([box[:2], box[2:]])
            roles = [pin['label'] for pin in obj['roles'] if not pin['verified'] and not pin['external']
                     and pin['state'] != 'open']
            if len(by_view) < 2 or not roles:
                continue
            tried = {action['view'] for action in history if action.get('object_id') == ident and action.get('seek_roles')}
            for view in sorted(by_view, key=lambda name: (name == self.planner.top, -len(by_view[name]), name)):
                if view in tried:
                    continue
                points = by_view[view]
                known = {pin['hole'] for pin in obj['roles'] if pin.get('hole')}
                points.extend(row['xy'] for row in self.state.images.projected[view] if row['hole_id'] in known)
                rect = crop(view, points)
                if not rect:
                    continue
                question = (f'Trace both ends of the already marked physical wire {ident}. Repeat two marks on the same '
                            'previously marked insulation feature before giving contact evidence. Check the actual metal '
                            'at the board and do not treat previously reported holes as confirmed. Use the original '
                            'pin IDs, image IDs and visible insertion pixels; leave any obscured end unresolved.')
                yield {'route':'cross_view_contact', 'action':{'object_id':ident, 'view':view, 'rect':rect,
                         'seek_roles':roles, 'question':question}, 'target':ident, 'target_roles':roles,
                        'reason':'check_ends_after_registering_the_same_wire_in_two_views', 'requires_shared_fallback':False}
    def contested_wire_routes(self, objects, history, crop):
        """Observe the existing claimant before attempting an atomic change to two wire ends."""
        by_id = {obj['object_id']:obj for obj in objects}
        public = self.known_anchors()
        for waiting, item in self.pending_contact_conflicts.items():
            hole = item['hole']
            for anchor in public:
                ident, view = anchor['object'], anchor['view_id']
                obj = by_id[ident]
                if obj['category'] != 'wire' or ident == waiting[0]:
                    continue
                if any(row.get('object_id') == ident and row.get('contested_hole') == hole for row in history):
                    continue
                blocker = next((pin['label'] for pin in obj['roles'] if pin['hole'] == hole), None)
                marks = [mark for mark in obj['sources'] if mark['view_id'] == view
                         and mark.get('kind') == 'rgb_supported_wire_mark']
                if blocker is None or not marks:
                    continue
                site = next((row['xy'] for row in self.state.images.projected[view] if row['hole_id'] == hole), None)
                if site is None:
                    continue
                points = [site, anchor['point_native'], *(xy for mark in marks for xy in body_points(mark))]
                rect = crop(view, points)
                if not rect:
                    continue
                question = (f'Trace {ident} from its own marked instrument entry, staying on that wire through any crossings. '
                            'Two different leads currently claim the same hole. Repeat marks on this wire near the original '
                            'marks. For an actual insertion, report one measured entry per independently visible camera '
                            'in evidence.observations, and a set_contact at the measured position if supported. '
                            'The old hole is a disputed observation. Report a different hole only if visible.')
                action = {'object_id':ident,'view':view,'rect':rect,'seek_roles':[blocker],
                          'contested_hole':hole,'question':question}
                yield {'route':'cross_view_contact','action':action,'target':ident,'target_roles':[blocker],
                        'waiting_contact':list(waiting),'reason':'resolve_a_verified_wire_end_claiming_an_observed_hole',
                        'requires_shared_fallback':False}

    def contested_holder_routes(self, objects, history, crop):
        """Re-verify unverified opening occupants that block a newly measured local contact."""
        by_id = {obj['object_id']: obj for obj in objects}
        anchored_wires = {anchor['object'] for anchor in self.known_anchors()}
        for waiting, item in self.pending_contact_conflicts.items():
            hole = item['hole']
            for ident, obj in sorted(by_id.items()):
                if ident == waiting[0] or (obj['category'] == 'wire' and ident in anchored_wires):
                    continue
                if any(row.get('object_id') == ident and row.get('contested_hole') == hole for row in history):
                    continue
                blocker = next((pin['label'] for pin in obj.get('roles', ())
                                if pin.get('hole') == hole and not pin.get('verified')), None)
                if blocker is None:
                    continue
                by_view = defaultdict(list)
                for mark in obj.get('sources', ()):
                    pts = body_points(mark)
                    if pts or mark.get('rect_native'):
                        by_view[mark['view_id']].extend(pts or [mark['rect_native'][:2], mark['rect_native'][2:]])
                candidate_views = sorted(by_view) or sorted(self.state.images.projected)
                for view in candidate_views:
                    site = next((row['xy'] for row in self.state.images.projected.get(view, ())
                                 if row['hole_id'] == hole), None)
                    if site is None:
                        continue
                    points = [*by_view.get(view, ()), site]
                    rect = crop(view, points)
                    if not rect:
                        continue
                    question = (
                        f'Two leads claim hole {hole}. Re-inspect {ident} ({blocker}) on its own physical body and '
                        f'lead. Verify whether {ident} actually enters {hole}, enters a nearby hole, or is obscured '
                        f'(use position {{"type":"unknown"}} only if it visibly misses {hole} or is occluded).'
                    )
                    action = {'object_id': ident, 'view': view, 'rect': rect, 'seek_roles': [blocker],
                              'contested_hole': hole, 'question': question}
                    yield {'route': 'cross_view_contact', 'action': action, 'target': ident, 'target_roles': [blocker],
                           'contested_holder': list(waiting),
                           'reason': 'resolve_unverified_contact_claiming_an_observed_hole',
                           'requires_shared_fallback': False}

    def register_target(self, value, route, deliveries):
        candidates = set(route['inventory_candidates'])
        allowed = [claim for claim in self.proposed_sources(value.get('body_sources'), deliveries)
                   if claim['object'] in candidates and (claim.get('body_points_native') or claim.get('rect_native'))]
        swap_views = set(route.get('action', {}).get('swap_views', ())) if route.get('reason') == 'cross_view_body_swap' else set()
        objects = self.inventory()
        category = {obj['object_id']: obj['category'] for obj in objects}
        marks = [(obj['object_id'], mark) for obj in objects for mark in obj['sources']
                 if not (obj['object_id'] in candidates and mark.get('view_id') in swap_views)]
        marks.extend((claim['object'], claim) for claim in allowed)
        admitted = []
        for claim in allowed:
            ident = claim['object']
            collides = any(other != ident and category[other] == category[ident] and
                           self.agrees(claim, mark, wire=category[ident] == 'wire') for other, mark in marks)
            competes = any(other is not claim and other['object'] == ident and other['view_id'] == claim['view_id'] and
                           not self.agrees(claim, other, wire=category[ident] == 'wire') for other in allowed)
            if not collides and not competes:
                admitted.append({**claim, 'kind': 'reported_body_mark'})
        if swap_views and admitted:
            admitted_views = {claim['view_id'] for claim in admitted}
            for view_name in sorted(admitted_views):
                covered = {claim['object'] for claim in admitted if claim['view_id'] == view_name}
                if covered != candidates:
                    admitted = [c for c in admitted if c['view_id'] != view_name]
            admitted_views = {claim['view_id'] for claim in admitted}
            if admitted_views:
                self.state.sources[:] = [
                    src for src in self.state.sources
                    if not (src.get('object') in candidates and src.get('view_id') in admitted_views)
                ]
        self.state.sources.extend(admitted)
        edits = value.get('edits')
        return {'status': 'registered_body_marks' if admitted else 'withheld',
                'registered': [claim['id'] for claim in admitted], 'out_of_scope': len(edits) if isinstance(edits, list) else 0}

    def agrees(self, current, previous, *, wire):
        points = body_points(current)
        if current['view_id'] != previous['view_id'] or not points:
            return False
        reference = body_points(previous)
        if not reference and previous.get('kind') != 'public_external_identity':
            return False
        pitch = self.pitches[current['view_id']]
        tolerance = pitch * (.55 if wire else .8)
        if wire and len(reference) >= 2:
            if len(points) == 1:
                if min(distance_to_segment(points[0], a, b) for a, b in zip(reference, reference[1:])) <= tolerance:
                    return True
                track = self.grounded_tracks.get(previous.get('id'))
                if track is not None and track.tree.query(points[0])[0] <= .45 * pitch:
                    return True
            supported = {min(range(len(reference)), key=lambda i: dist(sample, reference[i])) for sample in points
                         if min(dist(sample, mark) for mark in reference) <= tolerance}
            if len(supported) >= 2:
                return True
            track = self.grounded_tracks.get(previous.get('id'))
            if track is not None:
                on_track = [sample for sample in points if track.tree.query(sample)[0] <= .45 * pitch]
                if len(on_track) >= 2 and any(dist(a, b) >= .45 * pitch for a in on_track for b in on_track):
                    return True
            # Match new crop body marks anywhere along the opening polyline rather than only discrete endpoints.
            seg_hits = [sample for sample in points
                        if min(distance_to_segment(sample, a, b) for a, b in zip(reference, reference[1:])) <= tolerance]
            return len(seg_hits) >= 2 and any(dist(a, b) >= .35 * pitch for a in seg_hits for b in seg_hits)
        for sample in points:
            if any(dist(sample, mark) <= tolerance for mark in reference):
                return True
            if not previous.get('body_points_native') and previous.get('rect_native'):
                if inside(sample, previous['rect_native']):
                    return True
        if not current.get('body_points_native') and current.get('rect_native') and previous.get('rect_native'):
            c_rect, p_rect = current['rect_native'], previous['rect_native']
            iw = max(0.0, min(c_rect[2], p_rect[2]) - max(c_rect[0], p_rect[0]))
            ih = max(0.0, min(c_rect[3], p_rect[3]) - max(c_rect[1], p_rect[1]))
            if iw > 0 and ih > 0:
                return True
        return False

    def confirm_target(self, value, target, deliveries):
        if value.get('target_id') != target:
            return {'status': 'withheld', 'reason': 'target_id_mismatch'}, []
        objects = self.inventory()
        own = next((obj for obj in objects if obj['object_id'] == target), None)
        if own is None:
            return {'status': 'withheld', 'reason': 'unknown_review_target'}, []
        wire = own['category'] == 'wire'
        raw_claims = value.get('body_sources')
        if not raw_claims and isinstance(value.get('evidence'), dict):
            raw_claims = value['evidence'].get('body_sources')
        claims = self.proposed_sources(raw_claims, deliveries)
        external = self.known_anchors() if wire and self.plan_from_committed_evidence else []
        def matches(current, previous):
            return self.agrees(current, previous, wire=wire) or self.agrees_on_anchored_span(current, previous, external)

        has_visual = any(s.get('body_points_native') or s.get('rect_native') for s in own['sources'])
        others = [mark for obj in objects if obj['object_id'] != target and obj['category'] == own['category']
                  for mark in obj['sources']]
        if not has_visual and self.admit_first_crop_body_marks:
            first_marks = [claim for claim in claims if claim['object'] == target
                           and (claim.get('body_points_native') or claim.get('rect_native'))
                           and not any(matches(claim, other) for other in others)]
            if not first_marks:
                return {'status': 'withheld', 'reason': 'no_matching_body_mark'}, []
            admitted = [{**claim, 'kind': 'reported_body_mark'} for claim in first_marks]
            self.state.sources.extend(admitted)
            return {'status': 'marked_object_confirmed', 'images': [row['observation'] for row in admitted]}, admitted
        candidates = [claim for claim in claims if claim['object'] == target and any(
            matches(claim, previous) for previous in own['sources'])]
        confirmed = [claim for claim in candidates if not any(matches(claim, other) for other in others)]
        if not confirmed:
            return {'status': 'withheld', 'reason': 'no_matching_body_mark'}, []
        # Repeat body marks establish continuity for this response. The opening marks remain the record of identity.
        return {'status': 'marked_object_confirmed', 'images': [row['observation'] for row in confirmed]}, own['sources']

    def agrees_on_anchored_span(self, current, previous, external):
        """Accept two new marks inside a previously witnessed span on one anchored instrument lead."""
        view = current['view_id']
        anchors = [row['point_native'] for row in external if row['object'] == previous['object'] and row['view_id'] == view]
        track = self.grounded_tracks.get(previous['id'])
        if not anchors or track is None or previous['view_id'] != view or previous['kind'] != 'rgb_supported_wire_mark':
            return False
        old = body_points(previous)
        if len(old) < 2:
            return False
        tolerance = .22 * self.pitches[view]
        if min(track.tree.query(anchors)[0]) > tolerance:
            return False
        marks = [point for point in current.get('body_points_native', []) if track.tree.query(point)[0] <= tolerance
                 and any(distance_to_segment(point, a, b) <= tolerance and
                         within_anchor_span(point, a, b) for a, b in zip(old, old[1:]))]
        return any(dist(a, b) >= .55 * self.pitches[view] for a in marks for b in marks)

    def review_edits(self, value, route, deliveries, *, allow_group_candidates=False, require_lead=True):
        edits = value.get('edits')
        if not isinstance(edits, list) or len(edits) > 64:
            raise ValueError('edits must be an array of at most 64 entries')
        target = route['action'].get('object_id')
        roles = set(route.get('target_roles', []))
        if not target:
            return [], {'status': 'withheld', 'reason': 'no_named_review_target', 'out_of_scope': len(edits)}
        receipt, sources = self.confirm_target(value, target, deliveries)
        evidence = value.get('evidence')
        observations = evidence.get('observations', []) if isinstance(evidence, dict) else []
        frames = {d.frame['observation']: d.frame for d in deliveries}
        allowed_types = {'hole', 'pixel', 'hole_candidates'} if allow_group_candidates else {'hole', 'pixel'}
        is_contested_holder = bool(route.get('action', {}).get('contested_hole')) and not route.get('waiting_contact')
        rejected, selected = [], []
        for number, edit in enumerate(edits, 1):
            if not isinstance(edit, dict) or edit.get('object_id') != target:
                rejected.append(number)
                continue
            operation, role = edit.get('op'), edit.get('label')
            position = edit.get('position')
            pos_type = position.get('type') if isinstance(position, dict) else None
            releasing_contested = (
                is_contested_holder
                and operation == 'set_contact'
                and role in roles
                and pos_type == 'unknown'
            )
            if (receipt['status'] != 'marked_object_confirmed'
                    or (operation == 'set_contact' and not releasing_contested and (
                        role not in roles or not isinstance(position, dict)
                        or pos_type not in allowed_types
                        or not self.own_lead(observations, target, role, sources, frames, require_lead=require_lead)))
                    or (operation != 'set_contact' and not self.package_edit(operation, edit, route, roles))):
                rejected.append(number)
                continue
            selected.append(edit)
        return selected, {**receipt, 'out_of_scope': len(rejected), 'withheld_edits': rejected}

    def own_lead(self, observations, target, role, sources, frames, *, require_lead=True):
        if not isinstance(observations, list):
            return False
        previous_marks = defaultdict(list)
        for source in sources:
            mark = source.get('lead_points_native', {}).get(role)
            if mark is not None:
                previous_marks[source['view_id']].append(mark)
        if not previous_marks:
            return True
        supported = False
        for entry in observations:
            if (not isinstance(entry, dict) or entry.get('object_id') != target
                    or entry.get('pin') != role or entry.get('status') != 'supported'):
                continue
            try:
                if not require_lead and entry.get('lead_px') is None:
                    if entry.get('som_choice_verified') or entry.get('image_id') in frames:
                        supported = True
                        continue
                frame = frames[entry.get('lead_image_id') or entry['image_id']]
                view = frame['view_id']
                nearby = previous_marks.get(view)
                lead = entry['lead_px']
                require_content(frame, lead)
                mark = to_native(geometry_frame(frame), lead)
                if nearby:
                    if min(dist(mark, previous) for previous in nearby) > .65 * self.pitches[view]:
                        return False
                    supported = True
                    continue
                # If the opening marked lead_points only in another view, verify cross-view consistency
                # rather than rejecting a valid observation in the complementary crop view.
                if hasattr(self.planner, 'bands'):
                    band_points = [pt for other_view, refs in previous_marks.items()
                                   for band in self.planner.bands(other_view, view, refs) for pt in band]
                    if band_points and min(dist(mark, pt) for pt in band_points) > 1.15 * self.pitches[view]:
                        return False
                sibling_marks = [pt for source in sources for label, pt in source.get('lead_points_native', {}).items()
                                 if label != role and source.get('view_id') == view]
                if sibling_marks and min(dist(mark, pt) for pt in sibling_marks) <= .45 * self.pitches[view]:
                    return False
                supported = True
            except INPUT_ERRORS:
                return False
        return supported

    def remember_terminal_observations(self, value, row, route, deliveries):
        if row.get('continuity', {}).get('status') == 'marked_object_confirmed':
            frames = {d.frame['observation']: d.frame for d in deliveries}
            target = route['action']['object_id']
            own = next(obj for obj in self.inventory() if obj['object_id'] == target)
            evidence = value.get('evidence')
            entries = evidence.get('observations') if isinstance(evidence, dict) else None
            for entry in entries if isinstance(entries, list) else []:
                if (not isinstance(entry, dict) or entry.get('object_id') != target
                        or entry.get('pin') not in route.get('target_roles', []) or not isinstance(entry.get('image_id'), str)):
                    continue
                frame = frames.get(entry['image_id'])
                if frame is None or not isinstance(entry.get('status'), str):
                    continue
                if entry['status'] == 'supported' and not self.own_lead([entry], target, entry['pin'], own['sources'], frames):
                    continue
                self.terminal_observations[target, entry['pin'], frame['view_id']] = entry
        return {'observations': list(self.terminal_observations.values())}

    def defer_occupied_contacts(self, edits, receipts, evidence, images):
        pins = {(obj['id'], pin['label']):pin for obj in self.state.recorded['instances'] for pin in obj['pins']}
        for receipt in receipts:
            if (receipt['errors'] != ['edit group introduces a physical hole conflict']
                    or len(receipt['edits']) != 1 or len(receipt['measurements']) != 1):
                continue
            edit = edits[receipt['edits'][0] - 1]
            key = edit.get('object_id'), edit.get('label')
            if edit.get('op') != 'set_contact' or key not in pins:
                continue
            hole = receipt['measurements'][0].get('result', {}).get('hole')
            if hole not in self.state.images.board:
                continue
            self.pending_contact_conflicts[key] = {'hole':hole, 'old_hole':pins[key].get('hole'),
                                                   'edit':edit, 'evidence':evidence, 'images':sorted(images)}

    def revisit_occupied_contacts(self):
        resolved, waiting = [], []
        for key, pending in list(self.pending_contact_conflicts.items()):
            pins = {(obj['id'], pin['label']):pin for obj in self.state.current['instances'] for pin in obj['pins']}
            if key not in pins or pins[key].get('hole') != pending['old_hole']:
                self.pending_contact_conflicts.pop(key)
                continue
            hole = pending['hole']
            blockers = [owner for owner, pin in pins.items() if owner != key and pin.get('hole') == hole]
            if blockers:
                waiting.append({'target':key, 'hole':hole, 'blocked_by':blockers})
                continue
            receipt = self.state.revise([pending['edit']], evidence=pending['evidence'],
                                        evidence_image_ids=pending['images'])[0]
            resolved.append({'target':key, 'hole':hole, 'result':receipt})
            self.pending_contact_conflicts.pop(key)
        return {'waiting':waiting, 'retried':resolved}

    def reconcile_occupied_wire(self, edits, evidence, images, route):
        """Release a contested verified lock only with independent views and an atomic two-end commit."""
        waiting = tuple(route.get('waiting_contact', ()))
        pending = self.pending_contact_conflicts.get(waiting)
        if pending is None or len(edits) != 1 or not isinstance(evidence, dict):
            return None
        edit = edits[0]
        if edit.get('op') != 'set_contact':
            return None
        ident, label = edit['object_id'], edit['label']
        visible = defaultdict(set)
        delivered_observations = evidence.get('observations')
        if not isinstance(delivered_observations, list):
            return None
        current = [entry for entry in delivered_observations if isinstance(entry, dict)
                   and (entry.get('object_id'), entry.get('pin'), entry.get('status')) == (ident, label, 'supported')]
        accepted_observations = []
        for entry in current:
            try:
                if entry['image_id'] not in images:
                    continue
                frame = self.state.frames[entry['image_id']]
                hit = self.state.images.locate(frame, entry['entry_px'])
                visible[hit['hole']].add(frame['view_id'])
                accepted_observations.append(entry)
            except INPUT_ERRORS:
                continue
        if len(visible) != 1:
            return {'status':'conflict_awaits_two_agreeing_views','observations':{str(k):sorted(v) for k,v in visible.items()}}
        hole, views = next(iter(visible.items()))
        if hole is None or hole == pending['hole'] or len(views) < 2:
            return {'status':'conflict_awaits_two_agreeing_views','observations':{str(hole):sorted(views)}}
        pins = {(obj['id'], pin['label']):pin for obj in self.state.current['instances'] for pin in obj['pins']}
        if (pins.get(waiting, {}).get('hole') != pending['old_hole']
                or pins.get((ident, label), {}).get('hole') != pending['hole']):
            return None
        locks = self.state.verified_contacts.setdefault(ident, {})
        old_lock = locks.get(label)
        if old_lock is not None and old_lock != pending['hole']:
            return None
        observations = [accepted_observations[0], *(pending['evidence'] or {}).get('observations', [])]
        confirmed = {**edit,'position':{'type':'hole','hole_id':hole}}
        locks.pop(label, None)
        try:
            receipts = self.state.revise([confirmed, pending['edit']], evidence={'observations':observations},
                                         evidence_image_ids=set(images)|set(pending['images']), require_atomic=True)
        finally:
            if old_lock is not None:
                locks[label] = old_lock
        applied = bool(receipts and receipts[0]['status'] == 'applied')
        if applied:
            locks[label] = hole
            self.pending_contact_conflicts.pop(waiting)
        return {'status':'applied' if applied else 'conflict_remains','receipts':receipts,
                'claimant':ident,'replayed_target':list(waiting),'views':sorted(views)}

    def package_edit(self, operation, edit, route, roles):
        if operation != 'replace_object' or route['route'] != 'package_geometry':
            return False
        current = next(obj for obj in self.state.recorded['instances'] if obj['id'] == edit['object_id'])
        replacement = edit.get('object')
        if not isinstance(replacement, dict) or replacement.get('category') != current['category']:
            return False
        pose = replacement.get('chip_pose')
        if replacement.get('pins') != [] or not isinstance(pose, dict):
            return False
        if not isinstance(pose.get('contacts', {}), dict):
            return False
        # The package guard checks chip pose and physical evidence. The review still has a role scope.
        if roles.intersection({'orientation', 'footprint'}):
            if pose.get('contacts', {}) != (current.get('chip_pose') or {}).get('contacts', {}):
                return False
        else:
            if 'marks' in pose and pose.get('marks') != (current.get('chip_pose') or {}).get('marks'):
                return False
            contacts = pose.get('contacts') or {}
            old = (current.get('chip_pose') or {}).get('contacts') or {}
            allowed_keys = {str(r) for r in roles}
            for r in roles:
                allowed_keys.update(str(h) for h in (route.get('candidate_holes') or {}).get(str(r), ()))
            derived = next((obj for obj in self.state.current['instances'] if obj['id'] == edit['object_id']), None)
            if derived is not None and old:
                derived_labels = {str(pin['label']) for pin in derived.get('pins', ())}
                if derived_labels and derived_labels <= {str(r) for r in roles}:
                    allowed_keys.update(str(k) for k in old.keys())
                elif (getattr(self.state, 'images', None) is not None
                      and getattr(self.state, 'frames', None) is not None
                      and hasattr(self.state.images, 'holes')):
                    from copy import deepcopy
                    from .chip_pose import derive_chip_scene
                    ctx = {'holes': self.state.images.holes, 'views': self.state.images.views, 'observations': self.state.frames}
                    _, reports = derive_chip_scene({'instances': [deepcopy(current)]}, ctx)
                    sites = reports[0].get('numbered_sites', {}) if reports else {}
                    allowed_keys.update(str(sites[str(r)]) for r in roles if str(r) in sites)
            if any(str(key) not in allowed_keys and old.get(key) != contacts.get(key)
                   for key in old.keys() | contacts.keys()):
                return False
        return True

    def display_marks(self, delivery, objects):
        frame = delivery.frame
        marks = []
        for obj in objects:
            for source in obj['sources']:
                if source['view_id'] != frame['view_id']:
                    continue
                points = [(obj['object_id'], xy) for xy in body_points(source)]
                points.extend((f'{obj["object_id"]}.{role}', xy) for role, xy in source.get('lead_points_native', {}).items())
                for label, xy in points:
                    if inside(xy, frame['rect_native']):
                        marks.append((label, to_display(frame, xy)))
        return marks

    def decorate(self, deliveries, route, prefix, *, all_objects=False):
        objects = self.inventory()
        action = (route or {}).get('action', {})
        target = action.get('object_id')
        marked = objects if all_objects else [obj for obj in objects if obj['object_id'] in {
            target, *(route or {}).get('inventory_candidates', [])}]
        withheld = set((route or {}).get('withheld_marker_ids', ()))
        if withheld:
            marked = [{**obj, 'sources': [source for source in obj['sources'] if source['id'] not in withheld]}
                      for obj in marked]
        if action.get('track_id') in self.unbound_tracks:
            ident = action['track_id']
            marked.append({'object_id': ident, 'sources': self.unbound_tracks[ident]})
        pose = (route or {}).get('to92_pose')
        if pose:
            marked = [{**obj, 'sources': [dict(source, lead_points_native={}) for source in obj['sources']]}
                      if obj['object_id'] == target else obj for obj in marked]
        records = []
        for delivery in deliveries:
            record = delivery.record()
            marks = self.display_marks(delivery, marked)
            if pose and (check := pose['by_view'].get(delivery.frame['view_id'])):
                frame = delivery.frame
                marks.extend((role[0].upper(), to_display(frame, xy)) for role, xy in check['proximal_native'].items()
                             if inside(xy, frame['rect_native']))
            if marks:
                with Image.open(delivery.path) as base:
                    image = base.convert('RGB')
                draw = ImageDraw.Draw(image)
                font = ImageFont.load_default()
                labels = set()
                for label, (x, y) in marks:
                    if self.clean_visual_marks:
                        # Micro L-tick outside the feature center keeps metallic leads & hole mouths unobstructed.
                        draw.line((x - 5, y - 5, x - 2, y - 5), fill=(0, 230, 255), width=1)
                        draw.line((x - 5, y - 5, x - 5, y - 2), fill=(0, 230, 255), width=1)
                        draw.line((x + 2, y + 5, x + 5, y + 5), fill=(0, 230, 255), width=1)
                        draw.line((x + 5, y + 2, x + 5, y + 5), fill=(0, 230, 255), width=1)
                    else:
                        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline=(0, 230, 255), width=2)
                    if label not in labels and not (self.clean_visual_marks and delivery.frame.get('display_scale', 1) > 1):
                        labels.add(label)
                        # Leave the observed feature center and surrounding metal visible.
                        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
                        bx = min(max(round(x) + 10, 0), max(image.width - (right - left) - 3, 0))
                        by = min(max(round(y) - 17, 0), max(image.height - (bottom - top) - 3, 0))
                        draw.rectangle((bx, by, bx + right - left + 2, by + bottom - top + 2), fill=(8, 38, 45))
                        draw.text((bx + 1 - left, by + 1 - top), label, fill=(237, 255, 255), font=font)
                file = delivery.path.with_name(f'{prefix}_{delivery.frame["observation"]}.png')
                image.save(file)
                record.update(marked_image=file.name, marked_sha256=sha256(file),
                              marks=[{'label': label, 'point_display': xy} for label, xy in marks])
            records.append(record)
        return records

    def request_context(self, route):
        action = (route or {}).get('action', {})
        target = action.get('object_id')
        candidates = (route or {}).get('inventory_candidates', [])
        related = {target, *candidates}
        withheld = set((route or {}).get('withheld_marker_ids', ()))
        history = [row for row in self.history if target and (row.get('observation') or {}).get('object_id') == target]
        return {'target': target, 'target_roles': (route or {}).get('target_roles', []),
                'objects': [{**obj, 'sources': [source for source in obj['sources'] if source['id'] not in withheld]}
                            for obj in self.inventory() if obj['object_id'] in related],
                'selected_physical_track': self.unbound_tracks.get(action.get('track_id'), []),
                'previous_turn': self.history[-1], 'prior_target_turns': history[-3:],
                'prior_terminal_observations': [entry for entry in self.terminal_observations.values()
                                                if entry['object_id'] in related]}
