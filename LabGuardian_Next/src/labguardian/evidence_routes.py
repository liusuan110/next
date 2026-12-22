"""Plan review observations from delivered object evidence and public geometry."""

from collections import defaultdict
from math import ceil, floor, isfinite
import re

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .electrical import INSTRUMENTS, LEGACY_DIP8
from .focus import FocusPlanner, Track
from .geometry import to_native
from .observation_impact import ConnectionImpact
from .rulers import geometry_frame, require_content
from .visual_prompting import extract_wire_colors


PACKAGES = frozenset({'ic', 'potentiometer', *LEGACY_DIP8})
UNCLEAR = frozenset({'ambiguous', 'occluded', 'unclear', 'unknown', 'passed_above', 'wrong_object'})
PAIRED_WITNESSES = frozenset({'paired_entry', 'paired_certificate', 'calibrated_contact_witness'})


def _coordinates(value, count):
    if isinstance(value, (tuple, list)) and len(value) == count and all(
        type(number) in (int, float) and isfinite(number) for number in value
    ):
        return list(value)
    return None


def _box_points(value):
    rect = _coordinates(value, 4)
    if rect is None or rect[0] >= rect[2] or rect[1] >= rect[3]:
        return []
    left, top, right, bottom = rect
    return [[left, top], [(left + right) / 2, (top + bottom) / 2], [right, bottom]]


def _inside(xy, rect):
    return rect[0] <= xy[0] < rect[2] and rect[1] <= xy[1] < rect[3]


def _intersection(rect, other):
    width = max(0, min(rect[2], other[2]) - max(rect[0], other[0]))
    height = max(0, min(rect[3], other[3]) - max(rect[1], other[1]))
    return width * height


def _area(rect):
    return (rect[2] - rect[0]) * (rect[3] - rect[1])


def _certificate_points(witness, roles):
    regions = witness.get('role_regions_native') or {}
    entries = witness.get('entry_points_native') or {}
    if not regions and not entries:
        return (_box_points(witness.get('rect_native'))
                if roles and set(witness.get('roles') or roles) <= roles else [])
    points = []
    for role in sorted(roles):
        points.extend(_box_points(regions.get(role)))
        entry = _coordinates(entries.get(role), 2)
        if entry is not None:
            points.append(entry)
    return points


def _certificate_roles(witness, eligible):
    roles = eligible.intersection(witness.get('roles') or eligible)
    if not (witness.get('role_regions_native') or witness.get('entry_points_native')):
        return roles if _certificate_points(witness, roles) else set()
    return {role for role in roles if _certificate_points(witness, {role})}


def _complementary_roles(witness, other, shared):
    local_kinds, other_kinds = witness.get('entry_kinds', {}), other.get('entry_kinds', {})
    return {role for role in shared if {local_kinds.get(role), other_kinds.get(role)} ==
            {'observed_entry', 'shaft_corroboration'}}


def _topology_relevance(witness, roles, old_holes, board):
    proposed = witness.get('role_holes') or {}
    changes = []
    for role in roles:
        old_group = board.get(old_holes.get(role))
        new_groups = {board[hole] for hole in proposed.get(role, ()) if hole in board}
        if old_group is None or not new_groups:
            changes.append(None)
        elif old_group not in new_groups:
            changes.append(True)
        else:
            changes.append(False if new_groups == {old_group} else None)
    if True in changes:
        return 'different_group'
    if changes and all(change is False for change in changes):
        return 'precision_only'
    return 'unresolved'


class ObservedTrackPlanner(FocusPlanner):
    """Reuse the calibrated color-track matcher with delivered pixels only."""

    def tracks(self, view, color):
        if view not in self.hsv:
            return []
        if color != 'black':
            return super().tracks(view, color)
        key = view, color
        if key not in self.components:
            _, saturation, value = np.moveaxis(self.hsv[view].astype(np.float32), -1, 0)
            labels, _ = ndimage.label((saturation * value <= .15 * 255 ** 2) & (value <= .41 * 255),
                                      structure=np.ones((3, 3)))
            components = []
            for index, (ry, rx) in enumerate(ndimage.find_objects(labels), 1):
                width, height = rx.stop - rx.start, ry.stop - ry.start
                if max(width, height) < 25 or max(width, height) < 1.25 * min(width, height):
                    continue
                y, x = np.nonzero(labels[ry, rx] == index)
                if not 35 <= len(x) <= .025 * labels.size:
                    continue
                points = np.column_stack((x + rx.start, y + ry.start)).astype(float)
                axis = int(np.argmax(np.ptp(points, axis=0)))
                ordered = points[np.argsort(points[:, axis], kind='stable')]
                samples = ordered[np.linspace(0, len(ordered) - 1, min(24, len(ordered))).round().astype(int)]
                components.append(Track(cKDTree(points), samples, (rx.start, ry.start, rx.stop, ry.stop)))
            self.components[key] = components
        return self.components[key]

    def dark_wire_correspondence(self, source_view, reference, target_view):
        """Match raised black insulation in both directions and return observed body pixels."""
        target = self._target_track(target_view, 'black', self.bands(source_view, target_view, reference.samples), None)
        if target is None or self._target_track(source_view, 'black', self.bands(target_view, source_view,
                                                                               target.samples), None) is not reference:
            return None
        source_core = self._dark_track_core(source_view, reference)
        target_core = self._dark_track_core(target_view, target)
        source_marks = self._raised_track_marks(source_view, target_view, source_core, target_core[0])
        target_marks = self._raised_track_marks(target_view, source_view, target_core, source_core[0])
        if source_marks is None or target_marks is None:
            return None
        return [(source_view, reference, source_marks), (target_view, target, target_marks)]

    def _dark_track_core(self, view, track):
        pixels = track.tree.data.astype(int)
        offset = pixels.min(axis=0) - 1
        local = pixels - offset
        x, y = local.T
        mask = np.zeros((max(y) + 2, max(x) + 2), dtype=bool)
        mask[y, x] = True
        interior = ndimage.distance_transform_edt(mask)[y, x]
        hole_distance = cKDTree([hole['xy'] for hole in self.images.projected[view]]).query(pixels)[0]
        pitch = self.pitches[view]
        usable = (interior >= max(2, .13 * pitch)) & (hole_distance >= .44 * pitch)
        return pixels[usable], interior[usable]

    def _raised_track_marks(self, view, other_view, core, other_pixels):
        pixels, interior = core
        if len(pixels) < 3 or len(other_pixels) < 3:
            return None
        axis = int(np.argmax(np.ptp(other_pixels, axis=0)))
        ordered = other_pixels[np.argsort(other_pixels[:, axis], kind='stable')]
        sample = ordered[np.linspace(0, len(ordered) - 1, min(40, len(ordered))).round().astype(int)]
        plane = [band for band in self.bands(other_view, view, sample, height_steps=(0,)) if len(band)]
        raised = [band for band in self.bands(other_view, view, sample, height_steps=np.arange(.5, 5, .5)) if len(band)]
        if not plane or not raised:
            return None
        pitch = self.pitches[view]
        plane_distance = cKDTree(np.concatenate(plane)).query(pixels)[0]
        raised_distance = cKDTree(np.concatenate(raised)).query(pixels)[0]
        # Require visible support at height even when other body points lie by the board.
        if np.count_nonzero((plane_distance > .40 * pitch) & (raised_distance <= .27 * pitch)) < 3:
            return None
        valid = raised_distance <= .33 * pitch
        pixels, interior = pixels[valid], interior[valid]
        axis = int(np.argmax(np.ptp(pixels, axis=0)))
        low, high = np.quantile(pixels[:, axis], (.25, .75))
        ends = [np.flatnonzero(side) for side in (pixels[:, axis] <= low, pixels[:, axis] >= high)]
        marks = [pixels[end[np.argmax(interior[end])]].tolist() for end in ends]
        return marks if np.linalg.norm(np.subtract(*marks)) >= .55 * pitch else None


class EvidenceRouter:
    """Pick the next crop. A projected position or matched ribbon never writes a pin."""

    def __init__(self, images):
        self.images = images
        self.views = images.views
        self.planner = ObservedTrackPlanner(images)
        self.holes = {view: {row['hole_id']: row['xy'] for row in locations}
                      for view, locations in images.projected.items()}

    def _anchors(self, scene, sources, frames):
        objects = {obj['id']: obj for obj in scene['instances']}
        marks = defaultdict(lambda: defaultdict(list))
        colors = defaultdict(set)
        available = defaultdict(list)
        for frame in frames.values():
            rect = _coordinates(frame.get('rect_native'), 4)
            if rect is not None:
                available[frame['view_id']].append(rect)
        for source in sources:
            ident, view = source.get('object'), source.get('view_id')
            if ident in objects and view in self.views:
                reported_points = source.get('body_points_native') if source.get('kind') == 'reported_body_mark' else None
                marks[ident][view].extend(reported_points or _box_points(source.get('rect_native')))
        for anchor in self.images.known.get('external_identity_evidence', []):
            ident, view = anchor.get('object_id'), anchor.get('view_id')
            xy = _coordinates(anchor.get('anchor_native'), 2)
            if ident in objects and xy and any(_inside(xy, rect) for rect in available.get(view, ())):
                external = anchor.get('external')
                if any(pin.get('external') == external for pin in objects[ident]['pins']) and external:
                    marks[ident][view].append(xy)
                    color = anchor.get('recorded_insulation_color')
                    if isinstance(color, str):
                        colors[ident].add(color.lower())
        return marks, colors

    def visual_support(self, scene, sources, deliveries, frames=None):
        """Return per-view cable matches measured on full view content already delivered."""
        registered = frames if frames is not None else {item.frame['observation']: item.frame for item in deliveries}
        observed = set()
        for delivery in deliveries:
            frame = delivery.frame
            view = frame['view_id']
            if registered.get(frame['observation']) != frame:
                continue
            width, height = self.views[view]['width'], self.views[view]['height']
            if frame['rect_native'] != [0, 0, width, height]:
                continue
            if view not in self.planner.hsv:
                try:
                    with Image.open(delivery.path) as image:
                        content = image.crop(frame.get('content_rect_display', (0, 0, *image.size)))
                        if content.size == (width, height):
                            self.planner.hsv[view] = np.asarray(content.convert('HSV'))
                except (OSError, ValueError):
                    continue
            if view in self.planner.hsv:
                observed.add(view)
        marks, colors = self._anchors(scene, sources, registered)
        claims = defaultdict(dict)
        for obj in scene['instances']:
            ident = obj['id']
            if obj['category'] != 'wire' or not marks.get(ident):
                continue
            if not colors[ident]:
                text = ' '.join(obj.get(key, '') for key in ('description', 'notes')
                                if isinstance(obj.get(key), str))
                colors[ident].update(extract_wire_colors(text, allowed={'black', 'red', 'orange', 'yellow', 'green', 'blue'}))
            if len(colors[ident]) != 1:
                continue
            color = next(iter(colors[ident]))
            if color not in {'black', 'red', 'orange', 'yellow', 'green', 'blue'}:
                continue
            seeds = {view: np.asarray(points) for view, points in marks[ident].items()
                     if points and view in observed}
            anchored = self.planner._match_tracks(color, seeds)
            for source, (strength, track) in anchored.items():
                claims[ident].setdefault(source, (track, {'strength': float(np.clip(.5 * strength, 0, 1)),
                                                         'kind': 'source_ribbon'}))
                for target in sorted(observed - {source}):
                    bands = self.planner.bands(source, target, track.samples)
                    prior = anchored[target][1] if target in anchored else None
                    match = self.planner._target_track(target, color, bands, prior)
                    score = float(np.clip(strength, .5, 1))
                    previous = claims[ident].get(target, (None, {}))[1]
                    if match is not None and score > previous.get('strength', 0.):
                        claims[ident][target] = (match, {'strength': score, 'kind': 'paired_ribbon_context',
                                                        'source_view': source})
        owners = defaultdict(set)
        for ident, by_view in claims.items():
            for view, (track, _) in by_view.items():
                owners[view, id(track)].add(ident)
        return {ident: {view: {**evidence, 'rect_native': list(map(int, track.bounds))}
                        for view, (track, evidence) in by_view.items() if len(owners[view, id(track)]) == 1}
                for ident, by_view in claims.items()}

    def _entry_notes(self, evidence, frames):
        notes = defaultdict(lambda: defaultdict(list))
        observations = evidence.get('observations') if isinstance(evidence, dict) else None
        if not isinstance(observations, list):
            return notes
        for row in observations:
            if not isinstance(row, dict):
                continue
            image_id = row.get('image_id')
            frame = frames.get(image_id) if isinstance(image_id, str) else None
            ident, role = row.get('object_id'), row.get('pin')
            if frame is None or not isinstance(ident, str) or not isinstance(role, str):
                continue
            status = row.get('status')
            if not isinstance(status, str):
                continue
            xy = _coordinates(row.get('entry_px'), 2)
            hole = native = None
            if status == 'supported' and xy is not None:
                try:
                    require_content(frame, xy)
                    native = to_native(geometry_frame(frame), xy)
                    hole = self.images.locate(frame, xy)['hole']
                except (ValueError, TypeError, KeyError, IndexError):
                    continue
            notes[ident][role].append((frame['view_id'], status, native, hole))
        return notes

    def _crop(self, view, local):
        width, height = self.views[view]['width'], self.views[view]['height']
        visible = [xy for xy in local if 0 <= xy[0] <= width and 0 <= xy[1] <= height]
        if not visible:
            return None
        margin = max(22, self.planner.pitches[view] * 1.35)
        points = np.asarray(visible)
        left, top = points.min(axis=0) - margin
        right, bottom = points.max(axis=0) + margin
        return [max(0, floor(left)), max(0, floor(top)), min(width, ceil(right)), min(height, ceil(bottom))]

    def ranked_routes(self, scene, sources=(), *, frames=None, evidence=None, history=(), proposal=None,
                      visual_support=None, package_hints=None, verified_contacts=None,
                      prioritize_named_connections=False, legacy=False):
        frames = frames or {}
        visual_support, package_hints = visual_support or {}, package_hints or {}
        verified_contacts = verified_contacts or {}
        marks, _ = self._anchors(scene, sources, frames)
        notes = self._entry_notes(evidence, frames)
        measured_views = {frame['view_id'] for frame in frames.values()}
        actions = []
        impact = ConnectionImpact(scene, self.images) if prioritize_named_connections else None
        for obj in scene['instances']:
            ident, kind = obj['id'], obj['category']
            if kind in INSTRUMENTS:
                continue
            hints = package_hints.get(ident, {})
            package = kind in PACKAGES
            if legacy and package and hints.get('reason') == 'nominal_mouths_under_housing_in_available_views':
                continue
            support = visual_support.get(ident, {})
            review_roles = {role for witness in support.values() for role in witness.get('review_roles', ())}
            reviewing_claimed_roles = set()
            roles = set(hints.get('unresolved_roles', ()))
            calibrated_holes, recorded_holes = defaultdict(set), {}
            witnessed, uncertain = defaultdict(list), defaultdict(set)
            locked = verified_contacts.get(ident, {})
            for pin in obj['pins']:
                label, hole = pin['label'], pin.get('hole')
                if pin.get('external') or pin.get('connection_state') == 'open' or (hole and locked.get(label) == hole):
                    roles.discard(label)
                    continue
                if not hole:
                    roles.add(label)
                elif label in review_roles:
                    roles.add(label)
                    reviewing_claimed_roles.add(label)
                if hole in self.images.board:
                    calibrated_holes[label].add(hole)
                    recorded_holes[label] = hole
                calibrated_holes[label].update(h for h in (pin.get('hole_candidates') or []) if h in self.images.board)
                for view, status, native, measured in notes[ident][label]:
                    if status in UNCLEAR or (hole and measured and measured != hole):
                        roles.add(label)
                        uncertain[label].add(view)
                    if native is not None and measured:
                        witnessed[label].append((view, native))
            numbered = obj.get('pin_identity_verified') or obj.get('numbering_derived')
            if (kind == 'ic' or kind in LEGACY_DIP8) and not numbered and hints.get('status') != 'supported':
                roles.add('orientation')
            if package and hints.get('status') == 'conflicting' and not roles:
                roles.add('orientation')
            if not roles:
                continue
            unclear_views = {view for role in roles for view in uncertain[role]}
            body = {view: list(values) for view, values in marks.get(ident, {}).items()}
            for role in sorted(roles):
                for view, point in witnessed[role]:
                    body.setdefault(view, []).append(point)
            for view, witness in support.items():
                witness_roles = set(witness.get('roles') or roles)
                if witness.get('kind') in PAIRED_WITNESSES:
                    points = _certificate_points(witness, roles.intersection(witness_roles))
                else:
                    points = _box_points(witness.get('rect_native')) if witness_roles <= roles else []
                if points:
                    body.setdefault(view, []).extend(points)
            views_seen = {view for view, values in body.items() if values and view in self.views}
            for view, camera in self.views.items():
                witness = support.get(view, {})
                view_hint = hints.get('by_view', {}).get(view, {}) if package else {}
                landmarks = [_coordinates(point, 2) for point in view_hint.get('points', [])]
                landmarks = [point for point in landmarks if point is not None]
                observed_package = set(view_hint.get('native_landmarks', ())) if view in measured_views else set()
                package_purpose = view_hint.get('purpose')
                eligible_roles = roles
                if package_purpose == 'contact_seating' and 'visible_roles' in view_hint:
                    visible_roles = roles.intersection(view_hint['visible_roles'])
                    if not visible_roles and legacy:
                        continue
                    eligible_roles = visible_roles or roles
                others = sorted(views_seen - {view}, key=lambda key: (key in unclear_views, key))
                active_roles = eligible_roles.intersection(witness.get('roles') or eligible_roles)
                witness_kind = witness.get('kind')
                if witness_kind in PAIRED_WITNESSES:
                    active_roles = _certificate_roles(witness, active_roles)
                matches = []
                for other in others:
                    proof = support.get(other, {})
                    if proof.get('kind') not in PAIRED_WITNESSES:
                        continue
                    shared = _certificate_roles(proof, active_roles)
                    if shared:
                        matches.append((other, shared, _complementary_roles(witness, proof, shared)))
                declared_source = witness.get('source_view')
                complementary_roles = set()
                if matches:
                    source, shared, complementary_roles = max(matches, key=lambda match: (len(match[2]), len(match[1])))
                    if witness_kind in PAIRED_WITNESSES:
                        active_roles = shared
                elif declared_source != view and declared_source in measured_views | views_seen:
                    source = declared_source
                else:
                    source = others[0] if others else view if view in views_seen else None
                if observed_package and source is None:
                    other_views = set(hints.get('observed_views', ())).intersection(measured_views) - {view}
                    source = min(other_views, default=view)
                raw_strength = witness.get('strength', 0)
                strength = (max(0., min(1., raw_strength))
                            if active_roles and type(raw_strength) in (int, float) and isfinite(raw_strength) else 0.)
                certified_points = _certificate_points(witness, active_roles) if witness_kind in PAIRED_WITNESSES else []
                native_certificate = bool(certified_points and strength > 0 and not package)
                if native_certificate:
                    # The other originals supply identity context. The new crop shows this view's
                    # measured path, entry and prior claim for the same role, at higher detail.
                    local = certified_points
                    needed_holes = {recorded_holes[role] for role in active_roles if role in recorded_holes}
                elif observed_package:
                    local = landmarks
                    needed_holes = {recorded_holes[role] for role in eligible_roles if role in recorded_holes}
                else:
                    local = list(body.get(view, [])) + landmarks
                    if source in body and source != view:
                        bands = self.planner.bands(source, view, body[source])
                        local.extend(xy.tolist() for band in bands for xy in band)
                    needed_holes = {hole for role in eligible_roles for hole in calibrated_holes[role]}
                local.extend(self.holes[view][hole] for hole in sorted(needed_holes) if hole in self.holes[view])
                rect = self._crop(view, local)
                if rect is None:
                    continue
                past = [item for item in history if item.get('view') == view
                        and item.get('object_id') in (None, ident) and _box_points(item.get('rect'))]
                # Permit a larger crop which adds substantial path context around an earlier close-up.
                if any(_intersection(rect, item['rect']) >= .8 * _area(rect) for item in past):
                    continue
                same_camera_enlargement = (source == view and any(
                    _intersection(rect, item['rect']) >= .8 * _area(item['rect']) for item in past))
                declared_pair = source == declared_source and source is not None and source != view
                if witness_kind in PAIRED_WITNESSES:
                    paired = native_certificate and bool(matches or same_camera_enlargement or declared_pair)
                else:
                    paired = strength > 0 and witness_kind is None and declared_pair
                entry_kinds = witness.get('entry_kinds') or {}
                observed_entry = paired and any(entry_kinds.get(role) == 'observed_entry' for role in active_roles)
                terminal_jacket_here = observed_entry and bool(active_roles.intersection(witness.get('terminal_jacket_roles', ())))
                paired_review_roles = reviewing_claimed_roles.intersection(active_roles) if paired else set()
                relevance = _topology_relevance(witness, paired_review_roles, recorded_holes, self.images.board)
                substantive_pair = paired and (relevance != 'precision_only' or bool(active_roles - paired_review_roles))
                pose = bool(landmarks and hints.get('status') in {'supported', 'estimated', 'resolved'})
                mark_detail = view_hint.get('marked_end_detail_pixels', 0) if package_purpose == 'marked_end' else 0
                mark_frontality = view_hint.get('marked_end_frontality', 0) if mark_detail else 0
                landmark_context = (bool(landmarks) and package_purpose in {'marked_end', 'contact_seating',
                                    'package_footprint', 'screw_and_footprint', 'package_seating'} and bool(hints.get('observed_views'))
                                    and bool(observed_package or (mark_detail and view in measured_views)
                                             or view not in hints['observed_views'] or
                                             source is not None and source != view))
                orientation_landmark = package_purpose == 'screw_and_footprint' and 'screw' in observed_package
                closeness = 0.
                if proposal and proposal.get('view') == view and _box_points(proposal.get('rect')):
                    closeness = _intersection(rect, proposal['rect']) / _area(rect)
                # Spend the crop on a supported connection change before refining a same-group hole.
                score = (relevance == 'different_group', substantive_pair,
                         substantive_pair and bool(paired_review_roles), pose or landmark_context,
                         paired, observed_entry, terminal_jacket_here, paired and bool(complementary_roles), pose, orientation_landmark,
                         mark_frontality, mark_detail, bool(observed_package),
                         landmark_context, strength, view not in unclear_views,
                         not past, source is not None and source != view, len(roles), closeness,
                         -_area(rect) / (camera['width'] * camera['height']))
                target_roles = sorted(active_roles if paired else eligible_roles)
                if package_purpose == 'marked_end':
                    target_roles = ['orientation']
                    question = (f'Check both ends of {ident}\'s top face for the pin-1 mark. '
                                'Report its actual image location or leave the orientation unresolved.')
                elif package_purpose == 'contact_seating':
                    question = (f'Follow {ident}\'s own leads for terminals {", ".join(target_roles)}. '
                                'Report actual entry evidence for those terminals or leave them unresolved.')
                elif package_purpose == 'package_seating':
                    target_roles = ['seating']
                    question = (f'Locate the full housing of {ident} and its lower edges against the board. '
                                'Report whether the package is visibly raised or tilted and mark the full housing. '
                                'Use whole-package evidence for this observation.')
                elif package_purpose == 'package_footprint':
                    target_roles = ['footprint']
                    question = (f'Locate the full body of {ident} across the board slot. '
                                'Resolve the footprint using its two ends and the calibrated board; leave uncertain placement unresolved.')
                elif package:
                    focus = 'full DIP8 footprint and body' if kind != 'potentiometer' else 'housing, screw and three terminals'
                    question = (f'Check {ident} at the {focus}. Use visible marks to resolve the package pose '
                                'and report actual insertion evidence for the uncertain terminals.')
                else:
                    question = (f"Follow {ident}'s own lead or body to terminals {', '.join(target_roles)}. "
                                'Use the other views to keep the lead identity and report where its metal actually enters the board.')
                measured_holes = witness.get('role_holes', {})
                hypotheses = {role: measured_holes.get(role) or calibrated_holes[role] for role in eligible_roles
                              if measured_holes.get(role) or calibrated_holes[role]}
                estimated_impact = None
                if impact is not None and not package:
                    estimated_impact = impact.summarize(ident, {role: hypotheses.get(role) for role in target_roles})
                    if observed_entry and native_certificate:
                        visible = {role: measured_holes[role] for role in active_roles
                                   if role in measured_holes and entry_kinds.get(role) == 'observed_entry'}
                        priority = impact.summarize(ident, visible)['affected_named_pair_count']
                    else:
                        priority = 0
                    estimated_impact['visible_entry_pair_count'] = priority
                    score = (priority > 0, priority, *score)
                elif impact is not None:
                    score = (False, 0, *score)
                pair_reason = 'paired_entry_evidence' if witness_kind in PAIRED_WITNESSES else 'paired_lead_ribbon'
                reason = (pair_reason if paired else 'measured_package_geometry' if pose else
                          'measure_package_landmark' if landmark_context else 'geometry_only_no_confirmed_lead_continuity')
                actions.append((score, {'action': {'object_id': ident, 'view': view, 'rect': rect, 'question': question},
                                       'target': ident, 'route': 'package_geometry' if package else 'cross_view_contact',
                                       'source_view': source, 'target_roles': target_roles, 'reason': reason,
                                       'candidate_holes': {role: sorted(holes) for role, holes in hypotheses.items()},
                                       **({'package_purpose': package_purpose} if package_purpose else {}),
                                       'requires_shared_fallback': not (paired or pose or landmark_context),
                                       'score_components': {'visual_strength': strength, 'same_lead_view_pair': paired,
                                                            'measured_package': pose, 'package_landmark_context': landmark_context,
                                                            'native_package_landmarks': sorted(observed_package),
                                                            **({'marked_end_detail_pixels': mark_detail,
                                                                'marked_end_frontality': mark_frontality} if mark_detail else {}),
                                                            'reviewing_claimed_roles': sorted(reviewing_claimed_roles),
                                                            'certified_native_crop': native_certificate,
                                                            'observed_entry_in_view': observed_entry,
                                                            **({'complementary_roles': sorted(complementary_roles)}
                                                               if paired and complementary_roles else {}),
                                                            **({'terminal_jacket_in_view': True} if terminal_jacket_here else {}),
                                                            'topology_relevance': relevance,
                                                            **({'named_connection_impact': estimated_impact}
                                                               if estimated_impact is not None else {}),
                                                            'native_crop_pixels': _area(rect),
                                                            'proposal_closeness': round(float(closeness), 4),
                                                            'same_camera_enlargement': same_camera_enlargement,
                                                            'previously_unclear': view in unclear_views,
                                                            'different_view': source is not None and source != view}}))
        return [route for _, route in sorted(actions, key=lambda entry: entry[0], reverse=True)]

    def choose(self, scene, sources=(), **kwargs):
        routes = self.ranked_routes(scene, sources, legacy=True, **kwargs)
        if not routes:
            return None
        route = dict(routes[0])
        route.pop('candidate_holes', None)
        return route
