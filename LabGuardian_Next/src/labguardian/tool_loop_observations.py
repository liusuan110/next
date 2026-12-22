"""Calibrated visual observations and package proposals for the tool loop."""

from collections import Counter, deque
from dataclasses import dataclass
from math import ceil, dist, floor, isfinite
import re
from statistics import median

import numpy as np
from PIL import Image

from . import to92_pose, trimmer
from .chip_pose import chip_review_hint, package_projection
from .contact_verifier import observed_frames, readers
from .dip8_notch import detect_marked_end
from .electrical import CATALOG
from .evidence_routes import ObservedTrackPlanner
from .focus import FocusPlanner
from .geometry import Delivery, point, project
from .jumper_geometry import JumperGeometry
from .observation_recovery import endpoint_menu, sparse_search_rulers
from .package_seating import full_view_boxes
from .passive_leads import passive_pair, supports_passive_lead_geometry
from .scope_probe import probe_review_proposal
from .tool_loop_protocol import normalize_focus_points
from .visual_prompting import (
    CHOICE_LABELS,
    build_candidate_choices,
    render_calibrated_crop_guides,
    render_candidate_marks,
    render_lead_path_ticks,
    single_wire_color,
)
from .wire_endpoints import wire_review_proposal

MAX_MARKED_HOLES = 40
_BOARD_ROWS = 'abcdefghij'
_HOLE_NAME = re.compile(r'([a-j]|top[+-]|bot[+-])(\d+)')


def _hole_parts(hole):
    label, column = _HOLE_NAME.fullmatch(hole).groups()
    return label, int(column)


def _window_holes(window, projected):
    if not isinstance(window, dict) or window.keys() != {'row', 'cols'}:
        raise ValueError('window must contain row and cols')
    row, cols = window['row'], window['cols']
    if (not isinstance(cols, list) or len(cols) != 2 or any(type(n) is not int for n in cols)
            or not 1 <= cols[0] <= cols[1]):
        raise ValueError('window.cols must contain two ordered positive integers')
    if isinstance(row, str) and re.fullmatch('[a-j](-[a-j])?', row) and row[0] <= row[-1]:
        labels = _BOARD_ROWS[_BOARD_ROWS.index(row[0]):_BOARD_ROWS.index(row[-1]) + 1]
    elif row in ('top+', 'top-', 'bot+', 'bot-'):
        labels = (row,)
    else:
        raise ValueError('window.row must be a board row, row range, or one rail name')
    return [hole for hole in projected if (parts := _hole_parts(hole))[0] in labels and cols[0] <= parts[1] <= cols[1]]


def normalize_rect(images, view_id, rect_native):
    """Validate native coordinates and round once for rendering and deduplication."""
    if not isinstance(view_id, str) or view_id not in images.views:
        raise ValueError('view_id must name a calibrated view')
    if (not isinstance(rect_native, (list, tuple)) or len(rect_native) != 4
            or any(type(value) not in (int, float) or (type(value) is float and not isfinite(value))
                   for value in rect_native)):
        raise ValueError('rect_native must contain four finite native pixel coordinates')
    left, top, right, bottom = rect_native
    view = images.views[view_id]
    if not (0 <= left < right <= view['width'] and 0 <= top < bottom <= view['height']):
        raise ValueError(f'rect_native lies outside view {view_id} or has zero area')
    return [floor(left), floor(top), ceil(right), ceil(bottom)]


def _inside(rect, xy):
    left, top, right, bottom = rect
    return left <= xy[0] < right and top <= xy[1] < bottom


def _overlaps(a, b):
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def _rect_corners(rect):
    left, top, right, bottom = rect
    return [[left, top], [left, bottom], [right, top], [right, bottom]]


def _distance_to_rect(xy, rect):
    x, y = xy
    left, top, right, bottom = rect
    return dist(xy, (min(max(x, left), right), min(max(y, top), bottom)))


@dataclass(frozen=True)
class ToolObservation:
    deliveries: tuple[Delivery, ...]
    records: tuple[dict, ...]
    result: dict
    bindings: tuple[dict, ...] = ()


class ToolObservations:
    """Read current contacts and opening witnesses without changing either."""

    def __init__(self, state, originals, public, *, geometry_guides=False, assume_board_inserted=False,
                 stable_hole_labels=False, recovery_policy='legacy', allowed_views=None,
                 contact_evidence_review=False, global_review=False, spatial_jumper_review=False, terminal_review=False):
        self.state = state
        self.images = state.images
        self.originals = originals
        self.public = public
        self.geometry_guides = geometry_guides
        self.assume_board_inserted = assume_board_inserted
        self.contact_evidence_review = contact_evidence_review
        self.global_review = global_review
        self.spatial_jumper_review = spatial_jumper_review
        self.disable_spatial_paths = False
        self.terminal_review = terminal_review
        self._jumper_geometry = None
        self.wire_assignments = {}
        self._housing_fits = {}
        self.stable_hole_labels = stable_hole_labels
        self.recovery_policy = recovery_policy
        self.allowed_views = set(self.images.views if allowed_views is None else allowed_views)
        if not self.allowed_views or not self.allowed_views <= self.images.views.keys():
            raise ValueError('allowed_views must name at least one calibrated view')
        self._wire_search_attempts = Counter()
        self._wire_track_cache = {}
        self._geometry_frames = None
        self._geometry_proofs = {}
        self._projection = None
        self._observed_tracks = None
        self._wire_evidence_cache = {}

    @property
    def projection(self):
        if self._projection is None:
            self._projection = FocusPlanner(self.images)
        return self._projection

    def _object(self, ident):
        for obj in self.state.current['instances']:
            if obj['id'] == ident:
                return obj
        raise ValueError(f'unknown object_id {ident!r}')

    def _delivery(self, step, index, view, rect):
        scale = 2 if max(rect[2] - rect[0], rect[3] - rect[1]) <= 640 else 1
        return self.images.render(f'tool_{step:03d}_{index}', view, rect, scale, compact=True)

    def _search_delivery(self, step, index, view, rect):
        return sparse_search_rulers(self._delivery(step, index, view, rect))

    def _local_rect(self, view, points, padding=1.0):
        width, height = (self.images.views[view][key] for key in ('width', 'height'))
        points = [xy for xy in points if xy is not None and 0 <= xy[0] <= width and 0 <= xy[1] <= height]
        if not points:
            return None
        xs, ys = zip(*points)
        pad = self.projection.pitches[view] * padding
        return [max(0, floor(min(xs) - pad)), max(0, floor(min(ys) - pad)),
                min(width, ceil(max(xs) + pad)), min(height, ceil(max(ys) + pad))]

    def _paired_crop(self, view, rect, target_ids):
        # Use same-object witnesses when the requested region contains that object. Projection
        # also covers the requested area near a contact outside its registered housing.
        matching_targets = {row['object'] for row in self.state.sources
                            if row['object'] in target_ids and row['view_id'] == view
                            and _overlaps(rect, row['rect_native'])}
        left, top, right, bottom = rect
        sample_points = [*_rect_corners([left, top, right - 1, bottom - 1]),
                         [(left + right - 1) / 2, (top + bottom - 1) / 2]]
        options = []
        for other in self.images.views:
            if other == view or (self.recovery_policy == 'evidence_v2' and other not in self.allowed_views):
                continue
            sources = [row for row in self.state.sources
                       if row['object'] in matching_targets and row['view_id'] == other]
            bands = self.projection.bands(view, other, sample_points)
            points = [xy for band in bands for xy in band]
            points.extend(xy for row in sources for xy in _rect_corners(row['rect_native']))
            paired_rect = self._local_rect(other, points)
            if paired_rect is not None:
                area = (paired_rect[2] - paired_rect[0]) * (paired_rect[3] - paired_rect[1])
                matches = len({row['object'] for row in sources})
                options.append((-matches, -sum(len(band) > 0 for band in bands), area, other, paired_rect))
        return min(options)[-2:] if options else None

    def inspect_region(self, step, view_id, rect_native, target_ids, paired=False):
        if self.recovery_policy == 'evidence_v2' and view_id not in self.allowed_views:
            raise ValueError('view_id is outside the allowed observation views')
        rect = normalize_rect(self.images, view_id, rect_native)
        primary = (view_id, rect)
        complement = self._paired_crop(*primary, target_ids) if paired else None
        regions = [primary, complement] if complement else [primary]
        deliveries = tuple(self._delivery(step, index, view, crop)
                           for index, (view, crop) in enumerate(regions, 1))
        records = tuple(render_calibrated_crop_guides(
            delivery, self.images.projected[delivery.frame['view_id']], 'guides') for delivery in deliveries)
        return ToolObservation(deliveries, records, {
            'image_ids': [delivery.frame['observation'] for delivery in deliveries],
            'view_id': view_id, 'rect_native': rect, 'target_ids': list(target_ids),
            'paired': complement is not None,
            'pair_status': 'delivered' if complement else 'out_of_view' if paired else 'not_requested',
        })

    def _object_holes(self, obj, view, pin, projected, *, reach=2.5):
        known = [projected[p['hole']] for p in obj['pins']
                 if (pin is None or p['label'] == pin) and p.get('hole') in projected]
        boxes = [row for row in self.state.sources if row['object'] == obj['id']
                 and (self.recovery_policy != 'evidence_v2' or row['view_id'] in self.allowed_views)]
        same_view = [row['rect_native'] for row in boxes if row['view_id'] == view]
        seeds = known.copy()
        if not same_view and not (pin and known):
            for row in boxes:
                witnesses = row.get('body_points_native') or _rect_corners(row['rect_native'])
                bands = self.projection.bands(row['view_id'], view, witnesses)
                seeds.extend(xy for band in bands for xy in band)
        if not seeds and not same_view:
            raise ValueError(f'{obj["id"]} has no localizable opening region; supply a board window')
        pitch = self.projection.pitches[view]
        distances = []
        for hole, xy in projected.items():
            near_seed = min((dist(xy, point) for point in seeds), default=float('inf'))
            near_body = min((_distance_to_rect(xy, box) for box in same_view), default=float('inf'))
            if min(near_seed, near_body) <= reach * pitch:
                # Preserve neighbors of each proposed contact before filling the menu with body-adjacent holes.
                distances.append((near_seed > 1.25 * pitch, min(near_seed, near_body), hole))
        return [hole for _, _, hole in sorted(distances)]

    def _contact_proof(self, obj, *, retain_alternatives=False):
        if not self.geometry_guides:
            return None
        passive = supports_passive_lead_geometry(obj)
        scope = obj['category'] == 'scope_probe'
        instrument = obj['category'] == 'wire' and any(pin.get('external') for pin in obj['pins'])
        if not (passive or scope or instrument):
            return None
        ident = obj['id']
        cache_key = (ident, 'independent_ends') if retain_alternatives else ident
        if cache_key not in self._geometry_proofs:
            if self._geometry_frames is None:
                self._geometry_modules, _ = readers()
                originals = self.originals
                if self.recovery_policy == 'evidence_v2':
                    originals = tuple(item for item in originals if item.frame['view_id'] in self.allowed_views
                                      and item.frame['observation'] in self.state.frames)
                self._geometry_frames = observed_frames(self.images, originals,
                                                         self._geometry_modules['trace_evidence'].Frame)
                self._geometry_holes = {row['hole_id']: np.asarray([row['center'][axis] for axis in 'xyz'], dtype=float)
                                        for row in self.images.holes}
            sources = [row for row in self.state.sources if row['object'] == ident
                       and (self.recovery_policy != 'evidence_v2' or row['view_id'] in self.allowed_views)]
            frames, holes = self._geometry_frames, self._geometry_holes
            if passive:
                proof = passive_pair(obj, sources, frames, {hole: world for hole, world in holes.items()
                                                           if hole[0] in _BOARD_ROWS},
                                     self.images, self.projection, self._geometry_modules,
                                     allow_projected_overhead_seed=True,
                                     assume_board_inserted=self.assume_board_inserted,
                                     retain_alternatives=retain_alternatives)
                kind = 'passive_lead_geometry'
            elif scope:
                proof = probe_review_proposal(sources, frames, holes, self.projection,
                                              self._geometry_modules['trace_evidence'],
                                              assume_board_inserted=self.assume_board_inserted,
                                              measure_tip=self.terminal_review)
                if (self.terminal_review and not any(c['unique_axis'] for c in proof.get('pair', ()))
                        and sum(o['category'] == 'scope_probe' for o in self.state.current['instances']) == 1):
                    # A cropped handle can bias its slope. Refit whole silhouettes on the
                    # originals without changing the sealed body marks or consulting S0.
                    from .physical_inventory import probe_barrel
                    fit = probe_barrel(sources, frames, self.images, self.projection)
                    if fit:
                        hole, marks = fit
                        refit = [dict(observation=obs, rect_native=marks[v][0], body_points_native=marks[v][1].tolist())
                                 for v, obs in self._available_originals().items() if v in marks]
                        alternative = probe_review_proposal(refit, frames, holes, self.projection,
                            self._geometry_modules['trace_evidence'], assume_board_inserted=True, measure_tip=True)
                        for candidate in alternative.get('pair', ()):
                            if candidate['hole'] == hole and candidate['unique_axis']:
                                proof['barrel_refit'] = refit
                                proof['status'] = 'probe_axis_projected'
                                proof['pair'] = [candidate, *(c for c in proof.get('pair', ()) if c['hole'] != hole)]
                kind = 'probe_tip_geometry'
            else:
                proof = wire_review_proposal(obj, sources, frames, holes, self.images, self.projection,
                                             self._geometry_modules,
                                             assume_board_inserted=self.assume_board_inserted,
                                             retain_terminal_evidence=self.contact_evidence_review,
                                             cross_check_public_entries=self.global_review,
                                             retain_measurements=self.terminal_review)
                kind = 'external_wire_trace'
            self._geometry_proofs[cache_key] = {'kind': kind, **proof}
        return self._geometry_proofs[cache_key]

    def _entry_search(self, obj, view_id, step, proof):
        if self.recovery_policy == 'evidence_v2':
            return self._entry_search_v2(obj, view_id, step, proof)
        entries = [entry for entry in self.images.known.get('external_identity_evidence', [])
                   if entry['object_id'] == obj['id'] and entry.get('anchor_native')]
        if not entries:
            return None
        candidate_rows = (proof or {}).get('pair', [])
        measured = {obs for row in candidate_rows for obs in row.get('native_paths', {})}
        has_body = any(row['object'] == obj['id'] for row in self.state.sources)
        if candidate_rows and has_body and (len(measured) >= 2 or (proof or {}).get('insulation_color') != 'black'):
            return None
        entry = next((row for row in entries if row['view_id'] == view_id), entries[0])
        reference = self.images.projected[entry['view_id']]
        near = min(reference, key=lambda row: dist(row['xy'], entry['anchor_native']))
        columns = sorted({_hole_parts(row['hole_id'])[1] for row in reference})
        split = columns[len(columns) // 2]
        bounds = [columns[0], split] if _hole_parts(near['hole_id'])[1] <= split else [split, columns[-1]]
        projected = self.images.projected[view_id]
        points = [row['xy'] for row in projected if bounds[0] <= _hole_parts(row['hole_id'])[1] <= bounds[1]]
        if entry['view_id'] == view_id:
            points.append(entry['anchor_native'])
        rect = self._local_rect(view_id, points, padding=1.7)
        if rect is None:
            return None
        delivery = self._delivery(step, 1, view_id, rect)
        record = render_calibrated_crop_guides(delivery, projected, 'entry_search')
        rail_marks = []
        roles = [pin['label'] for pin in obj['pins'] if not pin.get('external')]
        for row in projected:
            hole = row['hole_id']
            rail, col = _hole_parts(hole)
            if rail in ('top+', 'top-', 'bot+', 'bot-') and bounds[0] <= col <= bounds[1] and _inside(rect, row['xy']):
                badge = f'{"T" if rail.startswith("top") else "B"}{rail[-1]}{col}'
                rail_marks.append({'choice_id': badge, 'hole_id': hole, 'object_id': obj['id'], 'eligible_roles': roles,
                                   'view_id': view_id, 'point_native': row['xy'],
                                   'mark_color': '#ff7777' if rail.endswith('+') else '#59b8ff'})
        record, rendered = render_candidate_marks(delivery, rail_marks, 'entry_rails', base_record=record)
        record.pop('candidate_choices', None)
        return ToolObservation((delivery,), (record,), {
            'image_ids': [delivery.frame['observation']], 'object_id': obj['id'],
            'choices': {mark['choice_id']: mark['hole_id'] for mark in rendered}, 'paired': False,
            'view_id': view_id, 'scope': 'entry_half_board', 'board_search': {'cols': bounds, 'includes_rails': True,
                'public_entry_view': entry['view_id'], 'public_entry_native': entry['anchor_native'],
                'trace_end_hypotheses': [row['hole'] for row in candidate_rows],
                'instruction': 'Follow the named cable to an endpoint; a stopped trace may be mid-wire. '
                               'Copy its printed rail badge (for example B-7) to choice_id, or magnify a short rail window.'},
        }, tuple(rendered))

    def _wire_observation(self, obj, view_id, step, context_points, seeds, labels, *, scope, details):
        """Deliver endpoint detail and clean context together; proposals never establish contacts."""
        projected = {row['hole_id']: row['xy'] for row in self.images.projected[view_id]}
        holes = endpoint_menu(projected, seeds, self.projection.pitches[view_id])
        context_points = [*context_points, *(projected[hole] for hole in holes)]
        context_rect = self._local_rect(view_id, context_points, padding=2.0)
        if context_rect is None:
            context_rect = self._local_rect(view_id, list(projected.values()), padding=1.0)
        local_rect = self._local_rect(view_id, [projected[hole] for hole in holes], padding=1.7) if holes else None
        regions = [local_rect or context_rect]
        if local_rect and any(not _inside(local_rect, point) for point in context_points):
            regions.append(context_rect)
        deliveries, records, bindings = [], [], []
        for index, rect in enumerate(regions, 1):
            delivery = self._search_delivery(step, index, view_id, rect)
            record = delivery.record()
            if index == 1 and holes:
                marks = [{'choice_id': hole, 'hole_id': hole, 'object_id': obj['id'], 'eligible_roles': labels,
                          'view_id': view_id, 'point_native': projected[hole], 'mark_color': '#1595aa'}
                         for hole in holes]
                record, bindings = render_candidate_marks(delivery, marks, 'wire_candidates')
                record.pop('candidate_choices', None)
            deliveries.append(delivery)
            records.append(record)
        return ToolObservation(tuple(deliveries), tuple(records), {
            'image_ids': [item.frame['observation'] for item in deliveries], 'object_id': obj['id'],
            'choices': {row['choice_id']: row['hole_id'] for row in bindings}, 'eligible_pins': labels,
            'paired': False, 'view_id': view_id, 'scope': scope, 'candidate_limit': 12,
            'unmarked_holes_exist': True,
            'proposal': {'kind': 'public_wire_search', 'actual_contacts_established': False,
                         'endpoint_hypotheses': list(dict.fromkeys(seeds)), **details},
            'instruction': 'Follow this wire continuously to each metal endpoint. The sparse marks are hypotheses, '
                           'not confirmed contacts; a trace may stop mid-wire. Main-board holes and rails are equally '
                           'possible. Submit a visible hole_id, or its printed choice_id. If the endpoint is outside '
                           'the detail, use the accompanying context or request a broader window or another allowed view.',
        }, tuple(bindings))

    def _entry_search_v2(self, obj, view_id, step, proof):
        entries = [entry for entry in self.images.known.get('external_identity_evidence', [])
                   if entry['object_id'] == obj['id'] and entry.get('anchor_native')
                   and entry['view_id'] in self.allowed_views]
        if not entries:
            return None
        entry = next((row for row in entries if row['view_id'] == view_id), entries[0])
        reference = self.images.projected[entry['view_id']]
        near = min(reference, key=lambda row: dist(row['xy'], entry['anchor_native']))
        columns = sorted({_hole_parts(row['hole_id'])[1] for row in reference})
        split = columns[len(columns) // 2]
        bounds = [columns[0], split] if _hole_parts(near['hole_id'])[1] <= split else [split, columns[-1]]
        attempt = self._wire_search_attempts[obj['id'], view_id] + 1
        self._wire_search_attempts[obj['id'], view_id] = attempt
        if attempt > 1:
            bounds = [columns[0], columns[-1]]
        points = [row['xy'] for row in self.images.projected[view_id]
                  if bounds[0] <= _hole_parts(row['hole_id'])[1] <= bounds[1]]
        if entry['view_id'] == view_id:
            points.append(entry['anchor_native'])
        seeds = [row['hole'] for row in (proof or {}).get('pair', [])]
        if self.terminal_review and proof:
            # Do not center a tight zoom on a broken stretch of insulation.
            measured = proof.get('measurements', proof.get('pair', ()))
            seeds = [row['hole'] for row in measured if any(hit['kind'] != 'jacket_end'
                     for hit in row.get('terminal_evidence', ()))]
            if not seeds:
                points.extend(xy for row in measured for xy in row.get('native_paths', {}).get(
                    self._available_originals().get(view_id), ()))
        labels = [pin['label'] for pin in obj['pins'] if not pin.get('external')]
        return self._wire_observation(obj, view_id, step, points, seeds, labels,
            scope='entry_endpoint_search' if seeds else 'entry_board_search', details={
                'status': (proof or {}).get('status', 'endpoint_not_localized'),
                'public_entry_view': entry['view_id'], 'public_entry_native': entry['anchor_native'],
                'context_columns': bounds, 'search_attempt': attempt})

    def _wire_recovery_search(self, obj, view_id, step, pin, window):
        """Grow beyond a body box using delivered witnesses and same-view RGB tracks only."""
        labels = [p['label'] for p in obj['pins'] if not p.get('external')]
        if pin is not None:
            if pin not in labels:
                raise ValueError('pin must be a board-side label of object_id')
            labels = [pin]
        if not labels:
            raise ValueError('object_id has no board-side pins')
        projected = {row['hole_id']: row['xy'] for row in self.images.projected[view_id]}
        pitch = self.projection.pitches[view_id]
        context, tracks, sources, color, source_views = self._wire_tracks(obj, view_id)
        matching_track_count = len(tracks)
        tracks = tracks[:3]
        seeds = []
        for _, track, _ in tracks:
            context.extend(track.samples.tolist())
            for end in (track.samples[0], track.samples[-1]):
                hole = min(projected, key=lambda h: dist(projected[h], end))
                if dist(projected[hole], end) <= 1.5 * pitch:
                    seeds.append(hole)
        if not context:
            for row in sources:
                corners = _rect_corners(row['rect_native'])
                if row['view_id'] == view_id:
                    context.extend(corners)
                else:
                    context.extend(list(xy) for band in self.projection.bands(row['view_id'], view_id, corners) for xy in band)
        attempt = self._wire_search_attempts[obj['id'], view_id] + 1
        self._wire_search_attempts[obj['id'], view_id] = attempt
        expanded = window == {} or attempt > 1 or not context
        if expanded:
            context = list(projected.values())
        elif not tracks:
            # A mark on a wire body is not an endpoint. Preserve enough surrounding board to follow it.
            rect = self._local_rect(view_id, context, padding=4.0)
            context = _rect_corners(rect) if rect else list(projected.values())
        return self._wire_observation(obj, view_id, step, context, seeds, labels,
            scope='expanded_wire_search' if expanded else 'wire_body_search', details={
                'status': 'track_end_hypotheses' if seeds else 'endpoint_not_localized',
                'witness_views': sorted(source_views), 'rgb_view': view_id if tracks else None,
                **({'registered_color_hint': color} if self.contact_evidence_review and color else {}),
                'track_candidates': len(tracks), 'matching_track_count': matching_track_count,
                'omitted_track_candidates': max(0, matching_track_count - len(tracks)),
                'search_attempt': attempt})

    def _wire_tracks(self, obj, view_id):
        key = obj['id'], view_id
        if key in self._wire_track_cache:
            context, tracks, sources, color, source_views = self._wire_track_cache[key]
            return list(context), tracks, sources, color, source_views
        pitch = self.projection.pitches[view_id]
        sources = [row for row in self.state.sources if row['object'] == obj['id']
                   and row['view_id'] in self.allowed_views and row.get('observation') in self.state.frames]
        groups = {}
        for row in sources:
            marks = row.get('body_points_native') or []
            if len(marks) < 2 or max(dist(a, b) for a in marks for b in marks) < .15 * self.projection.pitches[row['view_id']]:
                continue
            group = [[xy] for xy in marks] if row['view_id'] == view_id else self.projection.bands(row['view_id'], view_id, marks)
            if all(len(band) for band in group):
                groups.setdefault(row['view_id'], []).append(group)
        context = [list(xy) for entries in groups.values() for group in entries for band in group for xy in band]
        colors = {'red', 'orange', 'yellow', 'green', 'blue'}
        if self.global_review:
            colors.add('black')
        color = single_wire_color(obj, include_id=False, include_visual_notes=self.contact_evidence_review, allowed=colors)
        tracks = []
        if color and groups:
            planner = self._track_planner() if self.global_review else self.projection
            for track in planner.tracks(view_id, color):
                compatible = {view: min(max(float(min(track.tree.query(band)[0])) for band in group)
                                        for group in entries) for view, entries in groups.items()}
                support = min(compatible.values())
                if support <= .8 * pitch:
                    tracks.append((support, track, sorted(view for view, gap in compatible.items()
                                                          if gap <= .8 * pitch)))
            tracks.sort(key=lambda row: row[0])
        self._wire_track_cache[key] = tuple(context), tracks, sources, color, sorted(groups)
        return context, tracks, sources, color, sorted(groups)

    def _track_planner(self):
        if self._observed_tracks is None:
            self._observed_tracks = ObservedTrackPlanner(self.images)
        for delivery in self.originals:
            frame = delivery.frame
            view = frame['view_id']
            if (view not in self.allowed_views or view in self._observed_tracks.hsv
                    or self.state.frames.get(frame['observation']) != frame):
                continue
            with Image.open(delivery.path) as image:
                content = image.crop(frame['content_rect_display'])
                self._observed_tracks.hsv[view] = np.asarray(content.convert('HSV'))
        return self._observed_tracks

    @staticmethod
    def _continuous_route(track):
        pixels = set(map(tuple, track.tree.data.astype(int).tolist()))
        first, last = (tuple(point) for point in track.samples[[0, -1]].astype(int).tolist())
        prior = {first: None}
        queue = deque([first])
        while queue and last not in prior:
            x, y = current = queue.popleft()
            for dx, dy in ((-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                point = x + dx, y + dy
                if point in pixels and point not in prior:
                    prior[point] = current
                    queue.append(point)
        if last not in prior:
            return []
        route = []
        while last is not None:
            route.append(last)
            last = prior[last]
        return route[::-1]

    def _available_originals(self):
        return {item.frame['view_id']: item.frame['observation'] for item in self.originals
                if item.frame['view_id'] in self.allowed_views
                and self.state.frames.get(item.frame['observation']) == item.frame}

    def jumper_geometry(self):
        planner = self._track_planner()
        if self._jumper_geometry is None:
            self._jumper_geometry = JumperGeometry(planner)
        return self._jumper_geometry

    def housing_fit(self, views):
        key = tuple(sorted(views))
        if key not in self._housing_fits:
            self._housing_fits[key] = trimmer.estimate(
                self.public, observed_views=key, anchored_only=False, check_seating=True)
        return self._housing_fits[key]

    def jumper_housing_conflict(self, ident):
        """Independently check a trimmer claiming a measured jumper seat."""
        if not self.spatial_jumper_review or not self.assume_board_inserted:
            return None
        bodies = [o for o in self.state.current['instances'] if o['category'] == 'potentiometer']
        frames = self._available_originals()
        if len(bodies) != 1 or bodies[0]['id'] != ident or len(frames) < 2:
            return None
        fit = self.housing_fit(frames)
        if (not trimmer.unique_geometry_association(fit)
                or fit.get('seating', {}).get('status') != 'seated_geometry_supported'):
            return None
        sources = [s for s in self.state.sources if s.get('observation') in self.state.frames]
        regions = trimmer.matching_regions(fit, ident, sources)
        return {'fit': fit, 'regions': regions, 'frames': frames}

    def registered_paths(self):
        """Reuse only the assigned 3D paths from delivered originals. No new measurements."""
        available = tuple(sorted(self._available_originals()))
        if self.disable_spatial_paths or not self.spatial_jumper_review or not self.assume_board_inserted:
            return
        for (color, views), bindings in self.wire_assignments.items():
            if views != available:
                continue
            candidates = self.jumper_geometry().candidates(color)
            for owner, (index, support) in bindings.items():
                obj = self._object(owner)
                if (obj['category'] != 'wire' or len(obj['pins']) != 2 or any(
                        p.get('external') or p.get('connection_state') == 'open' for p in obj['pins'])):
                    continue
                path, _ = candidates[index]
                yield owner, {**path, **support}

    def registered_dip8(self, obj):
        """Measure a numbered footprint before review, using the original body observations."""
        if (not self.assume_board_inserted or obj.get('package') != 'DIP8'
                or obj['category'] != 'ic' or len(obj['pins']) != 8
                or any(p.get('external') or p.get('connection_state') == 'open' for p in obj['pins'])):
            return None
        available = self._available_originals()
        if set(available) != set(self.images.views):
            return None
        sources = [s for s in self.state.sources if s['object'] == obj['id']
                   and available.get(s['view_id']) == s['observation']]
        boxes = full_view_boxes(sources, obj['id'], self.state.frames, self.images.views)
        if len(boxes) < 2:
            return None
        # Silhouette and notch can be visible in different cameras. Once the body
        # is fitted, sample the end marks on every delivered, allowed original.
        report, _, _ = self._chip_pose(obj, boxes, sources, notch_views=available)
        holes = report.get('nominal_holes') or {}
        if (report['status'] != 'body_projection_supported' or not report.get('marked_end')
                or set(holes) != {p['label'] for p in obj['pins']} or len(set(holes.values())) != 8):
            return None
        return {**report, 'views': sorted(boxes), 'notch_views_examined': sorted(available),
                'actual_contacts_established': False}

    def wire_evidence(self, object_id):
        """Return wire evidence by camera before associating it with editable pin roles."""
        obj = self._object(object_id)
        if any(pin.get('external') for pin in obj['pins']):
            proof = self._contact_proof(obj) or {}
            return {**({'kind': 'external_lead'} if self.global_review else {}),
                    'terminals': [{'hole': row['hole'], 'observations': row.get('terminal_evidence', [])}
                                  for row in proof.get('measurements', proof.get('pair', ()))]}
        spatial = (self.spatial_jumper_review and not self.disable_spatial_paths
                   and self.global_review and self.assume_board_inserted
                   and len(obj['pins']) == 2 and all(pin.get('connection_state') != 'open' for pin in obj['pins']))
        available = tuple(sorted(self._available_originals()))
        registered = [row for row in self.state.sources if row['view_id'] in self.allowed_views
                      and row.get('observation') in self.state.frames and (spatial or row['object'] == object_id)]
        signature = (object_id, available, tuple((row['object'], row['view_id'], tuple(row['rect_native']),
                                                  tuple(map(tuple, row.get('body_points_native') or ())))
                                                 for row in registered))
        if self.global_review and signature in self._wire_evidence_cache:
            return self._wire_evidence_cache[signature]
        pairs = []
        for view in sorted(self.allowed_views):
            _, tracks, _, color, _ = self._wire_tracks(obj, view)
            if not self.global_review and len(tracks) != 1:
                continue
            pitch = self.projection.pitches[view]
            positions = {row['hole_id']: row['xy'] for row in self.images.projected[view]}
            for _, track, identity_views in tracks:
                if (view not in identity_views or len(identity_views) < 2
                        or dist(track.samples[0], track.samples[-1]) < 2 * pitch):
                    continue
                ends = [min((dist(xy, tip) / pitch, hole) for hole, xy in positions.items())
                        for tip in (track.samples[0], track.samples[-1])]
                if max(gap for gap, _ in ends) > .80 or ends[0][1] == ends[1][1]:
                    continue
                row = {'holes': sorted(hole for _, hole in ends), 'view': view,
                       'end_offsets_pitches': [round(gap, 3) for gap, _ in sorted(ends, key=lambda x: x[1])],
                       'identity_views': identity_views}
                if self.global_review:
                    planner = self._track_planner()
                    matched = []
                    for side in set(identity_views) - {view}:
                        if color == 'black':
                            if planner.dark_wire_correspondence(view, track, side):
                                matched.append(side)
                        else:
                            target = planner._target_track(side, color, planner.bands(view, side, track.samples), None)
                            if target is not None and planner._target_track(
                                    view, color, planner.bands(side, view, target.samples), None) is track:
                                matched.append(side)
                    route = self._continuous_route(track)
                    if not route:
                        continue
                    row.update(path_native=route, path_order_holes=[hole for _, hole in ends],
                               bidirectional_witness_views=sorted(matched), color=color)
                pairs.append(row)
        result = {**({'kind': 'board_jumper'} if self.global_review else {}), 'pairs': pairs}
        if spatial and color and len(available) >= 2:
            geometry = self.jumper_geometry()
            planner = geometry.planner
            # Object marks on a crossing component are not competing wire
            # identities. Unknown-color leads remain possible rivals.
            competitors = {other['id'] for other in self.state.current['instances']
                           if other['category'] == 'wire' and other['id'] != object_id
                           and single_wire_color(other, include_id=False, include_visual_notes=True)
                           in (None, color)}
            rivals = [row for row in registered if row['object'] in competitors]
            own = [row for row in registered if row['object'] == object_id]
            if set(planner.hsv) == set(available):
                entries = self.images.known.get('external_identity_evidence', ())
                unique = not competitors and not any(e.get('recorded_insulation_color') == color for e in entries)
                # A projected mark is a pointer, not a second vote for its own path.
                bindings = self.wire_assignments.get((color, available), {})
                if object_id in bindings:
                    index, support = bindings[object_id]
                    path, _ = geometry.candidates(color)[index]
                    result['spatial_pairs'] = [{**path, **support}]
                else:
                    reserved = {index for index, _ in bindings.values()}
                    result['spatial_pairs'] = geometry.match(
                        color, own, rivals, unique_color=unique, reserved=reserved)
                if not result['spatial_pairs']:
                    overlap = geometry.external_overlap(color, own, entries)
                    if overlap:
                        result['external_overlap'] = overlap
        if self.global_review:
            self._wire_evidence_cache[signature] = result
        return result

    def _passive_corridor(self, obj, view, projected, pool, guided, proof):
        if obj['category'] not in ('resistor', 'capacitor', 'polarized_capacitor'):
            return pool
        pitch = self.projection.pitches[view]
        rows = [row for row in self.state.sources if row['object'] == obj['id'] and row['view_id'] == view]
        if not rows:
            return pool
        left, top, right, bottom = rows[0]['rect_native']
        center = np.array([(left + right) / 2, (top + bottom) / 2])
        sites = [row['hole'] for side in (proof or {}).get('sides', []) for row in side[:2]
                 if row['hole'] in projected]
        if guided and len(guided) == 2:
            first, second = [np.asarray(projected[hole]) for hole in guided]
            axis = second - first
        else:
            axis = np.array([1., 0.]) if right - left >= bottom - top else np.array([0., 1.])
        norm = np.linalg.norm(axis)
        if norm < 1:
            return pool
        along = axis / norm
        across = np.array([-along[1], along[0]])
        displacement = {hole: np.asarray(projected[hole]) - center for hole in pool}
        half_span = (abs(along[0]) * (right - left) + abs(along[1]) * (bottom - top)) / 2
        halves = ([], [])
        for hole, offset in displacement.items():
            advance, width = float(offset @ along), abs(float(offset @ across))
            if abs(advance) > half_span + 3 * pitch or width > 1.25 * pitch:
                continue
            # Favor the ends of the body and its lead corridor over holes beneath the body.
            rank = abs(abs(advance) - (half_span + pitch)) + 1.35 * width
            halves[advance >= 0].append((rank, hole))
        near = [hole for part in halves for _, hole in sorted(part)[:6]]
        return list(dict.fromkeys([*guided, *sites, *near]))[:12] or pool[:12]

    def _marked_scope(self, obj, view_id, primary, pin=None, window=None):
        if self.global_review:
            obj = {**obj, 'pins': [{**item, 'hole': None} for item in obj['pins']]}
        labels = [p['label'] for p in obj['pins'] if not p.get('external')]
        if pin is not None:
            if pin not in labels:
                raise ValueError('pin must be a board-side label of object_id')
            labels = [pin]
        if not labels:
            raise ValueError('object_id has no board-side pins')
        proof = self._contact_proof(obj)
        guided = {row['hole']: row for row in (proof or {}).get('pair', []) if row['hole'] in primary}
        if window is None:
            if guided:
                reach = 1.35 * self.projection.pitches[view_id]
                neighbors = [hole for hole, xy in primary.items()
                             if any(dist(xy, primary[site]) <= reach for site in guided)]
                known = [row['hole'] for row in obj['pins'] if row.get('hole') in primary]
                pool = list(dict.fromkeys([*guided, *known, *neighbors]))
            else:
                pool = self._object_holes(obj, view_id, pin, primary)
            if self.geometry_guides and self.assume_board_inserted:
                pool = self._passive_corridor(obj, view_id, primary, pool, guided, proof)
        elif window == {}:
            # An incomplete named window falls back to an expanded object neighborhood.
            near = self._object_holes(obj, view_id, pin, primary, reach=3.5)
            pool = list(dict.fromkeys([*guided, *near]))[:MAX_MARKED_HOLES]
        elif isinstance(window, (list, tuple)):
            rect = normalize_rect(self.images, view_id, window)
            cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
            inside = [hole for hole, xy in primary.items() if _inside(rect, xy)]
            inside.sort(key=lambda hole: (hole not in guided, dist(primary[hole], (cx, cy)), _hole_parts(hole)))
            pool = inside if self.stable_hole_labels else inside[:MAX_MARKED_HOLES]
        else:
            pool = _window_holes(window, primary)
            if len(pool) > MAX_MARKED_HOLES and not self.stable_hole_labels:
                raise ValueError(f'window contains {len(pool)} holes; narrow it to {MAX_MARKED_HOLES} or fewer')
        if not pool:
            raise ValueError('no calibrated holes in this scope; choose a nearby board window')
        return labels, pool, proof, guided

    def _marked_support(self, guided):
        measured_views = {obs: frame.metadata['view_id'] for obs, frame in (self._geometry_frames or {}).items()}
        mouth_views = {
            hole: list(dict.fromkeys(measured_views[obs] for obs in row['points'])) for hole, row in guided.items()
        }
        jacket_views = {
            hole: {measured_views[obs]: path for obs, path in row.get('native_paths', {}).items()}
            for hole, row in guided.items()
        }
        return mouth_views, jacket_views

    def _guide_paths(self, view, guided, jacket_views, projected):
        camera = self.images.views[view]['camera']
        paths = [[project(dict(zip('xyz', point, strict=True)), camera) for point in row['world_path']]
                 for hole, row in guided.items() if hole in projected and 'world_path' in row]
        paths.extend(traces[view] for hole, traces in jacket_views.items() if view in traces and hole in projected)
        return [path for path in paths if all(xy is not None for xy in path)]

    def _marked_proposal(self, proof, choices, mouth_views, jacket_views, views, guided_images):
        proposal = {'kind': proof['kind'], 'status': proof['status'], 'actual_contacts_established': False,
                    'choice_ids': list(choices), 'guided_images': guided_images,
                    'mouth_views_by_choice': {key: mouth_views[hole] for key, hole in choices.items()}}
        if any(jacket_views.values()):
            proposal['jacket_views_by_choice'] = {key: list(jacket_views[hole]) for key, hole in choices.items()}
        visible = Counter(view for hole in choices.values() for view in mouth_views[hole])
        jackets = Counter(view for hole in choices.values() for view in jacket_views[hole])
        paths = Counter()
        if self.assume_board_inserted:
            by_hole = {row['hole']: row.get('path_observations', []) for row in proof.get('pair', [])}
            path_views = {key: [self._geometry_frames[obs].metadata['view_id'] for obs in by_hole[hole]]
                          for key, hole in choices.items()}
            paths.update(view for observed in path_views.values() for view in observed)
            if paths:
                proposal['path_views_by_choice'] = path_views
        alternate = (visible.keys() | jackets.keys() | paths.keys()) - set(views) - {self.projection.top}
        if alternate:
            proposal['suggested_side_view'] = min(alternate,
                key=lambda view: (-visible[view], -(jackets[view] + paths[view]), view))
        return proposal

    @staticmethod
    def _unseen_jacket_views(proof, primary, mouth_views, jacket_views):
        if not proof or proof['kind'] != 'external_wire_trace' or proof['status'] != 'jacket_end_only':
            return Counter()
        return Counter(view for hole, traces in jacket_views.items()
                       if not mouth_views[hole] and primary not in traces for view in traces)

    def _marked_views(self, primary, projection, holes, mouth_support, jacket_support, paired, unseen):
        views = [primary]
        if self.recovery_policy == 'evidence_v2':
            projection = {view: rows for view, rows in projection.items() if view in self.allowed_views}
        if (paired is None and self.geometry_guides and not self.assume_board_inserted
                and primary == self.projection.top and unseen):
            alternate = [view for view in unseen if view != primary and projection[view].keys() & set(holes)]
            if alternate:
                side = max(alternate, key=lambda view: (unseen[view], mouth_support[view], view))
                return [primary, side], 'off_axis_jacket_end'
        if paired:
            other = max((view for view in projection if view != primary),
                        key=lambda view: (unseen[view], mouth_support[view], jacket_support[view],
                                          len(projection[view].keys() & set(holes)), view != self.projection.top),
                        default=None)
            if other is not None and projection[other].keys() & set(holes):
                views.append(other)
                return views, 'requested'
        return views, None

    def inspect_marked_holes(self, step, view_id, object_id=None, pin=None, window=None, paired=None, target_ids=None,
                             comparison_holes=()):
        """Deliver calibrated choices for the requested objects from an observed camera."""
        recovery = self.recovery_policy == 'evidence_v2'
        neutral_comparison = recovery and bool(comparison_holes)
        if recovery and view_id not in self.allowed_views:
            raise ValueError('view_id is outside the allowed observation views')
        if recovery and isinstance(window, dict) and set(window) < {'row', 'cols'}:
            window = {}
        if target_ids is not None:
            return self._inspect_grouped_holes(step, view_id, target_ids, paired)
        obj = self._object(object_id)
        if (self.geometry_guides and self.assume_board_inserted and
                (window is None if recovery else not window) and not paired and not comparison_holes
                and obj['category'] == 'wire' and any(p.get('external') for p in obj['pins'])):
            fallback = self._entry_search(obj, view_id, step, self._contact_proof(obj))
            if fallback is not None:
                return fallback
        if (recovery and obj['category'] == 'wire' and (window is None or window == {})
                and not paired and not comparison_holes):
            return self._wire_recovery_search(obj, view_id, step, pin, window)
        projected = {view: {row['hole_id']: row['xy'] for row in rows}
                     for view, rows in self.images.projected.items()}
        labels, pool, proof, guided = self._marked_scope(obj, view_id, projected[view_id], pin, window)
        if comparison_holes:
            positions = projected[view_id]
            preferred = [hole for hole in comparison_holes if hole in positions]
            reach = 1.35 * self.projection.pitches[view_id]
            neighbors = [hole for hole in pool if any(dist(positions[hole], positions[focus]) <= reach
                                                      for focus in preferred)]
            pool = list(dict.fromkeys([*preferred, *neighbors]))
        candidate_limit = 12 if recovery and obj['category'] == 'wire' else MAX_MARKED_HOLES
        wide_context = self.stable_hole_labels and bool(window) and len(pool) > candidate_limit
        if wide_context:
            ordered = sorted(pool, key=_hole_parts)
            selected = [ordered[round(i * (len(ordered) - 1) / (candidate_limit - 1))]
                        for i in range(candidate_limit)]
        else:
            selected = pool[:candidate_limit]
        holes = sorted(selected, key=_hole_parts)
        guided = {hole: row for hole, row in guided.items() if hole in holes}
        if neutral_comparison:
            # A comparison checks the two visual alternatives. Projected paths would
            # favor one answer and can appear on top of an occluding object.
            guided = {}
        mouth_views, jacket_views = self._marked_support(guided)
        view_support = Counter(view for measured in mouth_views.values() for view in measured)
        jacket_support = Counter(view for traces in jacket_views.values() for view in traces)
        badges = holes if self.stable_hole_labels else [*CHOICE_LABELS, *(f'A{label}' for label in CHOICE_LABELS)]
        unseen = self._unseen_jacket_views(proof, view_id, mouth_views, jacket_views)
        views, pair_reason = self._marked_views(view_id, projected, holes, view_support, jacket_support, paired, unseen)
        deliveries, records, bindings = [], [], []
        choices = dict(zip(badges, holes))
        image_choices = {}
        guided_images = []
        for index, view in enumerate(views, 1):
            marks = [{'object_id': object_id, 'hole_id': hole, 'choice_id': badge, 'eligible_roles': labels,
                      'view_id': view, 'point_native': projected[view][hole],
                      **({'mark_color': '#1595aa'} if neutral_comparison else {})}
                     for badge, hole in zip(badges, holes) if hole in projected[view]]
            paths = self._guide_paths(view, guided, jacket_views, projected[view])
            mouth_positions = [mark['point_native'] for mark in marks]
            crop_points = mouth_positions + [xy for path in paths for xy in path]
            if wide_context:
                crop_points.extend(projected[view][hole] for hole in pool if hole in projected[view])
            if (self.assume_board_inserted and supports_passive_lead_geometry(obj)
                    and window is None and not comparison_holes):
                # Keep the candidate menu compact while retaining the neighboring columns in the image.
                for mark in marks:
                    row, column = _hole_parts(mark['hole_id'])
                    crop_points.extend(projected[view][neighbor] for delta in (-2, -1, 1, 2)
                                       if (neighbor := f'{row}{column + delta}') in projected[view])
            rect = self._local_rect(view, crop_points, padding=1.7)
            delivery = (self._search_delivery if recovery and obj['category'] == 'wire' else self._delivery)(
                step, index, view, rect)
            samples = [xy for row in guided.values() for obs, pixels in row.get('shaft_samples', {}).items()
                       if self._geometry_frames[obs].metadata['view_id'] == view for xy in pixels]
            base = render_lead_path_ticks(delivery, paths, mouth_positions, shaft_samples=samples) if paths or samples else None
            record, rendered = render_candidate_marks(delivery, marks, 'som', base_record=base)
            if base and base.get('marked_image'):
                guided_images.append(delivery.frame['observation'])
            record.pop('candidate_choices', None)
            deliveries.append(delivery)
            records.append(record)
            bindings.extend(rendered)
            if len(rendered) < len(choices):
                image_choices[delivery.frame['observation']] = [mark['choice_id'] for mark in rendered]
        rendered_names = {mark['choice_id'] for mark in bindings}
        recommended = {key: hole for key, hole in choices.items() if hole in guided and key in rendered_names}
        proposal = (self._marked_proposal(proof, recommended, mouth_views, jacket_views, views, guided_images)
                    if proof and not neutral_comparison else None)
        return ToolObservation(tuple(deliveries), tuple(records), {
            'image_ids': [delivery.frame['observation'] for delivery in deliveries], 'object_id': object_id,
            'choices': choices, 'eligible_pins': labels, 'paired': len(views) == 2, 'candidate_pool_size': len(pool),
            **({'paired_reason': pair_reason} if pair_reason else {}),
            **({'choices_visible_in_image': image_choices} if image_choices else {}),
            **({'proposal': proposal} if proposal else {}),
            **({'instruction': 'A ring marks a calibrated hole position. It may lie over an obstruction. '
                               'Use a view that actually shows the selected lead and endpoint.'}
               if neutral_comparison else {}),
            'candidate_limit': candidate_limit,
            **({'unmarked_holes_exist': True,
                'instruction': 'The full requested window is visible; only a sample of holes is labeled. '
                               'Use hole_id for any visible hole, or request a smaller window around the endpoint.'}
               if wide_context else {}),
            'scope': ('side_comparison' if neutral_comparison else 'expanded_object_neighborhood' if window == {} else
                      window or ('proposed_lead_neighborhoods' if guided else 'opening_object_neighborhood')),
        }, tuple(bindings))

    def _inspect_grouped_holes(self, step, view_id, target_ids, paired):
        """Share the crop and hole labels while keeping ownership scoped per object."""
        projected = {view: {row['hole_id']: row['xy'] for row in rows}
                     for view, rows in self.images.projected.items()}
        scopes = {ident: self._marked_scope(self._object(ident), view_id, projected[view_id]) for ident in target_ids}
        # Give each object room in the shared menu and retain its supported sites first.
        limit = MAX_MARKED_HOLES // len(scopes)
        pools = {ident: list(dict.fromkeys([*guided, *pool]))[:limit]
                 for ident, (_, pool, _, guided) in scopes.items()}
        holes = sorted(set().union(*pools.values()), key=_hole_parts)
        badges = [*CHOICE_LABELS, *(f'A{label}' for label in CHOICE_LABELS)]
        choices = dict(zip(badges, holes))
        guided_by_target = {ident: {hole: row for hole, row in guided.items() if hole in pools[ident]}
                            for ident, (_, _, _, guided) in scopes.items()}
        supports = {ident: self._marked_support(guided) for ident, guided in guided_by_target.items()}
        mouth_support = Counter(view for mouth, _ in supports.values() for tags in mouth.values() for view in tags)
        jacket_support = Counter(view for _, jacket in supports.values() for tags in jacket.values() for view in tags)
        unseen = Counter()
        for ident, (mouth, jacket) in supports.items():
            unseen.update(self._unseen_jacket_views(scopes[ident][2], view_id, mouth, jacket))
        views, pair_reason = self._marked_views(view_id, projected, holes, mouth_support, jacket_support, paired, unseen)
        deliveries, records, rendered = [], [], []
        image_choices, guided_images = {}, {ident: [] for ident in scopes}
        for index, view in enumerate(views, 1):
            marks = [{'hole_id': hole, 'choice_id': key, 'view_id': view, 'point_native': projected[view][hole]}
                     for key, hole in choices.items() if hole in projected[view]]
            paths_by_target = {ident: self._guide_paths(view, guided, supports[ident][1], projected[view])
                               for ident, guided in guided_by_target.items()}
            paths = [path for local in paths_by_target.values() for path in local]
            positions = [mark['point_native'] for mark in marks]
            rect = self._local_rect(view, positions + [xy for path in paths for xy in path], padding=1.7)
            delivery = self._delivery(step, index, view, rect)
            image_id = delivery.frame['observation']
            base = render_lead_path_ticks(delivery, paths, positions) if paths else None
            record, local = render_candidate_marks(delivery, marks, 'som', base_record=base)
            record.pop('candidate_choices', None)
            if base and base.get('marked_image'):
                for ident, paths in paths_by_target.items():
                    if paths:
                        guided_images[ident].append(image_id)
            if len(local) < len(choices):
                image_choices[image_id] = [mark['choice_id'] for mark in local]
            deliveries.append(delivery)
            records.append(record)
            rendered.extend(local)
        image_ids = [delivery.frame['observation'] for delivery in deliveries]
        targets, bindings = [], []
        for ident, (labels, _, proof, _) in scopes.items():
            assigned = [mark for mark in rendered if mark['hole_id'] in pools[ident]]
            bindings.extend({**mark, 'object_id': ident, 'eligible_roles': labels} for mark in assigned)
            choices_for_target = {mark['choice_id']: mark['hole_id'] for mark in assigned}
            target = {'object_id': ident, 'image_ids': list(dict.fromkeys(mark['image_id'] for mark in assigned)),
                      'choices': choices_for_target, 'eligible_pins': labels}
            if proof:
                mouth, jacket = supports[ident]
                suggested = {key: hole for key, hole in choices_for_target.items() if hole in mouth}
                target['proposal'] = self._marked_proposal(
                    proof, suggested, mouth, jacket, views, guided_images[ident])
            targets.append(target)
        return ToolObservation(tuple(deliveries), tuple(records), {
            'image_ids': image_ids, 'choices': choices, 'target_observations': targets,
            **({'choices_visible_in_image': image_choices} if image_choices else {}),
            **({'paired_reason': pair_reason} if pair_reason else {}),
            'view_id': view_id, 'paired': len(views) == 2, 'scope': 'grouped_object_neighborhoods',
        }, tuple(bindings))

    def show_pin_candidates(self, step, object_id, view_id, rect_native, focus_points):
        obj = self._object(object_id)
        rect = normalize_rect(self.images, view_id, rect_native)
        focus_points = normalize_focus_points(focus_points)
        roles = CATALOG[obj['category']]
        crop_holes = [row for row in self.images.projected[view_id] if _inside(rect, row['xy'])]
        by_pin = isinstance(focus_points, dict)
        role_points = focus_points if by_pin else {None: focus_points}
        if by_pin and any(role not in roles for role in role_points):
            raise ValueError('focus_points must use physical pin labels belonging to object_id')
        limit = 8 // len(role_points)
        candidates = {}
        view = self.images.views[view_id]
        for role, points in role_points.items():
            for xy in points:
                try:
                    point(xy, view['width'], view['height'])
                except OverflowError as error:
                    raise ValueError('focus_points must contain native pixel pairs in the view') from error
                if not _inside(rect, xy):
                    raise ValueError('focus_points must lie inside rect_native')
            ranked = sorted(crop_holes, key=lambda row: (min(dist(xy, row['xy']) for xy in points), row['hole_id']))
            candidates[role] = [row['hole_id'] for row in ranked[:limit]]
        if not by_pin:
            candidates = {role: candidates[None] for role in roles}
        choice_input = {'target': object_id, 'target_roles': [role for role in roles if role in candidates],
                        'action': {'view': view_id, 'rect': rect}}
        choices = build_candidate_choices(choice_input, self.state, candidates)
        delivery = self._delivery(step, 1, view_id, rect)
        record, marks = render_candidate_marks(delivery, choices, 'candidates')
        return ToolObservation((delivery,), (record,), {
            'image_ids': [delivery.frame['observation']], 'object_id': object_id, 'view_id': view_id,
            'rect_native': rect, 'choices': {mark['choice_id']: mark for mark in marks},
            'status': 'candidates' if marks else 'no_calibrated_holes_in_crop',
        })

    def _chip_pose(self, obj, boxes, sources, *, notch_views=None):
        images = self.images
        hint = chip_review_hint(obj, images.holes, images.views, self.state.frames, sources)
        sites = hint['nominal_sites']
        report = {'status': hint['body_fit_status'], 'nominal_sites': sites}
        if hint['status'] == 'conflicting':
            return {**report, 'status': 'conflicting', 'reason': hint['reason']}, {}, {}
        if not sites or hint['body_fit_status'] != 'body_projection_supported':
            return {**report, 'status': hint['reason']}, {}, {}
        centers = {hole['hole_id']: hole['center'] for hole in images.holes}
        marks, notch = detect_marked_end(images, self.originals, sites, centers, notch_views or boxes)
        numbered = chip_review_hint({**obj, 'chip_pose': {'contacts': {site: None for site in sites}, 'marks': marks}},
                                    images.holes, images.views, self.state.frames, sources)
        report.update(nominal_holes=numbered['holes'], marked_end=notch['board_end'],
                      notch_contrast=notch['contrast_by_observation'])
        guides = {}
        for view in images.views:
            projected = package_projection(sites, centers, images.views[view]['camera'])
            if projected is not None:
                guides[view] = list(zip(('board_left_end', 'board_right_end'), projected['ends'], strict=True))
        return report, guides, {}

    def _to92_pose(self, obj, sources):
        if (obj.get('model_id') or '2N3904').upper() != '2N3904':
            return {'status': 'unsupported_to92_model'}, {}, {}
        reader = readers()[0]['trace_evidence']
        frames = observed_frames(self.images, self.originals, reader.Frame)
        by_view = {frame.metadata['view_id']: frame for frame in frames.values()}
        top = by_view[self.projection.top]
        sides = {name: frame for name, frame in by_view.items() if frame is not top}
        marks = {}
        for row in sources:
            if row.get('body_points_native'):
                marks.setdefault(row['view_id'], row['body_points_native'])
        plane = median(hole['center']['y'] for hole in self.images.holes)
        regions = {row['view_id']: row['rect_native'] for row in sources}
        fit = to92_pose._pose(top, sides, marks, plane, reader, planner=self.projection,
                             body_regions=regions)
        if fit is None and self.assume_board_inserted:
            fit = to92_pose._pose(top, sides, marks, plane, reader, planner=self.projection,
                                 body_regions=regions, use_side_silhouettes=True)
        holes = {row['hole_id']: [row['center'][axis] for axis in 'xyz'] for row in self.images.holes
                 if row['hole_id'][0] in _BOARD_ROWS}
        if fit is None:
            report = {'status': 'housing_pose_unresolved'}
            if self.assume_board_inserted and self.projection.top in regions:
                box = np.asarray(regions[self.projection.top]).reshape(2, 2)
                base = reader.ray_at_height(top, box.mean(axis=0), plane + .6 * self.projection.world_pitch)
                report['orientation_groups'] = to92_pose.lead_group_hypotheses(
                    holes, base, ([1, 0, 0], [0, 0, 1]), self.projection.world_pitch)
            return report, {}, {}
        checks = {view: check for view, frame in sides.items() if (check := to92_pose._view_pose(fit, frame))}
        guides = {view: list(check['proximal_native'].items()) for view, check in checks.items()}
        bounds = {view: [check['body_top_native'], *_rect_corners(check['seat_search_rect_native'])]
                  for view, check in checks.items()}
        ranked = sorted(checks, key=lambda view: (-checks[view]['metal_near_anchors'],
                                                  -checks[view]['corridor_clarity'],
                                                  -checks[view]['flat_side_frontality'], view))
        # Project each lead root down to the board and show nearby alternatives.
        # Bent leads need not reach the closest hole to their root projection.
        candidate_holes = {}
        for role, (x, _, z) in fit['root_world'].items():
            nearby = sorted((dist((x, z), (row['center']['x'], row['center']['z'])), row['hole_id'])
                            for row in self.images.holes)
            candidate_holes[role] = [hole for distance, hole in nearby[:3]
                                     if distance <= 2.2 * self.projection.world_pitch]
        orientation = {}
        if self.assume_board_inserted:
            roots = fit['root_world']
            axis = np.asarray(roots['collector']) - roots['emitter']
            groups = to92_pose.lead_group_hypotheses(holes, roots['base'], [axis], self.projection.world_pitch)
            orientation = {'orientation_groups': groups,
                           'flat_face_view_scores': {view: round(check['flat_side_frontality'], 3)
                                                     for view, check in checks.items()},
                           'orientation_hint': 'Along-axis follows the fitted flat face; reversed is an alternative. '
                                               'Check the face and actual lead shafts before using either group.'}
        return {'status': 'lead_roots_projected', 'views_in_order': ranked,
                'body_gap_pitches': fit['body_gap_pitches'], 'near_root_holes': candidate_holes, **orientation,
                **({'relocated_housing_views': fit['relocated_housing_views']} if fit.get('relocated_housing_views') else {})
                }, guides, bounds

    def _trimmer_pose(self, obj, boxes, sources):
        images = self.images
        estimate = trimmer.estimate(self.public, observed_views=boxes, body_regions=boxes,
                                    anchored_only=True, check_seating=not self.assume_board_inserted)
        hint = trimmer.trimmer_review_hint(estimate, obj, images.holes, images.views, sources, whole_package=True)
        report = {'status': hint['status'], 'reason': hint['reason'], 'nominal_holes': hint['holes'],
                  'nominal_footprint': estimate.get('nominal_footprint', []),
                  'housing_seating': estimate.get('seating'),
                  'nominal_mouths_with_unblocked_underside_ray': hint['nominal_contacts_with_unblocked_underside_ray']}
        guides = {}
        for view in boxes:
            detected = estimate['visual'].get(view)
            if detected is not None and detected['screw'] is not None:
                guides[view] = [('screw', detected['screw'])]
        bounds = {view: region['points'] for view, region in hint['by_view'].items()}
        return report, guides, bounds

    def _package_candidates(self, category, report):
        if category == 'npn':
            groups = report.get('orientation_groups')
            if groups:
                return {role: list(dict.fromkeys(group['holes'][role] for group in groups))
                        for role in to92_pose.ROLES}
            return report.get('near_root_holes', {})
        if report['status'] == 'conflicting':
            return {}
        if report.get('nominal_holes'):
            return {role: [hole] for role, hole in report['nominal_holes'].items()}
        footprint = report.get('nominal_footprint') or report.get('nominal_sites')
        return {role: footprint for role in CATALOG[category]} if footprint else {}

    def _unassigned_package_candidates(self, category, boxes):
        if not boxes:
            return {}
        anchor = self.projection.top if self.projection.top in boxes else next(iter(boxes))
        left, top, right, bottom = boxes[anchor]
        center = ((left + right) / 2, (top + bottom) / 2 if anchor == self.projection.top else bottom)
        nearby = sorted((dist(center, row['xy']), row['hole_id']) for row in self.images.projected[anchor])
        holes = [hole for distance, hole in nearby[:8] if distance <= 2.5 * self.projection.pitches[anchor]]
        return {role: holes for role in CATALOG[category]} if holes else {}

    def _package_crop(self, view, boxes, bounds, features, candidate_holes):
        points = [xy for _, xy in features] + bounds.get(view, [])
        if view in boxes:
            points.extend(_rect_corners(boxes[view]))
        elif not bounds.get(view) and boxes:
            anchor = self.projection.top if self.projection.top in boxes else next(iter(boxes))
            points.extend(xy for band in self.projection.bands(anchor, view, _rect_corners(boxes[anchor]))
                          for xy in band)
        holes = {hole for names in candidate_holes.values() for hole in names}
        points.extend(row['xy'] for row in self.images.projected[view] if row['hole_id'] in holes)
        return self._local_rect(view, points, padding=1.55)

    def inspect_package_pose(self, step, object_id):
        obj = self._object(object_id)
        category = obj['category']
        if category not in {'ic', 'npn', 'potentiometer'}:
            raise ValueError('inspect_package_pose requires an ic, npn or potentiometer object')
        boxes = full_view_boxes(self.state.sources, object_id, self.state.frames, self.images.views)
        sources = [row for row in self.state.sources if row['object'] == object_id
                   and row['rect_native'] == boxes.get(row['view_id'])]
        if len(boxes) < 2:
            report, guides, bounds = {'status': 'needs_two_opening_body_views'}, {}, {}
        elif category == 'ic':
            report, guides, bounds = self._chip_pose(obj, boxes, sources)
        elif category == 'npn':
            report, guides, bounds = self._to92_pose(obj, sources)
        else:
            report, guides, bounds = self._trimmer_pose(obj, boxes, sources)

        report.update(object_id=object_id, category=category, actual_contacts_established=False)
        candidate_holes = self._package_candidates(category, report)
        if candidate_holes:
            if category == 'npn':
                report['candidate_basis'] = ('to92_orientation_groups' if report.get('orientation_groups')
                                             else 'near_projected_lead_roots')
            else:
                report['candidate_basis'] = 'nominal_package_footprint'
        elif report['status'] != 'conflicting':
            candidate_holes = self._unassigned_package_candidates(category, boxes)
            if candidate_holes:
                report['candidate_basis'] = 'opening_body_neighborhood_unassigned'
        views = dict.fromkeys([*report.get('views_in_order', []), *self.images.views])
        pose_resolved = (report.get('status') != 'conflicting'
                         and (bool(report.get('nominal_holes')) or len(report.get('orientation_groups') or ()) == 1))
        deliveries, records, guides_by_image, rendered_choices = [], [], {}, {}
        for view in views:
            if view == self.projection.top:
                continue
            regions = [row for row in sources if row['view_id'] == view]
            features = guides.get(view, [])
            if not features and not (category == 'npn' and self.assume_board_inserted):
                features = [('opening_body_point', xy) for row in regions for xy in row.get('body_points_native', [])[:2]]
            rect = self._package_crop(view, boxes, bounds, features, candidate_holes)
            if rect is None:
                continue
            route = {'target': object_id, 'target_roles': [role for role in CATALOG[category] if role in candidate_holes],
                     'action': {'view': view, 'rect': rect}}
            choices = build_candidate_choices(route, self.state, candidate_holes, limit=9)
            labels = [{'choice_id': f'G{i}', 'feature': feature, 'view_id': view, 'point_native': xy}
                      for i, (feature, xy) in enumerate(features, 1) if _inside(rect, xy)]
            delivery = self._delivery(step, len(deliveries) + 1, view, rect)
            record, marks = render_candidate_marks(delivery, choices + labels, 'pose')
            image_id = delivery.frame['observation']
            actual_choices = [mark for mark in marks if 'hole_id' in mark]
            if 'candidate_choices' in record:
                record['candidate_choices'] = actual_choices
            rendered_choices.update({f'{image_id}:{mark["choice_id"]}': mark for mark in actual_choices})
            guides_by_image[image_id] = {mark['choice_id']: {key: value for key, value in mark.items() if key != 'choice_id'}
                                         for mark in marks if 'feature' in mark}
            deliveries.append(delivery)
            records.append(record)
            if self.contact_evidence_review and pose_resolved:
                break
        report['guides'] = guides_by_image
        return ToolObservation(tuple(deliveries), tuple(records), {
            'image_ids': [delivery.frame['observation'] for delivery in deliveries], 'proposal': report,
            'choices': rendered_choices, 'paired': len(deliveries) > 1,
        })
