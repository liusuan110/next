"""Prepare clean and labeled passive-lead observations without reading contact guesses."""

import numpy as np

from .geometry import project
from .visual_prompting import render_candidate_marks


class PassiveObservation:
    def __init__(self, tools, obj, primary):
        self.tools = tools
        self.obj = obj
        self.primary = primary
        self.sources = [row for row in tools.state.sources if row['object'] == obj['id']
                        and row['view_id'] in tools.allowed_views]
        self.positions = {view: {row['hole_id']: row['xy'] for row in tools.images.projected[view]}
                          for view in tools.allowed_views}
        self.proof = tools._contact_proof(obj, retain_alternatives=True) or {}
        self.roles = [pin['label'] for pin in obj['pins']]
        ends = {row['direction']: row for row in self.proof.get('ends', [])}
        self.ends = {role: self._end(direction, ends.get(direction, {}))
                     for role, direction in zip(self.roles, (-1, 1), strict=True)}

    def _basis(self, *, fit_axis=True):
        view = self.primary
        source = next((row for row in self.sources if row['view_id'] == view), None)
        if not source:
            return None
        a, b, c, d = source['rect_native']
        center = np.asarray(source['body_points_native']).mean(axis=0) if source.get('body_points_native') else \
            np.array([(a + c) / 2, (b + d) / 2])
        axis = np.array([1., 0.] if c - a >= d - b else [0., 1.])
        if fit_axis and 'axis_world_xz' in self.proof:
            base = np.asarray(self.proof['body_world'])
            x, z = self.proof['axis_world_xz']
            shifted = base + np.array([x, 0, z]) * self.tools.projection.world_pitch
            camera = self.tools.images.views[view]['camera']
            pixels = [project(dict(zip('xyz', point)), camera) for point in (base, shifted)]
            if all(point is not None for point in pixels):
                delta = np.asarray(pixels[1]) - pixels[0]
                if np.linalg.norm(delta) > 1:
                    axis = delta / np.linalg.norm(delta)
        half_span = (abs(axis[0]) * (c - a) + abs(axis[1]) * (d - b)) / 2
        return center, axis, half_span

    def _end(self, direction, evidence):
        candidates = {row['hole']: row for row in evidence.get('candidates', [])}
        site_order = [row['hole'] for row in sorted(candidates.values(), key=lambda row:
                      (not row.get('qualified', False), -row['rank'], row['hole']))][:4]
        fitted_basis = self._basis()
        def corridor(basis, sign):
            if basis is None:
                return []
            center, axis, half_span = basis
            across = np.array([-axis[1], axis[0]])
            pitch = self.tools.projection.pitches[self.primary]
            fallback = []
            for hole, point in self.positions[self.primary].items():
                offset = np.asarray(point) - center
                along = float(offset @ axis) * sign - half_span
                width = abs(float(offset @ across))
                if -.2 * pitch <= along <= 4 * pitch and width <= 1.3 * pitch:
                    fallback.append((abs(along - 1.45 * pitch) + 1.3 * width, hole))
            return [hole for _, hole in sorted(fallback)]
        box_basis = self._basis(fit_axis=False)
        box_direction = direction
        if fitted_basis is not None and box_basis is not None and fitted_basis[1] @ box_basis[1] < 0:
            box_direction = -direction
        # Keep both a path fit and an independent body-aligned corridor. A crossing
        # object can tilt the fit, so its four highest ranks cannot delete the corridor.
        from_box = corridor(box_basis, box_direction)
        from_fit = corridor(fitted_basis, direction)
        site_order = list(dict.fromkeys([*site_order, *from_box[:4], *from_fit, *from_box]))[:8]
        return {**{key: val for key, val in evidence.items() if key != 'candidates'},
                'direction': direction, 'geometry_status': evidence.get('geometry_status', 'body_pose_unresolved'),
                'candidates': [candidates.get(hole, {'hole': hole, 'basis': 'body_corridor_only'}) for hole in site_order]}

    def complement(self, role, seen, selected=None):
        end = self.ends[role]
        order = end.get('recommended_views', [])
        available = self.tools.allowed_views - set(seen)
        candidates = end['candidates']
        if selected:
            candidates = sorted(candidates, key=lambda row: row['hole'] != selected)
        def score(view):
            visual = [row.get('per_view', {}).get(view, {}) for row in candidates[:3]]
            coverage = max((row.get('distal', 0) + row.get('descent', 0) for row in visual), default=0)
            has_body = any(row['view_id'] == view for row in self.sources)
            return (coverage, has_body, -order.index(view) if view in order else -len(order))
        relevant = [view for view in sorted(available)
                    if any(row['hole'] in self.positions[view] for row in candidates)
                    or any(row['view_id'] == view for row in self.sources)]
        return max(relevant, key=score, default=None)

    def render(self, sequence, view, roles, *, include_holes=()):
        positions = self.positions[view]
        by_role = {role: [row for row in self.ends[role]['candidates'] if row['hole'] in positions] for role in roles}
        labels = list(dict.fromkeys([*(row['hole'] for rows in by_role.values() for row in rows),
                                     *(hole for hole in include_holes if hole in positions)]))
        points = [positions[hole] for hole in labels]
        for row in self.sources:
            if row['view_id'] == view:
                rect = row['rect_native']
                points.extend((rect[:2], rect[2:]))
        rect = self.tools._local_rect(view, points, padding=1.35)
        if rect is None:
            # Still let the reader inspect the board when its initial body cannot be localized.
            original = next(item for item in self.tools.originals if item.frame['view_id'] == view)
            return original, [original.record()], by_role
        delivery = self.tools._delivery(sequence, 1, view, rect)
        clean = delivery.record()
        if not labels:
            return delivery, [clean], by_role
        marks = [{'view_id': view, 'object_id': self.obj['id'], 'choice_id': hole, 'hole_id': hole,
                  'eligible_roles': roles, 'point_native': positions[hole], 'mark_color': '#1595aa'} for hole in labels]
        marked, _ = render_candidate_marks(delivery, marks, 'passive', base_record=clean)
        marked.pop('candidate_choices', None)
        return delivery, [clean, marked], by_role
