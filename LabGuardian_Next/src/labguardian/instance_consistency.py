"""Conservative public-camera checks for registered physical-instance regions.

These checks locate claims worth another visual look. They neither identify an
object nor reject a view: two visible parts of a solid, and especially two pieces
of a wire, need not contain the same surface point under occlusion.
"""

from collections import defaultdict
from itertools import combinations

import numpy as np


EXTENDED_CATEGORIES = {'wire', 'scope_probe'}
EPIPOLAR_MARGIN_PITCHES = 1.5


def _pixel_camera(camera):
    """Homogeneous world-to-native-pixel projection, with no board-height prior."""
    width, height = camera['width'], camera['height']
    viewport = np.array([[width / 2, 0, 0, width / 2],
                         [0, -height / 2, 0, height / 2], [0, 0, 0, 1]], dtype=float)
    projection = np.asarray(camera['projection'], dtype=float).reshape(4, 4, order='F')
    pose = np.asarray(camera['cameraFromWorld'], dtype=float).reshape(4, 4, order='F')
    return viewport @ projection @ pose


def _fundamental(first, second):
    source, target = _pixel_camera(first), _pixel_camera(second)
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        return None
    if np.linalg.matrix_rank(source) < 3 or np.linalg.matrix_rank(target) < 3:
        return None
    center = np.linalg.svd(source, full_matrices=True)[2][-1]
    epipole = target @ center
    if np.linalg.norm(epipole) < 1e-10:
        return None
    x, y, z = epipole
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    matrix = cross @ target @ np.linalg.pinv(source)
    norm = np.linalg.norm(matrix)
    return matrix / norm if norm > 1e-12 else None


def _corners(rect):
    left, top, right, bottom = rect
    return np.array([[x, y, 1.] for x in (left, right) for y in (top, bottom)])


def _directional_gap(matrix, source, target):
    # The epipolar expression is bilinear in the two image points, so its
    # extrema over two rectangles occur at their corners. A sign change means
    # some pair may correspond; it does NOT establish a physical match.
    lines = _corners(source) @ matrix.T
    norms = np.linalg.norm(lines[:, :2], axis=1)
    if (norms < 1e-10).any():
        return None
    distances = lines @ _corners(target).T / norms[:, None]
    if distances.min() <= 0 <= distances.max():
        return 0.0
    return float(np.abs(distances).min())


def region_compatibility(first_camera, second_camera, first_rect, second_rect, *, first_pitch, second_pitch):
    """Return a height-independent region warning, never a match certificate."""
    try:
        matrix = _fundamental(first_camera, second_camera)
        if matrix is None:
            return {'status': 'uncertain', 'reason': 'degenerate_camera_geometry'}
        forward = _directional_gap(matrix, first_rect, second_rect)
        reverse = _directional_gap(matrix.T, second_rect, first_rect)
        if forward is None or reverse is None or min(first_pitch, second_pitch) <= 0:
            return {'status': 'uncertain', 'reason': 'uninformative_epipolar_geometry'}
        gaps = [reverse / first_pitch, forward / second_pitch]
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return {'status': 'uncertain', 'reason': 'calibration_unavailable'}
    if not np.isfinite(gaps).all():
        return {'status': 'uncertain', 'reason': 'calibration_unavailable'}
    return {'status': 'needs_visual_review' if min(gaps) > EPIPOLAR_MARGIN_PITCHES
            else 'no_geometric_conflict_detected',
            'epipolar_gap_pitches': [round(value, 3) for value in gaps],
            'tolerance_pitches': EPIPOLAR_MARGIN_PITCHES,
            'basis': 'full_region_epipolar_envelope_without_height_assumption',
            'physical_identity_verified': False}


def _overlap(first, second):
    a, b, c, d = first
    e, f, g, h = second
    area = max(0, min(c, g) - max(a, e)) * max(0, min(d, h) - max(b, f))
    union = (c - a) * (d - b) + (g - e) * (h - f) - area
    return area / union if union > 0 else 0


def identity_competitions(inventory):
    """Compare registered bodies within each camera; preserve multiple kinds of evidence."""
    observed = defaultdict(dict)
    for ident, region in inventory.observed():
        if ident in inventory.instances and ident not in inventory.given:
            observed[ident][region['image_id']] = region['rect_native']
    checks = {row['object_id']: row for row in assess_inventory(inventory)['objects']}
    deliveries = {item.frame['observation']: item for item in inventory.originals}
    rows = []
    for first, second in combinations(sorted(observed), 2):
        category = inventory.instances[first]['category']
        if inventory.instances[second]['category'] != category or category in EXTENDED_CATEGORIES:
            continue
        shared = observed[first].keys() & observed[second].keys()
        views = {}
        for image in sorted(shared):
            a, b = observed[first][image], observed[second][image]
            overlap = _overlap(a, b)
            pa = inventory.surfaces.get((first, image), [])
            pb = inventory.surfaces.get((second, image), [])
            if isinstance(pa, dict):
                pa = pa.get('body_points_native', [])
            if isinstance(pb, dict):
                pb = pb.get('body_points_native', [])
            axes = [(rect[2] - rect[0], rect[3] - rect[1]) for rect in (a, b)]
            size_ratio = min(min(x, y) / max(x, y, 1) for x, y in zip(*axes))
            same_axis = (axes[0][0] >= axes[0][1]) == (axes[1][0] >= axes[1][1])
            gap = max((min(np.linalg.norm(np.subtract(p, q)) for q in pb) for p in pa), default=None) \
                if pb else None
            if overlap < .55 and (gap is None or gap > 4):
                continue
            appearance_gap = None
            if pa and pb and image in deliveries:
                from PIL import Image
                with Image.open(inventory.state.images.sources[deliveries[image].frame['view_id']][0]) as pixels:
                    rgb = pixels.convert('RGB')
                    color = [np.median([rgb.getpixel(tuple(np.rint(p).astype(int))) for p in marks], axis=0)
                             for marks in (pa, pb)]
                    appearance_gap = round(float(np.linalg.norm(color[0] - color[1])), 2)
            views[image] = {'iou': round(overlap, 3), 'same_axis': same_axis, 'size_ratio': round(size_ratio, 3),
                            'surface_gap_px': None if gap is None else round(float(gap), 2),
                            'surface_rgb_gap': appearance_gap}
        if not views:
            continue
        geometry_ok = not any(issue['kind'] == 'cross_view_region_disagreement'
                              for ident in (first, second) for issue in checks[ident]['issues'])
        corroborated = sum(row['iou'] >= .65 and row['same_axis'] and row['size_ratio'] >= .75
                           and row['surface_gap_px'] is not None and row['surface_gap_px'] <= 4
                           and (row['surface_rgb_gap'] or 0) <= 32 for row in views.values())
        rows.append({'objects': [first, second], 'views': views, 'calibration_consistent': geometry_ok,
                     'eligible_for_model_confirmed_merge': geometry_ok and corroborated >= 2})
    return rows


def assess_inventory(inventory):
    """Assess only public calibration, registered regions and offered surfaces."""
    from .focus import FocusPlanner

    images, frames = inventory.state.images, inventory.frames
    observed = defaultdict(dict)
    for ident, region in inventory.observed():
        if ident in inventory.instances:
            observed[ident][region['image_id']] = region
    try:
        pitches = FocusPlanner(images).pitches
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        pitches = {}
    rows = []
    for ident, obj in inventory.instances.items():
        if ident in inventory.given:
            continue
        regions, issues, pairs = observed[ident], [], []
        extended = obj['category'] in EXTENDED_CATEGORIES
        for (image, first), (other, second) in combinations(regions.items(), 2):
            view, side = frames[image]['view_id'], frames[other]['view_id']
            if extended:
                check = {'status': 'uncertain', 'reason': 'different_visible_segments_may_not_correspond',
                         'physical_identity_verified': False}
            else:
                check = region_compatibility(images.views[view]['camera'], images.views[side]['camera'],
                                             first['rect_native'], second['rect_native'],
                                             first_pitch=pitches.get(view, 0), second_pitch=pitches.get(side, 0))
            pair = {'image_ids': [image, other], **check}
            pairs.append(pair)
            if check['status'] == 'needs_visual_review':
                issues.append({'kind': 'cross_view_region_disagreement', **pair})
        if not extended:
            for image, region in regions.items():
                rivals = [other for other, rows_by_image in observed.items()
                          if other != ident and inventory.instances[other]['category'] == obj['category']
                          and image in rows_by_image
                          and _overlap(region['rect_native'], rows_by_image[image]['rect_native']) >= .65]
                if rivals:
                    issues.append({'kind': 'competing_same_category_regions', 'image_id': image,
                                   'other_object_ids': sorted(rivals),
                                   'caution': 'overlap can be occlusion; it does not justify merging identities'})
        surfaces = sorted(image for owner, image in inventory.surfaces if owner == ident)
        offered = {image for owner, image, _ in inventory.surface_candidates.values() if owner == ident}
        missing_candidates = sorted(set(regions) - set(surfaces) - offered)
        if getattr(inventory, '_surface_menu_ready', False) and len(surfaces) < 2 and missing_candidates:
            issues.append({'kind': 'missing_surface_candidates', 'image_ids': missing_candidates,
                           'caution': 'foreground detection may miss the object; absence is not absence of the object'})
        unresolved_choices = sorted(offered - set(surfaces))
        if getattr(inventory, '_surface_witness_seen', False) and len(surfaces) < 2 and unresolved_choices:
            issues.append({'kind': 'unconfirmed_surface_menu', 'image_ids': unresolved_choices,
                           'caution': 'the offered pairs may miss the target; request relocalization or a new menu'})
        if len(regions) < 2:
            issues.append({'kind': 'insufficient_registered_views',
                           'caution': 'another view may be occluded; preserve unknown if it cannot be localized'})
        needs_repair = bool(issues)
        rows.append({'object_id': ident, 'status': 'needs_visual_review' if needs_repair else
                     'uncertain' if extended or not pairs or any(pair['status'] == 'uncertain' for pair in pairs)
                     else 'no_geometric_conflict_detected',
                     'needs_repair': needs_repair, 'physical_identity_verified': False,
                     'observed_views': sorted(regions), 'surface_views': surfaces,
                     'pairwise_region_checks': pairs, 'issues': issues})
    return {'basis': 'public_calibration_and_registered_regions_only',
            'physical_identity_verified': False, 'objects': rows,
            'needs_repair': any(row['needs_repair'] for row in rows)}
