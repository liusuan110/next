"""Recover whole jumpers from already delivered, calibrated views.

A near-normal image supplies the order along each jacket. Side views constrain
a *shared* height profile along that order, including short gaps at crossings.
Object marks are tested against the reprojected curve only after fitting.
"""

from itertools import combinations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .spatial_jumpers import _world_to_pixels


def _axis_path(xy, pitch):
    """Sample transverse centers, rejecting broad blobs and forked sections."""
    origin = xy.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((xy - origin).T))
    axis = axes[:, -1]
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    u = (xy - origin) @ axis
    span = np.ptp(u)
    if span < .85 * pitch or not .17 <= len(xy) / (span * pitch) <= .65:
        return None
    n = int(np.ceil(span / (.18 * pitch)))
    bins = np.minimum(((u - u.min()) / span * n).astype(int), n - 1)
    transverse = (xy - origin) @ axes[:, 0]
    lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
    np.minimum.at(lo, bins, transverse)
    np.maximum.at(hi, bins, transverse)
    counts = np.bincount(bins, minlength=n)
    # At either end black insulation can merge with a dark socket rim.
    if (not counts.all() or (hi - lo).max() > 1.5 * pitch
            or (n > 6 and (hi - lo)[3:-3].max() > .85 * pitch)):
        return None
    return np.stack([np.bincount(bins, weights=x) / counts for x in xy.T], axis=1)


def _chains(parts, pitch):
    """Join only mutually unique, forward-facing tips, never a branch."""
    neighbors = {}
    for i, j in combinations(range(len(parts)), 2):
        for a in (0, -1):
            for b in (0, -1):
                p, q = parts[i], parts[j]
                gap = q[b] - p[a]
                length = np.linalg.norm(gap)
                if not .1 * pitch < length <= 3 * pitch:
                    continue
                # About half a pitch of tangent support on either side.
                dp = p[a] - p[3 if a == 0 else -4]
                dq = q[3 if b == 0 else -4] - q[b]
                # Foreshortened tips can be offset across a narrow occluder.
                direction = dp / np.linalg.norm(dp) + dq / np.linalg.norm(dq)
                if (np.linalg.norm(direction) > 1.90 and direction @ gap > 1.05 * length
                        and abs(direction[0] * gap[1] - direction[1] * gap[0]) < .70 * pitch):
                    neighbors.setdefault((i, a), []).append((j, b))
                    neighbors.setdefault((j, b), []).append((i, a))
    # Do not jump over a much closer continuation. Comparable forks
    # stay ambiguous, even if one branch is a few pixels closer.
    for (i, a), options in neighbors.items():
        lengths = [np.linalg.norm(parts[i][a] - parts[j][b]) for j, b in options]
        neighbors[i, a] = [tip for tip, d in zip(options, lengths, strict=True)
                           if d <= min(lengths) + .55 * pitch]
    used = set()
    for i, p in enumerate(parts):
        if i in used:
            continue
        used.add(i)
        sections, gaps = [p], []
        for end in (0, -1):
            tip = (i, end)
            while tip in neighbors:
                if len(neighbors[tip]) != 1:
                    break
                j, side = neighbors[tip][0]
                if j in used or neighbors.get((j, side)) != [tip]:
                    break
                used.add(j)
                part = parts[j] if side != end else parts[j][::-1]
                first, last = (part, sections[0]) if end == 0 else (sections[-1], part)
                count = max(1, int(np.linalg.norm(first[-1] - last[0]) / (.18 * pitch)))
                bridge = np.linspace(first[-1], last[0], count + 2)[1:-1]
                gaps.append(bridge)
                sections.insert(0 if end == 0 else len(sections), bridge)
                sections.insert(0 if end == 0 else len(sections), part)
                tip = (j, -1 - side)
        yield np.concatenate(sections), gaps


def _profile(cost, heights):
    """Viterbi fit with bounded height changes between consecutive samples."""
    delta = abs(heights[:, None] - heights[None, :])
    transition = np.where(delta <= .5, .32 * delta, np.inf)
    prior = cost[0] + .25 * heights
    back = []
    for row in cost[1:]:
        total = prior[:, None] + transition
        back.append(total.argmin(axis=0))
        prior = row + total.min(axis=0)
    index = [int(np.argmin(prior + .25 * heights))]
    for previous in reversed(back):
        index.append(int(previous[index[-1]]))
    return np.array(index[::-1])


def _lift(planner, pixels, heights):
    view = planner.top
    pose = planner.poses[view]
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ planner.intrinsics[view].T
    directions = (rays * [1, -1, -1]) @ pose[:3, :3].T
    level = planner.board_y + heights * planner.world_pitch
    steps = (level[None, :] - pose[1, 3]) / directions[:, 1, None]
    return pose[:3, 3] + steps[:, :, None] * directions[:, None, :]


def _projection_error(points, camera, tree, pitch):
    xy = _world_to_pixels(camera, points.reshape(-1, 3))
    valid = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1)
    valid &= (xy < (camera['width'], camera['height'])).all(axis=1)
    error = np.full(len(xy), np.inf)
    error[valid] = tree.query(xy[valid], distance_upper_bound=.5 * pitch)[0] / pitch
    return error.reshape(points.shape[:2])


class JumperGeometry:
    def __init__(self, planner):
        self.planner = planner
        self.cache = {}
        top = planner.top
        rows = planner.images.projected[top]
        self.names = [row['hole_id'] for row in rows]
        self.sites = cKDTree([row['xy'] for row in rows])
        self.centers = {row['hole_id']: np.array([row['center'][k] for k in 'xyz'])
                        for row in planner.images.holes}

    def _measure(self, color, sides):
        planner = self.planner
        top = planner.top
        pitch = planner.pitches[top]
        parts = [p for track in planner.tracks(top, color) if (p := _axis_path(track.tree.data, pitch)) is not None]
        trees = {}
        for view in sides:
            if color == 'black':
                # A wire joined to a dark background or the edge of a package
                # can be part of a huge connected component in an oblique view.
                # Keep narrow dark regions and exclude broad, uniform interiors.
                _, sat, val = planner.hsv[view].astype(np.float32).transpose(2, 0, 1)
                dark = (sat * val <= .15 * 255 ** 2) & (val <= .41 * 255)
                width = int(.85 * planner.pitches[view]) | 1
                mask = dark & ~ndimage.minimum_filter(dark, size=width)
                points = [np.argwhere(mask)[:, ::-1]]
            else:
                points = [track.tree.data for track in planner.tracks(view, color)]
            if points:
                trees[view] = cKDTree(np.concatenate(points))
        if not trees:
            return
        heights = np.arange(.25, 4.51, .125)
        for path, gaps in _chains(parts, pitch):
            distances, indices = self.sites.query(path[[0, -1]], k=2)
            distances /= pitch
            if (max(distances[:, 0]) > .45 or min(distances[:, 1] - distances[:, 0]) < .15
                    or indices[0, 0] == indices[1, 0]):
                continue
            holes = [self.names[i] for i in indices[:, 0]]
            # Side views must see the approach to each hole. A bend high
            # above the board is not a landing, even with a nearest hole.
            columns = np.stack([self.centers[h] for h in holes])[:, None, :] + (
                np.linspace([0, .22, 0], [0, .92, 0], 8) * planner.world_pitch)
            world = _lift(planner, path, heights)
            supports, residuals = {}, {}
            for view, tree in trees.items():
                args = planner.cameras[view], tree, planner.pitches[view]
                supports[view] = (_projection_error(columns, *args) <= .12).mean(axis=1)
                residuals[view] = _projection_error(world, *args)
            cost = np.mean([np.minimum(d / .25, 1.) for d in residuals.values()], axis=0)
            order = np.arange(len(path)), _profile(cost, heights)
            xyz = world[order]
            hits = {v: err[order] <= .12 for v, err in residuals.items()}
            side_views = [v for v, ok in hits.items() if ok.mean() >= .60]
            if not side_views:
                continue
            covered = np.logical_or.reduce([hits[v] for v in side_views])
            if covered.mean() < .80 or any(max(supports[v][i] for v in side_views) < .5 for i in (0, 1)):
                continue
            if gaps:
                # Require evidence on the other side of each occluder.
                gap_indices = cKDTree(path).query(np.concatenate(gaps))[1]
                if not covered[gap_indices].all():
                    continue
            projections = {top: path, **{v: _world_to_pixels(planner.cameras[v], xyz) for v in side_views}}
            audit = {'holes': holes, 'view': top, 'color': color, 'path_native': path.round(2).tolist(),
                     'height_pitches': heights[order[1]].tolist(), 'bridged_gaps': len(gaps),
                     'end_offsets_pitches': distances[:, 0].round(3).tolist(),
                     'side_coverage': {v: round(float(hits[v].mean()), 3) for v in side_views},
                     'landing_support': {v: supports[v].round(3).tolist() for v in side_views}}
            yield audit, projections

    def external_overlap(self, color, sources, entries):
        """Identify marks on the same thin connected jacket as a known frame entry."""
        planner = self.planner
        marked = [s for s in sources if s['view_id'] in planner.hsv and len(s.get('body_points_native') or ()) >= 2]
        for entry in entries:
            view = entry['view_id']
            if (entry.get('recorded_insulation_color') != color or not entry.get('anchor_native')
                    or not marked or any(s['view_id'] != view for s in marked)):
                continue
            marks = [point for s in marked for point in s['body_points_native']]
            pitch = planner.pitches[view]
            for track in planner.tracks(view, color):
                anchor = np.array(entry['anchor_native'])
                if track.tree.query([anchor, *marks])[0].max() > .12 * pitch:
                    continue
                # Test the stretch from the margin to the registration. A
                # bend or crossing beyond the marks has no bearing on it.
                delta = np.asarray(marks) - anchor
                vector = delta[np.argmax(np.linalg.norm(delta, axis=1))]
                if np.linalg.norm(vector) < pitch:
                    continue
                u = (track.tree.data - anchor) @ vector / (vector @ vector)
                stretch = track.tree.data[(u >= 0) & (u <= 1)]
                if len(stretch) >= 4 and _axis_path(stretch, pitch) is not None:
                    return {'view': view, 'external_object': entry['object_id'], 'anchor': entry['anchor_native'],
                            'marks': marks}
        return None

    def _isolated_color(self, audit):
        """A last-resort physical pair, with no asserted mark correspondence."""
        planner = self.planner
        if (audit['color'] == 'black' or audit['bridged_gaps'] or max(audit['end_offsets_pitches']) > .25
                or min(audit['side_coverage'].values()) < .90
                or any(min(levels) < .75 for levels in audit['landing_support'].values())):
            return False
        # A second disconnected jacket, even one with no feasible 3D fit,
        # makes identification by color ambiguous.
        return all(len(planner.tracks(v, audit['color'])) <= 1 for v in planner.hsv)

    def candidates(self, color):
        """Share physical paths between opening registration and contact review."""
        planner = self.planner
        top = planner.top
        views = tuple(sorted(planner.hsv))
        if (not color or len(views) < 2 or top not in views or abs(planner.poses[top][1, 2]) < .97):
            return []
        key = color, views
        if key not in self.cache:
            self.cache[key] = list(self._measure(color, [v for v in views if v != top]))
        return self.cache[key]

    def match(self, color, sources, rivals=(), *, unique_color=False, reserved=()):
        planner = self.planner
        candidates = self.candidates(color)
        matches = []
        for index, (audit, curves) in enumerate(candidates):
            if index in reserved:
                continue
            errors = {}
            for row in sources:
                view = row['view_id']
                marks = row.get('body_points_native') or []
                if view not in curves or len(marks) < 2 or np.linalg.norm(np.ptp(marks, axis=0)) < .15 * planner.pitches[view]:
                    continue
                gap = cKDTree(curves[view]).query(marks)[0].max() / planner.pitches[view]
                errors[view] = min(errors.get(view, np.inf), round(float(gap), 3))
            identity = sorted(v for v, err in errors.items() if err <= .8)
            # A single precise mark is only a provisional association. Require
            # the entire path in three cameras and no competing registration.
            single = (len(identity) == 1 and errors[identity[0]] <= .25 and len(curves) >= 3
                      and min(audit['side_coverage'].values()) >= .8
                      and not any(r['view_id'] in curves and r.get('body_points_native')
                                  and cKDTree(curves[r['view_id']]).query(r['body_points_native'])[0].max()
                                  <= .8 * planner.pitches[r['view_id']] for r in rivals))
            if len(identity) >= 2 or single:
                matches.append({**audit, 'identity_views': identity, 'mark_error_pitches': errors})
            elif (unique_color and not rivals and len(candidates) == 1 and len(errors) >= 2
                  and min(errors.values()) > 1 and self._isolated_color(audit)):
                matches.append({**audit, 'identity_views': [], 'mark_error_pitches': errors,
                                'identity_basis': 'isolated_color_only'})
        if len(matches) > 1:
            return [m for m in matches if len(m['identity_views']) >= 2]
        return matches
