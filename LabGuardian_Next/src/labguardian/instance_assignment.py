"""Bind opening IDs to physical bodies across delivered cameras before reading pins."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .contact_verifier import observed_frames, readers
from .disc_review import _amber_body
from .to92_review import _flat_face, _local_body_mask, side_silhouette
from .resistor_sources import body_rect, collect_bodies
from .physical_inventory import add_body, center_votes, discover_dip8, disc_seeds, register_probe
from .instance_recovery import merge_observations
from .electrical import CATALOG
from .provisional_opening import unknown_pin
from .trimmer import unique_geometry_association
from .visual_prompting import extract_wire_colors, single_wire_color


def assign(scores, margin=.25):
    """Partial 1:1 matching with null slots. Retain only assignments stable against a global competitor."""
    values = np.column_stack([scores, np.zeros((len(scores), len(scores)))])

    def optimum(cost):
        i, j = linear_sum_assignment(cost, maximize=True)
        return float(cost[i, j].sum()), list(zip(i.tolist(), j.tolist()))

    best, selected = optimum(values)
    for i, j in selected:
        if j >= scores.shape[1] or values[i, j] <= 0:
            continue
        alternative = values.copy()
        alternative[i, j] = -1
        gap = best - optimum(alternative)[0]
        if gap >= margin:
            yield i, j, round(gap, 3)


def mark_wire(path, tree, pitch):
    # Only pixels on a continuous interior stretch. Avoid endpoints, crossing gaps and silhouettes.
    count = len(path)
    lo = max(1, int(.16 * count))
    distance, nearest = tree.query(path)
    options = []
    for i in range(lo, count - lo):
        for j in range(i + 1, min(i + 8, count - lo)):
            if max(distance[i:j + 1]) > .09 * pitch:
                break
            pair = tree.data[nearest[[i, j]]]
            span = np.linalg.norm(pair[0] - pair[1]) / pitch
            if .34 <= span <= .85:
                cost = abs((i + j + 1) / count - 1) + max(distance[i:j + 1]) / pitch + abs(span - .55)
                options.append((cost, i, pair.tolist()))
    return min(options)[2] if options else None


def affinities(sources, curves, planner):
    err = {}
    for row in sources:
        v = row['view_id']
        if v not in curves or not row.get('body_points_native'):
            continue
        gap = cKDTree(curves[v]).query(row['body_points_native'])[0].mean() / planner.pitches[v]
        err[v] = min(err.get(v, np.inf), float(gap))
    return err


def region_support(sources, curves, planner):
    # Multiple sightings of the same view count once. Large, unspecific regions cannot vote.
    support = {}
    for row in sources:
        view = row['view_id']
        if view not in curves:
            continue
        path = curves[view]
        pad = planner.pitches[view] * .5
        left, top, right, bottom = row['rect_native']
        width, height = right - left, bottom - top
        span = np.linalg.norm(np.ptp(path, axis=0))
        if not .50 * span <= np.hypot(width, height) <= 1.8 * span:
            continue
        inside = ((path >= [left - pad, top - pad]) & (path <= [right + pad, bottom + pad])).all(axis=1)
        if inside.mean() >= .7:
            support[view] = max(support.get(view, 0.), float(inside.mean()))
    return support


def _sources(inventory):
    sources = defaultdict(list)
    for owner, region in inventory.observed():
        image = region['image_id']
        box = region['rect_native']
        surface = inventory.surfaces.get((owner, image), {})
        if surface:
            x, y, r, b = surface['rect_native']
            box = [min(box[0], x), min(box[1], y), max(box[2], r), max(box[3], b)]
        sources[owner].append(dict(view_id=inventory.frames[image]['view_id'], rect_native=box,
                                   body_points_native=surface.get('body_points_native')))
    return sources


def _bound(points, pad, frame):
    size = frame.rgb.shape[1::-1]
    lo = np.maximum(0, np.floor(np.min(points, axis=0) - pad))
    hi = np.minimum(size, np.ceil(np.max(points, axis=0) + pad + 1))
    return np.r_[lo, hi].astype(int).tolist()


def _wire_score(sources, curves, planner):
    errors = affinities(sources, curves, planner)
    regions = region_support(sources, curves, planner)
    if len(regions) < 2:
        regions = {}
    # A camera contributes at most one vote even when both box and marks agree.
    score = sum(max(1 - errors.get(v, 2.) / 1.15, .30 * regions.get(v, 0.)) for v in curves)
    return score, errors, regions


def _wire_affinity(obj, rows, audit, curves, planner):
    """Match a reported instance to a physical path, without any pin labels."""
    score, errors, regions = _wire_score(rows, curves, planner)
    # Coarse boxes often include one lead or clip the ends. Compare the
    # whole span in distinct views. A point near a crossing cannot vote twice.
    centers = {v: (path.min(0)+path.max(0))/2 for v, path in curves.items()}
    votes = center_votes(rows, centers, planner)
    if len(votes) >= 2:
        for v, d in votes.items():
            regions[v] = max(regions.get(v, 0.), 1 - .35*d)
        score = sum(max(1 - errors.get(v, 2.)/1.15, .30*regions.get(v, 0.)) for v in curves)
    # A full-span match in the calibrated top image can distinguish same-color
    # tracks even when the cross-view matches have drifted to another instance.
    if obj['category'] == 'wire' and planner.top in curves:
        path = curves[planner.top]
        extent = np.r_[path.min(0), path.max(0)]
        pitch = planner.pitches[planner.top]
        for row in rows:
            if row['view_id'] != planner.top:
                continue
            error = np.abs(extent - row['rect_native']) / pitch
            if error.mean() <= 1.4 and error.max() <= 2.25:
                value = float(.62 - .2*error.mean())
                regions[planner.top] = max(regions.get(planner.top, 0.), value)
                score = max(score, value)
    if not regions and not any(err <= .8 for err in errors.values()):
        score = 0.
    if obj['category'] == 'led':
        if (votes.get(planner.top, np.inf) > 1. or len(audit['side_coverage']) < 2
                or min(audit['side_coverage'].values()) < .9 or audit['bridged_gaps']
                or any(p.get('hole') for p in obj['pins'])):
            return None
        # A compact top anchor plus a continuous jacket and independently
        # observed landings in both side views can disambiguate the category.
        if any(min(audit['landing_support'][v]) < .75 for v in audit['side_coverage']):
            return None
        regions.setdefault(planner.top, 1. - .35*votes[planner.top])
        score = max(score, .5 - .2*votes[planner.top])
    return score, errors, regions


def _wires(tools, objects, sources, frames, register, inventory):
    palette = ('yellow', 'green', 'blue', 'orange', 'red', 'black')
    geometry = tools.jumper_geometry()
    planner = geometry.planner
    available = tools._available_originals()
    entries = tools.images.known.get('external_identity_evidence', ())
    by_color = defaultdict(list)
    for obj in objects:
        if obj['category'] in ('wire', 'led'):
            color = single_wire_color(obj, include_id=False, include_visual_notes=True, allowed=set(palette))
            if color is None and obj['category'] == 'wire':
                # E.g. "yellow crossing blue": use the shape to adjudicate, never word order.
                possible = extract_wire_colors(obj.get('description', ''), allowed=set(palette))
                matches = set()
                for candidate in sorted(possible):
                    for _, curves in geometry.candidates(candidate):
                        path = curves[planner.top]
                        extent = np.r_[path.min(0), path.max(0)]
                        if any(row['view_id'] == planner.top and
                               np.max(np.abs(extent - row['rect_native'])) < 1.5*planner.pitches[planner.top]
                               for row in sources[obj['id']]):
                            matches.add(candidate)
                if len(matches) == 1:
                    color = matches.pop()
            by_color[color].append(obj)
    # Generate all colors, even those omitted from the first inventory.
    for color in palette:
        candidates = geometry.candidates(color)
        if not candidates:
            continue
        pool = by_color[color]
        trees = {}
        for v in frames:
            tracks = planner.tracks(v, color)
            if tracks:
                trees[v] = cKDTree(np.concatenate([t.tree.data for t in tracks]))
        scores = np.zeros((len(pool), len(candidates)))
        evidence = {}
        for i, obj in enumerate(pool):
            owner = obj['id']
            for j, (audit, curves) in enumerate(candidates):
                match = _wire_affinity(obj, sources[owner], audit, curves, planner)
                if match is None:
                    continue
                score, errors, regions = match
                isolated = (obj['category'] == 'wire' and len(pool) == len(candidates) == 1 and not by_color.get(None)
                            and not any(e.get('recorded_insulation_color') == color for e in entries)
                            and geometry._isolated_color(audit))
                scores[i, j] = max(score, .35 if isolated else 0.)
                evidence[i, j] = errors, regions
        bound = {j: (i, gap) for i, j, gap in assign(scores)}
        assigned = {i for i, _ in bound.values()}
        for j, (audit, curves) in enumerate(candidates):
            marks = {}
            for v, path in curves.items():
                if v in trees and (pair := mark_wire(path, trees[v], planner.pitches[v])):
                    marks[v] = _bound(path, .35 * planner.pitches[v], frames[v]), pair
            if len(marks) < 2:
                inventory.physical_inventory.append(dict(action='unresolved', category='wire',
                                                         color=color, candidate=j, reason='insufficient_marks'))
                continue
            if j in bound:
                i, gap = bound[j]
                obj = pool[i]
                owner = obj['id']
                errors, regions = evidence[i, j]
                support = sorted(set(regions) | {v for v, err in errors.items() if err <= .8})
                basis = 'wire_interior' if support else 'isolated_color_only'
            else:
                # Leave a disputed assignment for review. Do not count it as a new wire.
                unmatched = [obj for i, obj in enumerate(pool) if i not in assigned]
                if (scores[:, j].any() or unmatched or by_color.get(None) or len(marks) < 3
                        or min(audit['side_coverage'].values()) < .85
                        or any(set(audit['holes']) & set(other['holes']) for k, (other, _) in enumerate(candidates)
                               if j != k)
                        or any(geometry.external_overlap(color, [dict(view_id=v, body_points_native=pair)], entries)
                               for v, (_, pair) in marks.items())):
                    inventory.physical_inventory.append(dict(action='unresolved', category='wire',
                                                             color=color, candidate=j))
                    continue
                owner = add_body(inventory, 'wire', marks, available, color+' jumper')
                # Geometry is the sole source. Do not recycle generated points as model votes.
                basis, support, gap, errors, regions = 'physical_track', [], None, {}, {}
            if register(owner, marks, basis, dict(color=color, margin=gap, choices=len(candidates),
                                                  region=regions, error=errors, candidate=j)):
                if inventory.instances[owner]['category'] == 'led':
                    inventory.physical_inventory.append(dict(action='reclassify', owner=owner,
                                                             previous=inventory.instances[owner], category='wire'))
                    inventory.instances[owner] = dict(id=owner, category='wire', description=color+' jumper',
                                                      pins=[unknown_pin(pin) for pin in CATALOG['wire']])
                key = color, tuple(sorted(frames))
                tools.wire_assignments.setdefault(key, {})[owner] = (j, dict(
                    identity_views=support, mark_error_pitches=errors, identity_basis=basis))


def _passive_assign(ids, sources, tracks, planner, register, inventory, category, basis):
    scores = np.zeros((len(ids), len(tracks)))
    close = {}
    for j, (centers, marks, _) in enumerate(tracks):
        for i, owner in enumerate(ids):
            errors = affinities(sources[owner], {v: [xy] for v, xy in centers.items()}, planner)
            votes = center_votes(sources[owner], centers, planner) if inventory is not None else {}
            close[i, j] = {v for v, d in votes.items() if d < .85 and errors.get(v, 0.) < .85}
            if category == 'resistor':
                if sum(x < 1.15 for x in errors.values()) >= 2:
                    scores[i, j] = sum(max(0., 1 - x / 1.2) for x in errors.values())
            else:
                scores[i, j] = sum(max(0., 1 - err / .85) for err in errors.values())
            if len(votes) >= 2 or (len(marks) >= 3 and votes):
                # A coarse box is a weak association to a separately triangulated body.
                # Keep it below surface support and let the global competitor test veto ties.
                scores[i, j] = max(scores[i, j], sum(.5 - .12*d for d in votes.values()))
    # Merge only if both sightings uniquely localize the same physical center in two cameras.
    if inventory is not None:
        for j in range(len(tracks)):
            duplicates = [i for i in range(len(ids)) if len(close[i, j]) >= 2 and
                          np.count_nonzero(scores[i]) == 1 and scores[i, j] > 0]
            if len(duplicates) > 1:
                first, *others = sorted(duplicates, key=lambda i: -scores[i, j])
                for i in others:
                    shared = close[i, j] & close[first, j]
                    if len(shared) < 2:
                        continue
                    # Separate boxes near the same track may be neighboring components.
                    def boxes(index):
                        return {r['view_id']: np.array(r['rect_native']) for r in sources[ids[index]]}
                    left, right = boxes(i), boxes(first)
                    if sum(np.all(np.maximum(left[v][:2], right[v][:2]) <
                                  np.minimum(left[v][2:], right[v][2:])) for v in shared) < 2:
                        continue
                    if not merge_observations(inventory, {ids[i]: ids[first]},
                                              corroborated={frozenset((ids[i], ids[first]))}):
                        inventory.identity_merges[-1]['basis'] = 'unique_multiview_body'
                        scores[i] = 0
    bound = {j: (i, gap) for i, j, gap in assign(scores)}
    for j, (centers, marks, detail) in enumerate(tracks):
        if j in bound:
            i, gap = bound[j]
            owner = ids[i]
        elif inventory is not None:
            # Demand complete multiview corroboration and no compatible unassigned ID.
            remaining = (set(ids) & inventory.instances.keys()) - {ids[i] for i, _ in bound.values()}
            if scores[:, j].any() or remaining or len(marks) < 3:
                inventory.physical_inventory.append(dict(action='unresolved', category=category, candidate=j))
                continue
            available = {f['view_id']: image for image, f in inventory.frames.items()}
            owner = add_body(inventory, category, marks, available, basis.replace('_', ' '))
            gap = None
        else:
            continue
        register(owner, marks, basis, dict(margin=gap, choices=len(tracks), candidate=j, **detail))


def _resistors(ids, sources, observed, reader, planner, frames, register, inventory):
    tracks = []
    for body in collect_bodies(observed, reader, planner.board_y):
        centers = {observed[k].metadata['view_id']: xy for k, xy in body['centers'].items()}
        marks = {}
        for v, point in centers.items():
            delta = np.array([min(4., .18 * planner.pitches[v]), 0.])
            marks[v] = body_rect(frames[v], point), [point - delta, point + delta]
        tracks.append((centers, marks, {}))
    _passive_assign(ids, sources, tracks, planner, register, inventory, 'resistor', 'banded_resistor')


def _trimmer(owner, fit, frames, register):
    if not unique_geometry_association(fit) or fit.get('seating', {}).get('status') != 'seated_geometry_supported':
        return
    marks = {}
    for v in fit['body_views']:
        x, y, r, b = fit['visual'][v]['box']
        red, green, blue = frames[v].rgb[y:b, x:r].transpose(2, 0, 1)
        yy, xx = np.nonzero((blue - red > .16) & (blue - green > .08) & (green - red > .04))
        if not len(xx):
            continue
        points = np.c_[xx + x, yy + y]
        target = np.array([(x + r) / 2, (y + b) / 2]) + [[-.12 * (r - x), 0], [.12 * (r - x), 0]]
        pair = points[cKDTree(points).query(target)[1]]
        if np.linalg.norm(pair[0] - pair[1]) > .2 * (r - x):
            marks[v] = [x, y, r, b], pair
    register(owner, marks, 'seated_trimmer', dict(rmse=fit['rmse'], margin=fit['margin']))


def _surface_pair(pixels, frame, pitch):
    center = pixels.mean(axis=0)
    axis = np.linalg.eigh(np.cov(pixels.T))[1][:, -1]
    targets = center + np.array([[-.13], [.13]]) * pitch * axis
    points = pixels[cKDTree(pixels).query(targets)[1]]
    return _bound(pixels, .08 * pitch, frame), points


def _shared_height(centers, frames, planner, reader, height_range, tolerance):
    """All projected centers must agree at one height above the board."""
    top = planner.top
    for h in np.linspace(*height_range, 36):
        world = reader.ray_at_height(frames[top], centers[top], planner.board_y + h * planner.world_pitch)
        if all(np.linalg.norm(reader.projected(frames[v].view['camera'], world) - point)
               <= tolerance * planner.pitches[v] for v, point in centers.items() if v != top):
            return True
    return False


def _disc_track(anchor, center, frames, planner, kernels):
    """Follow an observed ceramic body across cameras along its calibrated height band."""
    source = _amber_body(frames[anchor], center, planner.pitches[anchor], edge_on=anchor == planner.top)
    if source is None:
        return
    reader = kernels['trace_evidence']
    masks = {anchor: source}
    center = source.mean(axis=0)
    for view, frame in frames.items():
        if view == anchor:
            continue
        band, = planner.bands(anchor, view, [center], height_steps=np.linspace(.35, 3.2, 22))
        pitch = planner.pitches[view]
        for point in band:
            mask = _amber_body(frame, point, pitch, edge_on=view == planner.top)
            if mask is None:
                continue
            other = mask.mean(axis=0)
            world = kernels['wire_join'].intersect_rays(frames[anchor], frame, center, other)
            if not .35 <= (world[1] - planner.board_y) / planner.world_pitch <= 3.2:
                continue
            if any(np.linalg.norm(reader.projected(frames[v].view['camera'], world) - xy)
                   > .18 * planner.pitches[v] for v, xy in [(anchor, center), (view, other)]):
                continue
            if view in masks and np.linalg.norm(masks[view].mean(axis=0) - other) > .25 * pitch:
                return
            masks[view] = mask
    centers = {v: m.mean(axis=0) for v, m in masks.items()}
    if (len(masks) >= 2 and planner.top in masks
            and _shared_height(centers, frames, planner, reader, (.35, 3.2), .35)):
        return masks


def _discs(ids, sources, frames, planner, kernels, register, inventory=None):
    # Each camera proposes independently. A misplaced mark cannot veto another
    # camera's observation. Merge repeated projections of the same overhead body.
    tracks = []
    top = planner.top
    seeds = [(row['view_id'], np.mean(row['body_points_native'], axis=0)) for owner in ids
             for row in sources[owner] if row['view_id'] in frames and row.get('body_points_native')]
    if inventory is not None:
        seeds.extend((top, xy) for xy in disc_seeds(planner.hsv[top], planner.pitches[top]))
    for anchor, seed in seeds:
        masks = _disc_track(anchor, seed, frames, planner, kernels)
        if not masks:
            continue
        center = masks[top].mean(axis=0)
        same = next((i for i, (_, other) in enumerate(tracks)
                     if np.linalg.norm(other[top].mean(axis=0) - center) < .5 * planner.pitches[top]), None)
        if same is None:
            tracks.append((anchor, masks))
        elif len(masks) > len(tracks[same][1]):
            tracks[same] = anchor, masks
    bodies = [({v: m.mean(axis=0) for v, m in masks.items()},
               {v: _surface_pair(m, frames[v], planner.pitches[v]) for v, m in masks.items()},
               dict(anchor=anchor)) for anchor, masks in tracks]
    _passive_assign(ids, sources, bodies, planner, register, inventory, 'capacitor', 'ceramic_disc')


def _disc(owner, sources, frames, planner, kernels, register):
    _discs([owner], {owner: sources}, frames, planner, kernels, register)


def _transistor(owner, sources, frames, planner, reader, register):
    # A model point can miss the roof. Search the original region for one D-shaped molding.
    regions = {row['view_id']: row['rect_native'] for row in sources}
    if planner.top not in regions:
        return
    top = frames[planner.top]
    pitch = planner.pitches[planner.top]
    x, y, r, b = regions[planner.top]
    if max(r - x, b - y) > 6 * pitch:
        return
    grid = np.mgrid[x:r:9j, y:b:9j].reshape(2, -1).T
    roof = _local_body_mask(top, [grid], pitch)
    if roof is None:
        return
    face = _flat_face(roof, top, planner.board_y, reader, pitch)
    centers = {planner.top: roof.mean(axis=0)}
    marks = {planner.top: _surface_pair(roof, top, pitch)}
    for view, frame in frames.items():
        if view == planner.top or view not in regions:
            continue
        mask = side_silhouette(top, roof, frame, planner, reader)
        if mask is None:
            continue
        x, y, r, b = regions[view]
        u, v = mask.mean(axis=0)
        if x <= u <= r and y <= v <= b:
            marks[view] = _surface_pair(mask, frame, planner.pitches[view])
            centers[view] = mask.mean(axis=0)
    # Two sides can establish identity even if the flat face cannot establish pin order.
    if face is None and len(marks) < 3:
        return
    if _shared_height(centers, frames, planner, reader, (.55, 3.8), .65):
        register(owner, marks, 'to92_housing', dict(anchor=planner.top, flat_face=face is not None))


def register_instances(inventory, tools):
    """Use the same inventory snapshot for all assignments. No pin or reference labels enter the scores."""
    objects = [obj for ident, obj in inventory.instances.items()
               if ident in inventory.anchors and ident not in inventory.given
               and not any(p.get('external') or p.get('connection_state') == 'open' for p in obj.get('pins', ()))]
    available = tools._available_originals()
    if len(available) < 2:
        return
    deliveries = [item for item in inventory.originals if item.frame['observation'] in available.values()]
    kernels = readers()[0]
    reader = kernels['trace_evidence']
    observed = observed_frames(tools.images, deliveries, reader.Frame)
    frames = {frame.metadata['view_id']: frame for frame in observed.values()}
    planner = tools._track_planner()
    if frames.keys() != planner.hsv.keys() or planner.top not in frames:
        return
    sources = _sources(inventory)
    original_ids = set(inventory.instances)

    def register(owner, marks, basis, evidence):
        updates = {}
        for view, (box, pair) in marks.items():
            points = np.asarray(pair)
            if (not np.isfinite(points).all() or np.linalg.norm(points[0] - points[1]) < 1
                    or (points < box[:2]).any() or (points >= box[2:]).any()):
                continue
            updates[available[view]] = [int(n) for n in box], points.tolist()
        if len(updates) < 2:
            if owner not in original_ids:
                # A provisional anchor cannot outlive a failed multiview registration.
                inventory.anchors.pop(owner)
                inventory.instances.pop(owner)
                inventory.physical_inventory[-1].update(action='unresolved', reason='invalid_marks')
            return False
        inventory.register_body(owner, updates, basis, evidence)
        if owner not in original_ids:
            inventory.assignments[owner]['previous'] = []
        return True

    discover_dip8(inventory, tools, frames, objects, register)
    probes = [o['id'] for o in objects if o['category'] == 'scope_probe']
    if len(probes) == 1:
        register_probe(probes[0], sources[probes[0]], observed, tools.images, planner, register)
    _wires(tools, objects, sources, frames, register, inventory)
    resistors = [o['id'] for o in objects if o['category'] == 'resistor']
    _resistors(resistors, sources, observed, reader, planner, frames, register, inventory)
    pots = [o['id'] for o in objects if o['category'] == 'potentiometer']
    if len(pots) == 1:
        _trimmer(pots[0], tools.housing_fit(frames), frames, register)

    caps = [o['id'] for o in objects if o['category'] == 'capacitor' and not o.get('polarized')
            and not (o.get('params') or {}).get('polarized')]
    _discs(caps, sources, frames, planner, kernels, register, inventory)
    transistors = [o['id'] for o in objects if o['category'] == 'npn']
    if len(transistors) == 1:
        owner = transistors[0]
        _transistor(owner, sources[owner], frames, planner, reader, register)
