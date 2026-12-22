"""Track an attached neutral wire without choosing a board hole."""

from collections import deque
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import find_objects, label
from scipy.spatial import cKDTree


EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "e2_trace_preflight_20261207"))
from trace_evidence import anchor_point, projected, ray_at_height, rounded, unit, wire_color


NEIGHBORS = tuple((x, y) for y in (-1, 0, 1) for x in (-1, 0, 1) if x or y)
STRUCTURE = np.ones((3, 3), bool)
_CACHED = {}
_BRIDGES = {}
_BORDERS = {}
_TRACKS = {}


def skeleton(mask):
    """Thin strokes while retaining their 8-connected topology."""
    image = np.pad(mask, 1)
    center = image[1:-1, 1:-1]
    neighbors = (image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:],
                 image[2:, 2:], image[2:, 1:-1], image[2:, :-2],
                 image[1:-1, :-2], image[:-2, :-2])
    changed = True
    while changed:
        changed = False
        for side in (0, 1):
            degree = sum((p.astype(np.uint8) for p in neighbors))
            transitions = sum(((~a & b).astype(np.uint8)
                               for a, b in zip(neighbors, neighbors[1:] + neighbors[:1])))
            north, east, south, west = neighbors[::2]
            keep = (north & east & south | east & south & west if side else
                    north & east & west | north & south & west)
            remove = center & (degree >= 2) & (degree <= 6) & (transitions == 1) & ~keep
            if remove.any():
                center[remove] = False
                changed = True
    return center


def pitch_of(frame):
    return frame.local_pitch(np.asarray(frame.luma.shape[::-1]) * .5)


def stroke_graph(frame):
    key = frame.raw_sha256
    if key in _CACHED:
        return _CACHED[key]
    mask = wire_color(frame.rgb, "black")
    labels, _ = label(mask, structure=STRUCTURE)
    pitch = pitch_of(frame)
    coords = {}
    for ident, slices in enumerate(find_objects(labels), 1):
        height, width = (end.stop - end.start for end in slices)
        # A whole aperture has little spatial extent, unlike an elongated jacket fragment.
        if max(height, width) < .92 * pitch:
            continue
        region = skeleton(labels[slices] == ident)
        points = np.argwhere(region)[:, ::-1] + [slices[1].start, slices[0].start]
        coords.update({tuple(point): ident for point in points})
    edges = {}
    for x, y in coords:
        node = (x, y)
        edges[node] = [q for dx, dy in NEIGHBORS
                       if (q := (x + dx, y + dy)) in coords
                       and not (dx and dy and ((x + dx, y) in coords or (x, y + dy) in coords))]
    points = np.array(sorted(coords), dtype=int).reshape(-1, 2)
    result = (edges, points, cKDTree(points), pitch)
    if len(_CACHED) >= 18:
        _CACHED.pop(next(iter(_CACHED)))
    _CACHED[key] = result
    return result


def path_length(path):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def angular_cost(path, pitch):
    """Penalize switching to a crossing strand in the interior of a route."""
    distance = path_length(path)
    step = .24 * pitch
    grid = np.arange(step, distance[-1], step)
    if len(grid) < 4:
        return 0.0
    sampled = np.stack([np.interp(grid, distance, path[:, axis]) for axis in range(2)], axis=1)
    segments = sampled[2:] - sampled[:-2]
    norms = np.linalg.norm(segments, axis=1)
    if np.any(norms < 1e-6):
        return 2.0
    direction = segments / norms[:, None]
    angles = np.maximum(0, .81 - (direction[:-1] * direction[1:]).sum(axis=1))
    return float(angles.max(initial=0.) + .3 * angles.sum())


def unbranched_heading(node, edges, distance):
    path = [node]
    while len(edges[path[-1]]) <= 2 and len(path) < distance:
        available = [near for near in edges[path[-1]] if near not in path[-2:]]
        if len(available) != 1:
            break
        path.append(available[0])
    return unit(np.asarray(path[0]) - np.asarray(path[-1])) if len(path) >= 4 else None


def gap_links(frame, edges, pitch):
    """Bridge only short gaps with visible colored foreground and aligned ends."""
    cache_key = frame.raw_sha256
    if cache_key in _BRIDGES:
        return _BRIDGES[cache_key]
    tips = sorted(node for node, adjacent in edges.items() if len(adjacent) == 1)
    if not tips:
        return {}
    tree = cKDTree(tips)
    heads = {point: unbranched_heading(point, edges, max(5, round(.31 * pitch))) for point in tips}
    candidates = {tip: [] for tip in tips}
    for i, j in tree.query_pairs(1.25 * pitch):
        a, b = tips[i], tips[j]
        if heads[a] is None or heads[b] is None:
            continue
        start, end = np.asarray(a), np.asarray(b)
        delta = end - start
        span = np.linalg.norm(delta)
        if span < 2.0:
            continue
        direction = unit(delta)
        chroma = np.ptp(frame.sample(np.linspace(start, end, 11)[2:-2]), axis=1)
        colored = (chroma >= .12).sum()
        alignments = (heads[a] @ direction, heads[b] @ -direction)
        if colored < 4 or min(alignments) < (.40 if colored >= 6 else .62):
            continue
        rank = float(2 - sum(alignments) + .5 * span / pitch - .09 * colored)
        candidates[a].append((rank, b))
        candidates[b].append((rank, a))
    preferred = {}
    for point, options in candidates.items():
        options.sort()
        if options and (len(options) == 1 or options[1][0] - options[0][0] > .12):
            preferred[point] = options[0][1]
    result = {point: [other] for point, other in preferred.items() if preferred.get(other) == point}
    if len(_BRIDGES) >= 18:
        _BRIDGES.pop(next(iter(_BRIDGES)))
    _BRIDGES[cache_key] = result
    return result


def candidates_from(frame, seed, *, transfer=False):
    base, points, tree, pitch = stroke_graph(frame)
    if len(points) == 0:
        return []
    distance, index = tree.query(seed)
    if distance > .48 * pitch:
        return []
    root = tuple(points[index])
    links = gap_links(frame, base, pitch)
    parents = {root: None}
    queue = deque([root])
    while queue and len(parents) < 6500:
        present = queue.popleft()
        for node in base[present] + links.get(present, []):
            if node not in parents:
                parents[node] = present
                queue.append(node)
    endpoints = [node for node in parents if len(base[node]) == 1 and node not in links and node != root]
    results = []
    width, height = frame.luma.shape[::-1]
    for end in endpoints:
        path = [end]
        while parents[path[-1]] is not None:
            path.append(parents[path[-1]])
        polyline = np.array(path[::-1], float)
        length = path_length(polyline)[-1]
        if length < 1.45 * pitch or np.linalg.norm(polyline[-1] - polyline[0]) < .96 * pitch:
            continue
        side = min(end[0], width-1-end[0], end[1], height-1-end[1])
        rank = angular_cost(polyline, pitch) + (.12 if side < .18 * pitch else 0)
        rank -= .05 * min(length / pitch, 9.)
        if len(polyline) <= 4 or rank > 1.15:
            continue
        results.append((rank, polyline))
    return sorted(results, key=lambda pair: pair[0])[:6 if transfer else 4]


def border_paths(frame):
    cache_key = frame.raw_sha256
    if cache_key in _BORDERS:
        return _BORDERS[cache_key]
    edges, points, _, pitch = stroke_graph(frame)
    width, height = frame.luma.shape[::-1]
    chosen = []
    for x, y in points:
        if len(edges[(x, y)]) == 1 and min(x, y, width-1-x, height-1-y) <= .46 * pitch:
            chosen.append(np.array([x, y]))
    paths = {}
    for seed in chosen:
        for rank, route in candidates_from(frame, seed, transfer=True):
            paths.setdefault((tuple(route[0]), tuple(route[-1])), (rank, route))
    if len(_BORDERS) >= 18:
        _BORDERS.pop(next(iter(_BORDERS)))
    _BORDERS[cache_key] = list(paths.values())
    return _BORDERS[cache_key]


def sample_distance(path, spacing):
    arc = path_length(path)
    grid = np.arange(0, arc[-1], spacing)
    grid = np.append(grid, arc[-1])
    coords = np.stack([np.interp(grid, arc, path[:, axis]) for axis in range(2)], axis=1)
    return coords


def projection_bands(source, target, source_path, plane):
    source_pitch = pitch_of(source)
    sampled = sample_distance(source_path, .55 * source_pitch)[1:-1]
    if len(sampled) < 3:
        return None
    camera = target.view["camera"]
    return np.array([[projected(camera, ray_at_height(source, point, height))
                      for height in np.linspace(plane-.10, plane+6., 35)]
                     for point in sampled])


def projection_rank(target, bands, target_path):
    """Align ordered samples along their calibrated ray bands; no terminal hole is consulted."""
    if bands is None:
        return None
    target_pitch = pitch_of(target)
    tested = sample_distance(target_path, .13 * target_pitch)
    errors = np.linalg.norm(bands[:, :, None, :] - tested[None, None], axis=3).min(axis=1) / target_pitch
    available = np.isfinite(errors).all(axis=1)
    errors = errors[available]
    if len(errors) < 3:
        return None
    errors = np.clip(errors, 0, 2.)
    queue = errors[0].copy()
    for row in errors[1:]:
        queue = row + np.r_[np.inf, np.minimum.accumulate(queue[:-1])]
    result = float(queue.min() / len(errors))
    return result if result <= .32 else None


def same_prefix(first, other, pitch):
    """Compare the starting strand before any terminal alternatives branch."""
    if np.linalg.norm(first[0] - other[0]) > .60 * pitch:
        return False
    a = sample_distance(first, .50 * pitch)[1]
    b = sample_distance(other, .50 * pitch)[1]
    return bool(unit(a - first[0]) @ unit(b - other[0]) > .75)


def public_anchors(record):
    target = record["target"]
    identity = set(target["locked_roles"].values())
    return [row for row in target.get("public_visual_anchors", [])
            if row.get("insulation_color") == "black" and row.get("external") in identity]


def hypotheses(record, frames, plane, competing_anchors):
    anchors = public_anchors(record)

    def anchor_key(anchor):
        view = anchor["observation"]
        return view, anchor["external"], tuple(anchor_point(frames[view], anchor))

    key = (tuple(sorted((obs, frame.raw_sha256) for obs, frame in frames.items())), plane,
           tuple(sorted(map(anchor_key, anchors))), tuple(sorted(map(anchor_key, competing_anchors))))
    if key in _TRACKS:
        return _TRACKS[key]
    paths = {}
    diagnostics = {"source_routes": [], "paired_routes": [], "transferred_anchors": {}}
    for anchor in anchors:
        source = frames[anchor["observation"]]
        seed = anchor_point(source, anchor)
        primary = candidates_from(source, seed)
        diagnostics["source_routes"].append({"view": source.observation, "anchor_native": rounded(seed),
            "routes": [{"rank": float(round(rank, 3)), "terminal_native": rounded(route[-1]),
                        "path_native": rounded(route[::5].tolist() + [route[-1].tolist()])}
                       for rank, route in primary]})
        if not primary:
            continue
        source_best = primary[:1]
        paths.setdefault(source.observation, []).extend(path for _, path in source_best)
        for obs, frame in frames.items():
            if obs == source.observation:
                continue
            matches = []
            bands = projection_bands(source, frame, source_best[0][1], plane)
            for target_rank, candidate in border_paths(frame):
                if any(item.get("observation") == obs
                       and np.linalg.norm(anchor_point(frame, item) - candidate[0]) <= .46 * pitch_of(frame)
                       for item in competing_anchors):
                    continue
                cost = projection_rank(frame, bands, candidate)
                if cost is not None:
                    matches.append((cost + .15 * target_rank, candidate))
            matches.sort(key=lambda row: row[0])
            diagnostics["paired_routes"].append({"view": obs, "matches": [
                {"rank": float(round(cost, 3)), "first_native": rounded(path[0]), "last_native": rounded(path[-1])}
                for cost, path in matches[:5]]})
            if not matches:
                continue
            best_cost, best = matches[0]
            pitch = pitch_of(frame)
            competing = [cost for cost, item in matches[1:] if not same_prefix(best, item, pitch)]
            margin = min(competing) - best_cost if competing else None
            if margin is not None and margin < .10:
                continue
            for cost, path in matches:
                if not same_prefix(best, path, pitch) or cost - best_cost >= .12:
                    continue
                paths.setdefault(obs, []).append(path)
                provenance = {"point_native": rounded(path[0]), "terminal_native": rounded(path[-1]),
                              "source_view": source.observation, "source_anchor_native": rounded(seed),
                              "source_path_native": rounded(source_best[0][1][::5].tolist()
                                                            + [source_best[0][1][-1].tolist()]),
                              "match_rank": float(round(cost, 3)),
                              "competing_prefix_margin": float(round(margin, 3)) if margin is not None else None,
                              "unique_prefix": True}
                diagnostics["transferred_anchors"].setdefault(obs, []).append(provenance)
    result = {"paths": paths, "diagnostics": diagnostics}
    if len(_TRACKS) >= 24:
        _TRACKS.pop(next(iter(_TRACKS)))
    _TRACKS[key] = result
    return result


def transfer_for(result, obs, path):
    return next((row for row in result["diagnostics"]["transferred_anchors"].get(obs, [])
                 if row["point_native"] == rounded(path[0]) and row["terminal_native"] == rounded(path[-1])), None)


def shares_terminal_stroke(path, other, pitch):
    if np.linalg.norm(path[-1] - other[-1]) > .35 * pitch:
        return False
    a = sample_distance(path[::-1], .16 * pitch)[:8]
    b = sample_distance(other[::-1], .12 * pitch)[:11]
    distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2).min(axis=1)
    return bool((distances < .18 * pitch).sum() >= 6)


def track(record, frames, holes, plane, *, competitors=()):
    """Return native paths tied to instrument appearance; contact remains a separate test."""
    del holes
    identity = set(record["target"]["locked_roles"].values())
    others = [item for item in competitors
              if identity.isdisjoint(item["target"]["locked_roles"].values()) and public_anchors(item)]
    evidence = hypotheses(record, frames, plane, [anchor for item in others for anchor in public_anchors(item)])
    observed = [(item, hypotheses(item, frames, plane, public_anchors(record) +
                                 [anchor for adjacent in others if adjacent is not item
                                  for anchor in public_anchors(adjacent)])) for item in others]
    paths = {}
    rejected = list()
    for obs, alternatives in evidence["paths"].items():
        pitch = pitch_of(frames[obs])
        for path in alternatives:
            match = transfer_for(evidence, obs, path)
            claimant = None
            if match is not None:
                for other_record, other in observed:
                    for other_path in other["paths"].get(obs, []):
                        if not shares_terminal_stroke(path, other_path, pitch):
                            continue
                        competing = transfer_for(other, obs, other_path)
                        if competing is None or competing["match_rank"] + .11 < match["match_rank"]:
                            claimant = other_record["id"]
                            break
                    if claimant is not None:
                        break
            if claimant is None:
                paths.setdefault(obs, []).append(path)
            else:
                rejected.append({"view": obs, "terminal_native": rounded(path[-1]), "competing_record": claimant,
                                 "reason": "terminal_stroke_has_stronger_independent_source"})
    diagnostics = {**evidence["diagnostics"], "rejected_competing_branches": rejected}
    return {"paths": paths, "diagnostics": diagnostics}
