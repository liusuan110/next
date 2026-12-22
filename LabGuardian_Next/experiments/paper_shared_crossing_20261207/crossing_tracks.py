"""Enumerate source-anchored branches around a shared black-wire crossing."""

from collections import deque

import numpy as np

from neutral_tracks import anchor_point, gap_links, path_length, public_anchors, stroke_graph
from rail_seats import measure_track, verify_group


def traverse(frame, seed):
    edges, pixels, tree, pitch = stroke_graph(frame)
    distance, index = tree.query(seed)
    if not len(pixels) or distance > .38 * pitch:
        return None
    root = tuple(pixels[index])
    gaps = gap_links(frame, edges, pitch)
    parent, queue = {root: None}, deque([root])
    while queue:
        if len(parent) >= 6500:
            return None
        point = queue.popleft()
        for neighbor in edges[point] + gaps.get(point, []):
            if neighbor not in parent:
                parent[neighbor] = point
                queue.append(neighbor)
    return root, parent, edges, gaps, pitch


def visible_terminal_branches(frame, component, other_root):
    root, parent, edges, gaps, pitch = component
    for tip in parent:
        if tip in {root, other_root} or len(edges[tip]) != 1 or tip in gaps:
            continue
        cap = np.asarray(tip)
        candidates = frame.neighbouring_holes(cap, 1)
        if len(candidates) == 0 or np.linalg.norm(frame.xy[candidates[0]] - cap) > pitch:
            continue
        nodes = [tip]
        while parent[nodes[-1]] is not None:
            nodes.append(parent[nodes[-1]])
        if other_root in nodes:
            continue
        route = np.asarray(nodes[::-1], dtype=float)
        if len(route) >= 8 and path_length(route)[-1] >= 1.45 * pitch:
            yield route


def shared_entries(records, frames):
    """Require two different tagged roots on one common camera and no guess at an entry."""
    if len(records) != 2:
        return None
    first, second = [public_anchors(record) for record in records]
    if len(first) != 1 or len(second) != 1 or first[0]["observation"] != second[0]["observation"]:
        return None
    view = first[0]["observation"]
    if view not in frames:
        return None
    seeds = [anchor_point(frames[view], anchor[0]) for anchor in (first, second)]
    return view, seeds


def enumerate_shared(records, frames, holes, plane, images):
    """Provide every corroborated terminal reachable from each entry through the shared stroke."""
    entries = shared_entries(records, frames)
    if entries is None:
        return None
    view, seeds = entries
    frame = frames[view]
    components = [traverse(frame, seed) for seed in seeds]
    if any(component is None for component in components):
        return None
    first, second = components
    if first[0] == second[0] or second[0] not in first[1]:
        return None
    options = {}
    for record, component, other in zip(records, components, components[::-1], strict=True):
        candidates = {}
        for path in visible_terminal_branches(frame, component, other[0]):
            measurements, _ = measure_track(record, frames, holes, plane, images, view, path, {})
            for observed in measurements:
                if observed["paired"]:
                    candidates.setdefault(observed["hole"], []).append({"path": path, "contact": observed})
        options[record["id"]] = candidates
    return view, options


def verify_shared_crossing(records, frames, holes, plane, images, tracks):
    """Override a contested observation only when the full joint assignment is stable."""
    from reverse_support import resolve_joint_crossing

    shared = enumerate_shared(records, frames, holes, plane, images)
    if shared is None:
        return None
    view, candidates = shared
    selected, audit = resolve_joint_crossing(view, candidates, frames)
    reference = verify_group(records, frames, holes, plane, images, tracks)
    outcomes = {}
    for ident, by_hole in candidates.items():
        previous = reference[ident]
        touched = {hole: [{"cap_native": item["path"][-1].tolist(),
                           "supporting_observations": sorted(item["contact"]["observations"])}
                          for item in alternatives] for hole, alternatives in by_hole.items()}
        diagnostics = {**previous["diagnostics"], "joint_crossing": {"view": view, "candidate_caps": touched, **audit}}
        if ident not in selected:
            outcomes[ident] = {**previous, "diagnostics": diagnostics}
        else:
            outcomes[ident] = {"contacts": [selected[ident]], "proposals": [], "diagnostics": {
                **diagnostics, "reason": "joint_crossing_assignment_with_calibrated_seats"}}
    return outcomes
