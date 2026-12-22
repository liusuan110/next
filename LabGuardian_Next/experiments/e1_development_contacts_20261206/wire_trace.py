"""Public frame-margin seed tracing for an instrument lead's unresolved board end."""

from math import hypot

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra


MAX_PROPOSALS = 3
MAX_HOLE_DISTANCE = 1.05
NEIGHBORS = np.ones((3, 3), dtype=bool)


def insulation_mask(rgb, seed, kind):
    """Use color continuity from the recorded source, never circuit placement."""
    red, green, blue = np.moveaxis(rgb, -1, 0)
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    chroma = high - low
    if kind == "black":
        return (high <= 0.455) & (chroma <= 0.13)
    if kind not in {"red", "orange"}:
        return None

    # In a red-dominant pigment (G-B)/(R-B) separates red from orange and
    # largely survives shadows. Restrict neighboring hue to both the recorded
    # visual color and the actual color next to the public marker.
    order = (red >= green) & (red >= blue)
    hue = (green - blue) / np.maximum(red - blue, 1e-9)
    bounds = (-0.24, 0.30) if kind == "red" else (0.27, 0.78)
    family = order & (chroma >= 0.20) & (high >= 0.32) & (hue >= bounds[0]) & (hue <= bounds[1])
    x, y = seed
    ys = slice(max(0, y - 3), y + 4)
    xs = slice(max(0, x - 3), x + 4)
    sample = hue[ys, xs][family[ys, xs]]
    if len(sample) < 3:
        return None
    return family & (np.abs(hue - float(np.median(sample))) <= 0.24)


def seeded_component(mask, seed):
    x, y = seed
    yy, xx = np.nonzero(mask[max(0, y - 4):y + 5, max(0, x - 4):x + 5])
    if not len(xx):
        return None
    yy += max(0, y - 4)
    xx += max(0, x - 4)
    chosen = int(np.argmin((xx - x) ** 2 + (yy - y) ** 2))
    sy, sx = int(yy[chosen]), int(xx[chosen])
    labels, _ = ndimage.label(mask, structure=NEIGHBORS)
    value = int(labels[sy, sx])
    if not value:
        return None
    region = ndimage.find_objects(labels)[value - 1]
    component = labels[region] == value
    if not 20 <= int(component.sum()) <= 0.035 * mask.size:
        return None
    y0, x0 = (int(axis.start) for axis in region)
    return component, (sx - x0, sy - y0), (x0, y0)


def geodesic_paths(component, seed):
    """Shortest paths along 8-connected foreground pixels in the source image."""
    y, x = np.nonzero(component)
    ids = np.full(component.shape, -1, dtype=np.int32)
    ids[y, x] = np.arange(len(x))
    start = int(ids[seed[1], seed[0]])
    as_, bs, weights = [], [], []
    h, w = component.shape
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        yy, xx = y + dy, x + dx
        reachable = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        dest = ids[yy[reachable], xx[reachable]]
        present = dest >= 0
        as_.append(np.flatnonzero(reachable)[present])
        bs.append(dest[present])
        weights.append(np.full(int(present.sum()), hypot(dx, dy)))
    graph = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(as_), np.concatenate(bs))),
                              shape=(len(x), len(x)))
    lengths, predecessors = dijkstra(graph, directed=False, indices=start, return_predecessors=True)
    return x, y, lengths, predecessors


def ambiguous_distal_paths(shape, x, y, distances, total, pitch):
    # Two substantial, disconnected tails at multiple distances indicate a
    # merged same-color trace. An isolated narrow hole corner does not.
    cut = np.zeros(shape, dtype=bool)
    split = 0
    for fraction in (0.56, 0.70, 0.82):
        cut.fill(False)
        selected = np.isfinite(distances) & (distances >= fraction * total)
        cut[y[selected], x[selected]] = True
        groups, _ = ndimage.label(cut, structure=NEIGHBORS)
        sizes = np.bincount(groups.ravel())[1:]
        if np.count_nonzero(sizes >= max(12, pitch * 1.25)) > 1:
            split += 1
    return split >= 2


def trace_holes(image, item):
    marker = item.get("anchor_native")
    if not isinstance(marker, (list, tuple)) or len(marker) != 2 or not all(np.isfinite(v) for v in marker):
        return []
    if not image.contains(marker) or min(marker[0], marker[1], image.width - marker[0], image.height - marker[1]) > 96:
        return []
    seed = (int(round(marker[0])), int(round(marker[1])))
    if not image.contains(seed):
        return []
    color = item.get("recorded_insulation_color")
    mask = insulation_mask(image.rgb, seed, color)
    piece = seeded_component(mask, seed) if mask is not None else None
    if piece is None:
        return []
    component, actual_seed, offset = piece
    x, y, lengths, predecessors = geodesic_paths(component, actual_seed)
    furthest = int(np.argmax(lengths))
    total = float(lengths[furthest])
    if not np.isfinite(total) or total < 60:
        return []
    coarse = np.array((int(x[furthest]) + offset[0], int(y[furthest]) + offset[1]))
    if np.linalg.norm(coarse - marker) < max(58, 0.40 * total) or not image.projected:
        return []
    nearest = min(image.projected, key=lambda h: (float(np.linalg.norm(image.projected[h] - coarse)), h))
    pitch = image.pitch(nearest)
    if ambiguous_distal_paths(component.shape, x, y, lengths, total, pitch):
        return []
    tail = np.isfinite(lengths) & (lengths >= total - 0.30 * pitch)
    estimate = np.array((x[tail].mean() + offset[0], y[tail].mean() + offset[1]))
    if min(estimate[0], estimate[1], image.width - estimate[0], image.height - estimate[1]) <= 0.6 * pitch:
        return []

    # The saved path is an actual connected sequence, sampled for readable
    # provenance. Projection of each board hole uses this same image's camera.
    indices = [furthest]
    while predecessors[indices[-1]] >= 0:
        indices.append(int(predecessors[indices[-1]]))
    sampled = np.linspace(0, len(indices) - 1, 9, dtype=int)
    path = [[int(x[indices[i]]) + offset[0], int(y[indices[i]]) + offset[1]] for i in sampled[::-1]]
    witness = {"source_kind": "public_frame_margin_seed_trace", "source_view": item["view_id"],
               "source_raw_image": item.get("input_image"), "public_role": item["external"],
               "recorded_insulation_color": color, "source_seed_native": seed,
               "matched_seed_native": path[0], "trace_samples_native": path,
               "continuous_geodesic_native_px": round(total, 3), "board_end_estimate_native": np.round(estimate, 3).tolist(),
               "status": "proposed_not_verified"}
    candidates = []
    for hole, projected in image.projected.items():
        distance = float(np.linalg.norm(projected - estimate))
        if distance <= MAX_HOLE_DISTANCE * pitch:
            candidates.append((distance, hole, {**witness, "proposed_native_hole_center": np.round(projected, 3).tolist(),
                                                 "distance_in_local_pitch": round(distance / pitch, 5)}))
    return sorted(candidates, key=lambda row: (row[0], row[1]))[:MAX_PROPOSALS]


def wire_proposals(obj, initial, images, external_evidence):
    """Return ordered (contact tuple, JSON witness) rows with a fixed external role."""
    if obj["category"] != "wire" or len(initial) != 2 or sorted(p[0] for p in initial) != ["external", "unknown"]:
        return []
    external_index = next(i for i, p in enumerate(initial) if p[0] == "external")
    external = initial[external_index][2]
    role_label = obj["pins"][external_index]["label"]
    declared = any((row.get("object_id"), row.get("pin"), row.get("external")) == (obj["id"], role_label, external)
                   for row in external_evidence.get("terminals", []))
    if not external or not declared:
        return []
    sources = [row for row in external_evidence.get("external_identity_evidence", [])
               if (row.get("object_id"), row.get("external"), row.get("anchor_region")) ==
               (obj["id"], external, "frame_entry_margin") and row.get("view_id") in images]
    ranked = {}
    for item in sources:
        for distance, hole, witness in trace_holes(images[item["view_id"]], item):
            if hole not in ranked or distance < ranked[hole][0]:
                ranked[hole] = distance, witness
    result = []
    for hole, (_, witness) in sorted(ranked.items(), key=lambda row: (row[1][0], row[0]))[:MAX_PROPOSALS]:
        pair = list(initial)
        pair[1 - external_index] = ("board_contact", hole, None)
        result.append((tuple(pair), witness))
    return result
