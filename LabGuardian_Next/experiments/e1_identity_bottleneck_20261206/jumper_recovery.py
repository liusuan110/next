"""Propose new chromatic board jumpers from native RGB with two visible ends.

No output is bound to an existing S0 instance. One RGB component can support
several near-hole alternatives, identified by its shared source track ID.
"""

from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e1_development_contacts_20261206"))
from wire_trace import ambiguous_distal_paths, geodesic_paths


CONNECTIVITY = np.ones((3, 3), dtype=bool)
FAMILIES = {
    "red": ((0.0, 0.065), (0.93, 1.0)),
    "orange": ((0.055, 0.153),),
    "yellow": ((0.132, 0.229),),
    "green": ((0.216, 0.470),),
    "cyan": ((0.450, 0.550),),
    "blue": ((0.530, 0.737),),
    "violet": ((0.714, 0.948),),
}
HOLE_RADIUS = 0.82
MAX_HOLES_PER_END = 2


def hue_fields(rgb):
    red, green, blue = np.moveaxis(rgb, -1, 0)
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    chroma = high - low
    denom = np.maximum(chroma, 1e-9)
    hue = np.where(red == high, (green - blue) / denom,
                   np.where(green == high, 2 + (blue - red) / denom, 4 + (red - green) / denom))
    hue = (hue / 6) % 1
    return hue, (high >= 0.32) & (chroma >= 0.22) & (chroma / np.maximum(high, 1e-9) >= 0.37)


def hue_distance(first, second):
    d = abs(first - second)
    return min(d, 1.0 - d)


def lookup_pitch(image, point):
    hole = min(image.projected, key=lambda name: (float(np.linalg.norm(image.projected[name] - point)), name))
    return image.pitch(hole)


def largest_end(lengths):
    return int(np.argmax(np.where(np.isfinite(lengths), lengths, -1.0)))


def end_estimate(x, y, lengths, maximum, pitch, offset):
    tail = np.isfinite(lengths) & (lengths >= maximum - 0.25 * pitch)
    return np.array((x[tail].mean() + offset[0], y[tail].mean() + offset[1]))


def nearest_holes(image, point, pitch):
    sites = [(float(np.linalg.norm(projected - point)) / pitch, hole)
             for hole, projected in image.projected.items()]
    return [(error, hole) for error, hole in sorted(sites) if error <= HOLE_RADIUS][:MAX_HOLES_PER_END]


def native_path(x, y, predecessors, tail, offset):
    points = [tail]
    while predecessors[points[-1]] >= 0:
        points.append(int(predecessors[points[-1]]))
    path = np.column_stack((x[points[::-1]] + offset[0], y[points[::-1]] + offset[1]))
    return path


def rail_guide_like(first, second, path, pitch, width):
    rail_prefixes = ("top+", "top-", "bot+", "bot-")
    if not first.startswith(rail_prefixes) or not second.startswith(rail_prefixes) or first[:3] != second[:3]:
        return False
    direction = path[-1] - path[0]
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        return True
    lateral = np.abs((path[:, 0] - path[0, 0]) * direction[1] - (path[:, 1] - path[0, 1]) * direction[0]) / norm
    # A rail guide is a planar straight stroke close to its same-side contact
    # slots. Refuse this ambiguous case rather than calling the guide a wire.
    return float(np.quantile(lateral, 0.90)) <= 0.15 * pitch and width <= 0.34 * pitch


def describe_component(image, component, offset, hue, color):
    count = int(component.sum())
    y, x = np.nonzero(component)
    center = np.array((x.mean() + offset[0], y.mean() + offset[1]))
    pitch = lookup_pitch(image, center)
    h, w = component.shape
    if (float(np.hypot(w, h)) < 1.6 * pitch or count < 0.35 * pitch * pitch
            or count > 0.020 * image.height * image.width):
        return None
    left, top = offset
    if min(left, top, image.width - left - w, image.height - top - h) <= 0.33 * pitch:
        return None

    px, py, initial, _ = geodesic_paths(component, (int(x[0]), int(y[0])))
    first = largest_end(initial)
    px, py, first_distances, predecessors = geodesic_paths(component, (int(px[first]), int(py[first])))
    last = largest_end(first_distances)
    length = float(first_distances[last])
    width = count / max(length, 1.0)
    if length < 2.15 * pitch or not 0.07 * pitch <= width <= 0.74 * pitch:
        return None
    if ambiguous_distal_paths(component.shape, px, py, first_distances, length, pitch):
        return None
    _, _, last_distances, _ = geodesic_paths(component, (int(px[last]), int(py[last])))
    backwards_length = float(last_distances[largest_end(last_distances)])
    if ambiguous_distal_paths(component.shape, px, py, last_distances, backwards_length, pitch):
        return None
    first_tip = end_estimate(px, py, last_distances, backwards_length, pitch, offset)
    last_tip = end_estimate(px, py, first_distances, length, pitch, offset)
    direct = float(np.linalg.norm(last_tip - first_tip))
    if direct < 0.82 * pitch or length > 3.3 * direct:
        return None

    path = native_path(px, py, predecessors, last, offset)
    spine = np.zeros(component.shape, dtype=bool)
    spine[path[:, 1] - top, path[:, 0] - left] = True
    off_path = ndimage.distance_transform_edt(~spine)[component]
    # A chain through one branch of an intersection leaves foreground away
    # from the path. The test also rejects broad colored component bodies.
    tube = float(np.mean(off_path <= 0.54 * pitch))
    if tube < 0.79:
        return None

    first_sites = nearest_holes(image, first_tip, lookup_pitch(image, first_tip))
    last_sites = nearest_holes(image, last_tip, lookup_pitch(image, last_tip))
    pair_costs = {}
    for (da, a), (db, b) in product(first_sites, last_sites):
        if a == b or rail_guide_like(a, b, path, pitch, width):
            continue
        holes = tuple(sorted((a, b)))
        old = pair_costs.get(holes)
        if old is None or da + db < old[0]:
            pair_costs[holes] = (da + db, (a, b), (da, db))
    if not pair_costs:
        return None
    hue_values = hue[y + top, x + left]
    theta = np.angle(np.exp(2j * np.pi * hue_values).mean())
    median_color = float((theta / (2 * np.pi)) % 1)
    samples = path[np.linspace(0, len(path) - 1, 13, dtype=int)]
    return {"view": image.view, "color": color, "hue": median_color, "offset": offset, "mask": component,
            "size": count, "tip_error": min(cost[0] for cost in pair_costs.values()), "pair_costs": pair_costs,
            "trace_samples_native": samples.tolist(),
            "tip_estimates_native": [np.round(first_tip, 3).tolist(), np.round(last_tip, 3).tolist()],
            "component_geodesic_native_px": round(length, 3), "component_tube_fraction": round(tube, 5)}


def component_overlap(a, b):
    xa, ya = a["offset"]
    xb, yb = b["offset"]
    ha, wa = a["mask"].shape
    hb, wb = b["mask"].shape
    left, top = max(xa, xb), max(ya, yb)
    right, bottom = min(xa + wa, xb + wb), min(ya + ha, yb + hb)
    if right <= left or bottom <= top:
        return 0.0
    ac = a["mask"][top - ya:bottom - ya, left - xa:right - xa]
    bc = b["mask"][top - yb:bottom - yb, left - xb:right - xb]
    return float(np.count_nonzero(ac & bc)) / min(a["size"], b["size"])


def view_tracks(image):
    if not image.projected:
        return []
    hue, chromatic = hue_fields(image.rgb)
    tracks = []
    for color, intervals in FAMILIES.items():
        family = np.zeros(hue.shape, dtype=bool)
        for low, high in intervals:
            family |= (hue >= low) & (hue <= high)
        labels, _ = ndimage.label(chromatic & family, structure=CONNECTIVITY)
        for label, box in enumerate(ndimage.find_objects(labels), 1):
            if box is None or max(axis.stop - axis.start for axis in box) < 16:
                continue
            offset = (box[1].start, box[0].start)
            candidate = describe_component(image, labels[box] == label, offset, hue, color)
            if candidate is not None:
                tracks.append(candidate)

    # Overlapping hue bands can yield duplicate masks for the same wire. Use
    # native mask overlap instead of assuming similar projected holes are one.
    selected = []
    for row in sorted(tracks, key=lambda t: (-t["size"], t["tip_error"], t["offset"], t["color"])):
        if not any(component_overlap(row, kept) >= 0.69 for kept in selected):
            selected.append(row)
    for idx, row in enumerate(sorted(selected, key=lambda t: (t["offset"][1], t["offset"][0], t["color"])), 1):
        row["track_id"] = f"{image.view}:chromatic:{idx:03d}"
    return selected


def pair_witness(track, holes, cost, image):
    error, order, each = cost
    return {"view_id": track["view"], "track_id": track["track_id"], "color_family": track["color"],
            "trace_samples_native": track["trace_samples_native"],
            "tip_estimates_native": track["tip_estimates_native"], "ordered_holes": list(order),
            "proposed_holes": list(holes), "hole_centers_native": [np.round(image.projected[h], 3).tolist() for h in order],
            "tip_to_hole_error_in_pitch": [round(e, 5) for e in each], "total_error_in_pitch": round(error, 5),
            "component_geodesic_native_px": track["component_geodesic_native_px"],
            "component_tube_fraction": track["component_tube_fraction"]}


def jumper_candidates(images):
    """Emit complete-pair hypotheses from distinct traced native components."""
    grouped = defaultdict(list)
    for view, image in sorted(images.items()):
        if image.view != view:
            raise ValueError("Native image key and source view disagree")
        for track in view_tracks(image):
            for holes, cost in sorted(track["pair_costs"].items()):
                grouped[holes].append((track, pair_witness(track, holes, cost, image)))

    detections = []
    for holes, tracks in sorted(grouped.items()):
        # Each grouping consists of same-pair native traces and compatible
        # color. Keep separate hypotheses when no same-color match exists.
        pending = sorted(tracks, key=lambda row: (row[0]["hue"], row[0]["track_id"]))
        while pending:
            anchor, basis = pending.pop(0)
            aligned = [(anchor, basis)]
            remaining = []
            for track, witness in pending:
                if all(hue_distance(track["hue"], source["hue"]) <= 0.075 for source, _ in aligned):
                    aligned.append((track, witness))
                else:
                    remaining.append((track, witness))
            pending = remaining
            witnesses = [witness for _, witness in sorted(aligned, key=lambda row: (row[0]["view"], row[0]["track_id"]))]
            views = sorted({witness["view_id"] for witness in witnesses})
            hue_matched = any(a["view"] != b["view"] and hue_distance(a["hue"], b["hue"]) <= 0.075
                              for (a, _), (b, _) in combinations(aligned, 2))
            error = float(np.mean([min(w["total_error_in_pitch"] for w in witnesses if w["view_id"] == v) for v in views]))
            detections.append({"holes": list(holes), "source_views": views, "color": anchor["color"],
                               "status": "two_view_concordant" if hue_matched else "single_view_candidate",
                               "source_track_ids": [w["track_id"] for w in witnesses],
                               "witnesses": witnesses, "mean_tip_error_in_pitch": round(error, 5),
                               "identity_scope": "new_unassigned_physical_wire_candidate"})
    detections.sort(key=lambda d: (len(d["source_views"]) < 2, -len(d["source_views"]), d["mean_tip_error_in_pitch"],
                                   d["holes"], d["source_track_ids"]))
    return [{"id": f"rgb-jumper-{i:03d}", **entry} for i, entry in enumerate(detections, 1)]
