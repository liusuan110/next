"""Extract an observation index from the fixed public RGB views.

The returned index describes image measurements and projected regions. The
same index can be handed to both experimental arms. It never assigns a
contact relation, changes S0, or ranks the closed menu.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PAPER = PROJECT.parent
sys.path.insert(0, str(PROJECT / "src"))
from labguardian.geometry import project

VERSION = "e2_rgb_trace_v1"
DIRECTIONS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1),
                       (.7071, .7071), (.7071, -.7071), (-.7071, .7071), (-.7071, -.7071)])
NEIGHBOURS = tuple((x, y) for y in (-1, 0, 1) for x in (-1, 0, 1) if (x, y) != (0, 0))
BODY_HEIGHTS = np.arange(.32, 2.81, .12)
TRACE_SAMPLES = 12


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rounded(value, digits=3):
    return np.round(value, digits).tolist()


def unit(vector):
    return vector / max(1e-9, np.linalg.norm(vector))


def ratio(support):
    return float(np.mean(support)) if len(support) else 0.0


def segment(first, last, count=TRACE_SAMPLES):
    return first + np.linspace(0, 1, count)[:, None] * (last - first)


def projected(camera, xyz):
    xy = project(dict(zip(("x", "y", "z"), xyz)), camera)
    return np.asarray(xy) if xy is not None else np.full(2, np.nan)


@dataclass
class Frame:
    observation: str
    view: dict
    metadata: dict
    raw_sha256: str
    image_sha256: str
    rgb: np.ndarray
    holes: dict

    def __post_init__(self):
        self.luma = self.rgb.mean(axis=2)
        self.xy = np.asarray(list(self.holes.values()))
        self.names = list(self.holes)
        self.offset = np.asarray(self.metadata["display_to_native"]["offset"])
        self.scale = np.asarray(self.metadata["display_to_native"]["scale"])

    def native(self, point):
        return np.asarray(point) * self.scale + self.offset

    def display(self, point):
        return rounded((np.asarray(point) - self.offset) / self.scale, 2)

    def contains(self, point):
        return bool(np.all(np.asarray(point) >= 0) and np.all(point < np.array(self.luma.shape[::-1])))

    def neighbouring_holes(self, point, count):
        distances = np.linalg.norm(self.xy - point, axis=1)
        return list(np.argsort(distances, kind="stable")[:count])

    def local_pitch(self, point):
        first, second = self.neighbouring_holes(point, 2)
        return max(1.0, float(np.linalg.norm(self.xy[first] - self.xy[second])))

    def sample(self, points):
        """Bilinear sample the actual RGB source, including fractional projections."""
        points = np.clip(points, [0, 0], np.array(self.luma.shape[::-1]) - 1.001)
        x0, y0 = np.floor(points).astype(int).T
        dx, dy = (points - np.floor(points)).T[:, :, None]
        return ((1 - dx) * (1 - dy) * self.rgb[y0, x0] + dx * (1 - dy) * self.rgb[y0, x0 + 1]
                + (1 - dx) * dy * self.rgb[y0 + 1, x0] + dx * dy * self.rgb[y0 + 1, x0 + 1])

    def window(self, point, radius):
        low = np.maximum(0, np.floor(point - radius)).astype(int)
        high = np.minimum(self.luma.shape[::-1], np.ceil(point + radius + 1)).astype(int)
        return low, high, self.rgb[low[1]:high[1], low[0]:high[0]]


def load_frames(record):
    public = PAPER / record["public_path"]
    for name in ("geometry.json", "views.json"):
        if digest(public / name) != record["public_files"][name]["sha256"]:
            raise ValueError(f"Calibration digest differs from the public freeze: {name}")
    views = {row["view_id"]: row for row in read(public / "views.json")["views"]}
    geometry = read(public / "geometry.json")
    holes = {r["hole_id"]: np.array([r["center"][k] for k in ("x", "y", "z")]) for r in geometry["holes"]}
    frames = {}
    for observation, row in record["frames"].items():
        meta = row["metadata"]
        name = f"{observation}_raw.png"
        raw_sha256 = digest(public / name)
        image_path = PAPER / row["image"]["path"]
        image_sha256 = digest(image_path)
        if (raw_sha256 != record["public_files"][name]["sha256"] or raw_sha256 != meta["source_sha256"]
                or image_sha256 != row["image"]["sha256"]):
            raise ValueError(f"Fixed RGB digest differs from the public freeze: {observation}")
        view = views[meta["view_id"]]
        with Image.open(public / name) as image, Image.open(image_path) as delivery:
            native = image.convert("RGB")
            if native.size != (view["width"], view["height"]):
                raise ValueError(f"RGB dimensions differ from calibration: {observation}")
            displayed = delivery.crop(meta["content_rect_display"]).convert("RGB")
            expected = native.crop(meta["rect_native"])
            if expected.size != displayed.size:
                expected = expected.resize(displayed.size, Image.Resampling.NEAREST)
            if expected.tobytes() != displayed.tobytes():
                raise ValueError(f"Delivered content pixels differ from public RGB: {observation}")
            rgb = np.asarray(native, dtype=np.float32) / 255
        xy = {hole: projected(view["camera"], xyz) for hole, xyz in holes.items()}
        xy = {hole: p for hole, p in xy.items()
              if np.all(np.isfinite(p)) and np.all(p >= 0) and np.all(p < [view["width"], view["height"]])}
        frames[observation] = Frame(observation, view, meta, raw_sha256, image_sha256, rgb, xy)
    return frames, holes, float(geometry["profile"]["boardSurfaceY"])


def provenance(frame, kind, label):
    return {"id": f"{frame.observation}/{label}", "kind": kind, "observation": frame.observation}


def ray_at_height(frame, point, height):
    camera = frame.view["camera"]
    world_from_camera = np.asarray(camera["worldFromCamera"]).reshape(4, 4, order="F")
    pixel = np.linalg.solve(camera["K"], [*point, 1])
    origin = world_from_camera[:3, 3]
    ray = world_from_camera[:3, :3] @ (pixel * [1, -1, -1])
    scale = (height - origin[1]) / ray[1]
    return origin + scale * ray


def warm(rgb):
    r, g, b = np.moveaxis(rgb, -1, 0)
    return np.clip((r - b - .075) / .20, 0, 1) * (r >= g - .03) * (g >= b - .04) * (g > .15)


def body_match(frame, point):
    if not frame.contains(point):
        return None
    pitch = frame.local_pitch(point)
    low, _, pixels = frame.window(point, 1.37 * pitch)
    yy, xx = np.indices(pixels.shape[:2])
    xy = np.stack((xx + low[0], yy + low[1]), axis=-1)
    delta = xy - point
    squared = np.sum(delta ** 2, axis=2) / pitch ** 2
    response = warm(pixels) * np.exp(-squared / 1.05)
    if response.sum() < max(5, .095 * pitch ** 2):
        return None
    core = squared <= .38 ** 2
    core_response = float(response[core].mean()) if np.any(core) else 0
    if core_response < .12:
        return None
    centroid = np.sum(xy * response[..., None], axis=(0, 1)) / response.sum()
    moment = np.einsum("abi,abj,ab->ij", xy-centroid, xy-centroid, response) / response.sum()
    values, axes = np.linalg.eigh(moment)
    axis = axes[:, -1]
    extent = float(np.sqrt(values[-1]))
    rgb = np.sum(pixels * response[..., None], axis=(0, 1)) / response.sum()
    return {"centroid": centroid, "axis": axis, "extent": extent, "pitch": pitch,
            "strength": core_response, "chromaticity": rgb / max(.001, rgb.sum()),
            "elongation": float(values[-1] / max(1, values[0]))}


def passive_body(source_frame, point, frames, plane):
    """Triangulate an approximate same-color body from its source ray."""
    reference = body_match(source_frame, point)
    if reference is None:
        return None
    candidates = []
    for height in BODY_HEIGHTS + plane:
        world = ray_at_height(source_frame, point, height)
        matches = {source_frame.observation: (point, reference)}
        scores = []
        for other in frames.values():
            if other is source_frame:
                continue
            there = projected(other.view["camera"], world)
            measured = body_match(other, there)
            if measured is None:
                continue
            color_difference = np.linalg.norm(reference["chromaticity"] - measured["chromaticity"])
            center_shift = np.linalg.norm(there - measured["centroid"]) / measured["pitch"]
            if color_difference > .11 or center_shift > .73:
                continue
            matches[other.observation] = there, measured
            scores.append(measured["strength"] - .27 * center_shift - 2 * color_difference)
        if scores:
            candidates.append((sum(scores) + .18 * len(scores), float(height), world, matches))
    if not candidates:
        # The source appearance remains available even when no height survives.
        return {"world": None, "matches": {source_frame.observation: (point, reference)}}
    _, height, world, matches = max(candidates, key=lambda row: (row[0], -row[1]))
    return {"world": world, "matches": matches}


def aperture(frame, hole):
    center = frame.holes[hole]
    pitch = frame.local_pitch(center)

    def profile(where):
        return frame.sample(where + pitch * np.vstack((np.zeros((1, 2)), .16 * DIRECTIONS, .32 * DIRECTIONS)))

    pixels = profile(center)
    distance = np.linalg.norm(frame.xy - center, axis=1) / pitch
    nearby = [i for i in frame.neighbouring_holes(center, 48) if 1 <= distance[i] <= 5]
    nearby = nearby[:24]
    neighbor_samples = np.asarray([profile(frame.xy[i]) for i in nearby])
    local_reference = np.median(neighbor_samples, axis=0) if nearby else pixels
    inner, surround = pixels[:9], pixels[9:]
    reference_inner, reference_surround = local_reference[:9], local_reference[9:]
    # Preserve unshifted RGB. Use the local surround only for the appearance residual.
    offset = np.median(surround.mean(axis=1)) - np.median(reference_surround.mean(axis=1))
    patch_error = np.mean(np.abs((inner - reference_inner) - offset))
    half = max(3, .43 * pitch)
    low, high, _ = frame.window(center, half)
    result = provenance(frame, "hole_region", f"hole/{hole}")
    return {**result, "hole": hole, "center_display": frame.display(center),
            "rect_display": [*frame.display(low), *frame.display(high)], "pitch_native_px": round(pitch, 2),
            "core_rgb": rounded(inner, 2), "surround_rgb": rounded(surround, 2),
            "neighbor_reference_core_rgb": rounded(reference_inner, 2),
            "luma_core": round(float(np.median(inner.mean(axis=1))), 3),
            "luma_surround_minus_core": round(float(np.median(surround.mean(axis=1)) - np.median(inner.mean(axis=1))), 3),
            "neighbor_profile_residual": round(float(patch_error), 3), "reference_hole_count": len(nearby)}


def ridge(frame, first, last, pitch, *, flank=.13, count=TRACE_SAMPLES):
    """Track a narrow contrast extremum along a constrained image strip.

    Dynamic programming keeps the transverse displacement continuous and
    records the measured image locations, local contrasts and chroma. The
    hypotheses come from geometry, while support comes from RGB.
    """
    points = segment(first, last, count)
    outward = unit(last - first)
    normal = np.array([-outward[1], outward[0]])
    width = max(1.35, flank * pitch)
    steps = np.linspace(-width, width, 7)
    lattice = points[:, None, :] + steps[None, :, None] * normal
    pixels = frame.sample(lattice.reshape(-1, 2)).reshape(count, len(steps), 3)
    plus = frame.sample((lattice + width * normal).reshape(-1, 2)).reshape(pixels.shape)
    minus = frame.sample((lattice - width * normal).reshape(-1, 2)).reshape(pixels.shape)
    luma = pixels.mean(axis=2)
    delta_plus, delta_minus = luma - plus.mean(axis=2), luma - minus.mean(axis=2)
    # A line must differ from both flanks, unlike a single boundary.
    contrast = np.maximum(np.minimum(delta_plus, delta_minus), np.minimum(-delta_plus, -delta_minus))
    chroma = np.ptp(pixels, axis=2)
    strength = np.maximum(0, contrast) * (chroma <= .18) * (luma >= .27)
    emission = np.minimum(strength, .20) - .012 * np.abs(steps) / width
    jump = np.abs(np.arange(len(steps))[:, None] - np.arange(len(steps))[None, :])
    transition = .024 * jump + .13 * (jump > 2)
    best = emission[0]
    links = []
    for value in emission[1:]:
        options = best[:, None] - transition
        last_idx = options.argmax(axis=0)
        best = value + options[last_idx, np.arange(len(steps))]
        links.append(last_idx)
    best_path = [int(best.argmax())]
    for previous in reversed(links):
        best_path.append(int(previous[best_path[-1]]))
    choice = np.arange(count), best_path[::-1]
    values = strength[choice]
    return {"points": lattice[choice], "strength": values, "chroma": chroma[choice],
            "luma": luma[choice], "support": ratio(values >= .035),
            "median": float(np.median(values))}


def passive_trace(frame, xy, board_hole, body, site, resistor):
    body_world = body["world"]
    center, measured = body["matches"][frame.observation]
    pitch = frame.local_pitch(xy)
    span = np.linalg.norm(xy - center)
    if span < 1.05 * pitch:
        return None
    # Require the initial shaft to leave the measured body in an axial direction.
    height = body_world[1] if body_world is not None else board_hole[1]
    elevated = board_hole + np.array([0, height - board_hole[1], 0])
    base = projected(frame.view["camera"], elevated)
    along = unit(base - center)
    axis_cosine = abs(float(along @ measured["axis"]))
    if resistor and measured["elongation"] >= 1.65 and axis_cosine < .57:
        return None
    body_margin = max(.56 * pitch, 1.56 * measured["extent"] * (axis_cosine if resistor else .72))
    if np.linalg.norm(base - center) - body_margin < .39 * pitch:
        return None
    probes = []
    heights = (-.24, -.12, 0, .12, .24) if body_world is not None else (0,)
    for shift in heights:
        bend_world = elevated + np.array([0, shift, 0])
        elbow = projected(frame.view["camera"], bend_world)
        along = unit(elbow - center)
        start = center + body_margin * along
        shaft = ridge(frame, start, elbow - .11 * pitch * along, pitch)
        continuing = ridge(frame, elbow + .15 * pitch * along, elbow + .87 * pitch * along, pitch, count=8)
        descent_length = np.linalg.norm(elbow - xy)
        leg = None
        if descent_length >= .23 * pitch:
            vertical = unit(xy - elbow)
            leg = ridge(frame, elbow + .13 * descent_length * vertical, xy, pitch, flank=.11, count=9)
        shaft_strength = shaft["support"] + .67 * shaft["median"]
        leg_strength = 0 if leg is None else leg["support"]
        rank = shaft_strength + .22 * leg_strength - .24 * abs(shift)
        probes.append((rank, shift, shaft, leg, continuing, elbow))
    _, shift, shaft, leg, continuing, elbow = max(probes, key=lambda row: (row[0], -abs(row[1]), -row[1]))
    # Segments with weak or disconnected shaft contrast are left unregistered.
    if shaft["support"] < .33 or max(shaft["strength"][:4]) < .035:
        return None
    result = provenance(frame, "lead_trace", f"lead/passive/{site}")
    result.update(
        source_body_display=frame.display(center),
        shaft_display=frame.display(shaft["points"]),
        shaft_contrast=rounded(shaft["strength"]),
        shaft_core_luma=rounded(shaft["luma"]),
        shaft_contrast_support=round(shaft["support"], 3),
        projected_turn_display=frame.display(elbow),
        projected_turn_height_in_pitches=round(float(height + shift - board_hole[1]), 3),
        turn_to_mouth_pitch=round(float(np.linalg.norm(elbow - xy) / pitch), 3),
        beyond_turn_display=frame.display(continuing["points"]),
        beyond_turn_contrast=rounded(continuing["strength"]),
        beyond_turn_contrast_support=round(continuing["support"], 3),
        descent_display=[] if leg is None else frame.display(leg["points"]),
        descent_contrast=[] if leg is None else rounded(leg["strength"]),
        descent_core_luma=[] if leg is None else rounded(leg["luma"]),
        descent_contrast_support=None if leg is None else round(leg["support"], 3),
    )
    return result


def cross_view_checks(frames, traces, plane):
    """Compare supported RGB shaft samples using a shared horizontal height.

    A pair whose samples agree has consistent shaft geometry. The measure
    remains under the body-height hypothesis and makes no terminal claim.
    """
    result = []
    by_hole = defaultdict(list)
    for row in traces:
        if "shaft_display" in row:
            by_hole[row["id"].rsplit("/", 1)[1]].append(row)
    for hole, rows in sorted(by_hole.items()):
        for i, source in enumerate(rows):
            for target in rows[i + 1:]:
                first, second = frames[source["observation"]], frames[target["observation"]]
                source_support = np.asarray(source["shaft_contrast"]) >= .035
                target_support = np.asarray(target["shaft_contrast"]) >= .035
                if min(source_support.sum(), target_support.sum()) < 4:
                    continue
                source_xy = first.native(np.asarray(source["shaft_display"])[source_support])
                target_xy = second.native(np.asarray(target["shaft_display"])[target_support])
                height = plane + (source["projected_turn_height_in_pitches"]
                                  + target["projected_turn_height_in_pitches"]) / 2
                forward = np.asarray([projected(second.view["camera"], ray_at_height(first, xy, height))
                                      for xy in source_xy])
                reverse = np.asarray([projected(first.view["camera"], ray_at_height(second, xy, height))
                                      for xy in target_xy])
                errors = np.concatenate((
                    np.linalg.norm(forward[:, None] - target_xy[None], axis=2).min(axis=1)
                    / second.local_pitch(second.holes[hole]),
                    np.linalg.norm(reverse[:, None] - source_xy[None], axis=2).min(axis=1)
                    / first.local_pitch(first.holes[hole]),
                ))
                result.append({"hole": hole, "trace_ids": [source["id"], target["id"]],
                               "height_above_board_in_pitches": round(float(height-plane), 3),
                               "median_rgb_sample_gap_in_pitches": round(float(np.median(errors)), 3),
                               "fraction_within_quarter_pitch": round(ratio(errors <= .25), 3)})
    return result


def anchor_point(frame, anchor):
    if "point_display" in anchor:
        return frame.native(anchor["point_display"])
    rect = np.asarray(anchor["rect_display"]).reshape(2, 2)
    return frame.native(rect.mean(axis=0))


def passive_evidence(record, frames, holes, plane, sites):
    source_rows = record["target"]["public_visual_anchors"]
    seeds = [(frames[row["observation"]], row) for row in source_rows if "point_display" in row or "rect_display" in row]
    bodies = [passive_body(frame, anchor_point(frame, row), frames, plane) for frame, row in seeds]
    bodies = [body for body in bodies if body is not None]
    if not bodies:
        return [], {}
    body = max(bodies, key=lambda row: len(row["matches"]))
    note = record["target"].get("role_note") or ""
    order = re.search(r"\b(\w+) on the left and (\w+) on the right.*?\b(obs_\d+)\b", note)
    role_x = {}
    if order and order[3] in body["matches"]:
        source = frames[order[3]]
        center = body["matches"][source.observation][0]
        role_x = {order[1]: (source, center[0], -1), order[2]: (source, center[0], 1)}
    items, links = [], defaultdict(list)
    for obs, (center, measurement) in body["matches"].items():
        frame = frames[obs]
        basis = provenance(frame, "target_anchor", "rgb_body")
        vector = measurement["axis"] * measurement["extent"]
        items.append({**basis, "anchor_type": "rgb_body_patch", "point_display": frame.display(center),
                      "axis_display": frame.display(np.stack((center - vector, center + vector))),
                      "warm_color_support": round(measurement["strength"], 3)})
        for hole in sorted({hole for _, hole in sites}):
            if hole not in frame.holes:
                continue
            trace = passive_trace(frame, frame.holes[hole], holes[hole], body, hole,
                                  record["target"]["category"] == "resistor")
            if trace is None:
                continue
            trace["anchor_id"] = basis["id"]
            items.append(trace)
            for role, allowed_hole in sites:
                if allowed_hole != hole:
                    continue
                source, x, sign = role_x.get(role, (None, 0, 0))
                if source and hole in source.holes and (source.holes[hole][0] - x) * sign < 0:
                    continue
                links[(role, hole)].append(trace["id"])
    return items, links


def wire_color(rgb, name):
    red, green, blue = np.moveaxis(rgb, -1, 0)
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    chromatic = (high - low >= .19) & (high >= .32)
    hue = (green - blue) / np.maximum(red - blue, .001)
    red_dominant = (red >= green) & (red >= blue)
    masks = {
        "red": chromatic & red_dominant & (hue < .30),
        "orange": chromatic & red_dominant & (hue >= .30) & (hue < .79),
        "yellow": chromatic & (red >= blue + .13) & (green >= blue + .13) & (green >= red * .77),
        "green": chromatic & (green >= red + .05) & (green >= blue),
        "blue": chromatic & (blue >= red + .05) & (blue >= green),
        "black": (high <= .41) & (high - low <= .15),
    }
    return masks.get(name)


def walk_mask(mask, seed, limit):
    """Trace a source-connected component and keep its branching tails."""
    width, height = mask.shape[::-1]
    queue = deque([seed])
    parent = {seed: None}
    depths = {seed: 0}
    while queue and len(parent) <= limit:
        x, y = queue.popleft()
        for dx, dy in NEIGHBOURS:
            xx, yy = x + dx, y + dy
            point = (xx, yy)
            if 0 <= xx < width and 0 <= yy < height and mask[yy, xx] and point not in parent:
                parent[point] = (x, y)
                depths[point] = depths[(x, y)] + 1
                queue.append(point)
    if queue or len(parent) < 20:
        return {}, {}
    return parent, depths


def wire_paths(frame, anchor):
    point = anchor_point(frame, anchor)
    pitch = frame.local_pitch(point)
    instrument = "external" in anchor
    if instrument:
        colors = [anchor.get("insulation_color", "")]
        low, high = np.array([0, 0]), np.array(frame.luma.shape[::-1])
    elif "rect_display" in anchor:
        corners = frame.native(np.asarray(anchor["rect_display"]).reshape(2, 2))
        low = np.maximum(0, np.floor(corners[0] - pitch)).astype(int)
        high = np.minimum(frame.luma.shape[::-1], np.ceil(corners[1] + pitch)).astype(int)
        colors = ["black", "red", "orange", "yellow", "green", "blue"]
    else:
        low, high, _ = frame.window(point, 7 * pitch)
        colors = ["black", "red", "orange", "yellow", "green", "blue"]
    patch = frame.rgb[low[1]:high[1], low[0]:high[0]]
    if min(patch.shape[:2]) < 2:
        return []
    seen, routes = [], []
    for color in colors:
        mask = wire_color(patch, color)
        if mask is None:
            continue
        yy, xx = np.nonzero(mask)
        pixels = np.column_stack((xx, yy))
        if not len(pixels):
            continue
        distances = np.linalg.norm(pixels + low - point, axis=1)
        seed_idx = int(distances.argmin())
        if distances[seed_idx] > (max(5, .22 * pitch) if instrument else 1.25 * pitch):
            continue
        seed = tuple(map(int, pixels[seed_idx]))
        if any(seed in previous for previous in seen):
            continue
        parent, depths = walk_mask(mask, seed, max(1500, min(28000, int(mask.size * .10))))
        if not depths or max(depths.values()) < 1.15 * pitch:
            continue
        seen.append(parent)
        # For board jumpers use the opposite tip of the component as a second
        # geodesic root to recover both ends from a body anchor.
        roots = [(seed, parent, depths)]
        if not instrument:
            end = max(depths, key=depths.get)
            new_parent, new_depths = walk_mask(mask, end, len(parent) + 1)
            if new_depths:
                roots.append((end, new_parent, new_depths))
        candidate_ends = []
        for root, predecessors, distances in roots:
            distal_threshold = .76 * max(distances.values())
            for endpoint in sorted(distances, key=lambda xy: (-distances[xy], xy)):
                if distances[endpoint] < distal_threshold:
                    break
                if (np.linalg.norm(np.asarray(endpoint) - root) < 1.4 * pitch
                        or any(np.linalg.norm(np.asarray(endpoint) - q) < .85 * pitch for q in candidate_ends)):
                    continue
                candidate_ends.append(endpoint)
                path = [endpoint]
                while predecessors[path[-1]] is not None:
                    path.append(predecessors[path[-1]])
                routes.append((color, np.asarray(path[::-1]) + low))
                if len(candidate_ends) >= 4:
                    break
            if len(candidate_ends) >= 4:
                break
    return routes


def wire_evidence(record, frames, sites):
    items, links = [], defaultdict(list)
    for index, anchor in enumerate(record["target"]["public_visual_anchors"], 1):
        frame = frames[anchor["observation"]]
        for branch, (color, path) in enumerate(wire_paths(frame, anchor), 1):
            points = path[np.linspace(0, len(path) - 1, min(len(path), 16), dtype=int)]
            row = provenance(frame, "lead_trace", f"lead/wire/{index}/{branch}")
            row.update(anchor_id=f"{frame.observation}/source/{index}",
                       color_family=color, insulation_path_display=frame.display(points))
            items.append(row)
            for role, hole in sites:
                if hole not in frame.holes:
                    continue
                xy = frame.holes[hole]
                pitch = frame.local_pitch(xy)
                distance = np.linalg.norm(path[-1] - xy) / pitch
                local_gap = np.linalg.norm(path - xy, axis=1).min() / pitch
                if distance > 1.45 and local_gap > .34:
                    continue
                normal = xy - path[-1]
                metallic = (ridge(frame, path[-1], xy, pitch, flank=.105, count=9)
                            if .16 <= distance <= 1.45 else None)
                site_row = provenance(frame, "lead_trace", f"lead/wire/{index}/{branch}/{hole}")
                site_row.update(anchor_id=row["anchor_id"], insulation_path_id=row["id"],
                                insulation_end_display=frame.display(path[-1]),
                                conductor_to_projection_display=[] if metallic is None else frame.display(metallic["points"]),
                                conductor_contrast=[] if metallic is None else rounded(metallic["strength"]),
                                conductor_contrast_support=None if metallic is None else round(metallic["support"], 3),
                                endpoint_projection_gap_in_pitches=round(float(np.linalg.norm(normal) / pitch), 3),
                                path_projection_gap_in_pitches=round(float(local_gap), 3))
                if not any(item["id"] == site_row["id"] for item in items):
                    items.append(site_row)
                links[(role, hole)].append(site_row["id"])
    return items, links


def build_evidence(record, *, extra_sites=()):
    """Build the same neutral, source-bound index for both paired arms."""
    frames, holes, plane = load_frames(record)
    labels = record["target"]["labels"]
    sites = {(role, pin["hole"]) for row in record["menu"]
             for role, pin in zip(labels, row["positions"]) if pin.get("hole")}
    for role, hole in extra_sites:
        if role not in labels or hole not in holes:
            raise ValueError("Extra query does not identify a target role and calibrated hole")
        sites.add((role, hole))
    sites = sorted(sites)
    items = []
    for index, anchor in enumerate(record["target"]["public_visual_anchors"], 1):
        frame = frames[anchor["observation"]]
        row = provenance(frame, "target_anchor", f"source/{index}")
        row.update(anchor_type=anchor["kind"],
                   **{k: anchor[k] for k in ("point_display", "rect_display", "external", "insulation_color") if k in anchor})
        items.append(row)
    aperture_by_hole = defaultdict(list)
    for hole in sorted({hole for _, hole in sites}):
        for frame in frames.values():
            if hole in frame.holes:
                row = aperture(frame, hole)
                items.append(row)
                aperture_by_hole[hole].append(row["id"])
    if record["family"] == "passive":
        traces, links = passive_evidence(record, frames, holes, plane, sites)
    else:
        traces, links = wire_evidence(record, frames, sites)
    items.extend(traces)
    return {
        "version": VERSION,
        "coordinate_frame": "delivered_image_pixels",
        "frames": [{"observation": frame.observation, "view": frame.view["view_id"],
                    "image_sha256": frame.image_sha256, "raw_sha256": frame.raw_sha256}
                   for frame in frames.values()],
        "items": sorted(items, key=lambda row: row["id"]),
        "cross_view_checks": cross_view_checks(frames, traces, plane),
        "candidate_sites": [{"role": role, "hole": hole, "aperture_ids": aperture_by_hole[hole],
                             "trace_ids": sorted(set(links[(role, hole)]))} for role, hole in sites],
    }
