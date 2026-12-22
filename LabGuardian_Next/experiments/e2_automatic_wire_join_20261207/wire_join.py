"""Recover an oblique contact from a calibrated, anchored chromatic jacket trace."""

import numpy as np

from trace_evidence import projected, ray_at_height, ridge, rounded, unit, walk_mask, wire_color


def distance_to_band(pixels, band):
    return np.linalg.norm(pixels[:, None] - band[None, :], axis=2).min(axis=1)


def board_tilt(frame):
    transform = np.asarray(frame.view["camera"]["cameraFromWorld"]).reshape(4, 4, order="F")
    return abs(transform[2, 1])


def intersect_rays(source, target, source_xy, target_xy):
    constraints, offsets = [], []
    for frame, xy in ((source, source_xy), (target, target_xy)):
        camera = frame.view["camera"]
        pose = np.asarray(camera["worldFromCamera"]).reshape(4, 4, order="F")
        ray = np.linalg.solve(camera["K"], [*xy, 1.0]) * [1, -1, -1]
        direction = unit(pose[:3, :3] @ ray)
        orthogonal = np.eye(3) - np.outer(direction, direction)
        constraints.append(orthogonal)
        offsets.append(orthogonal @ pose[:3, 3])
    return np.linalg.lstsq(np.vstack(constraints), np.hstack(offsets), rcond=None)[0]


def match_jacket(source, target, source_path, color, plane):
    """Find a unique connected jacket whose successive pixels meet the projected bands."""
    camera = target.view["camera"]
    bands = [np.array([projected(camera, ray_at_height(source, xy, height))
                       for height in np.linspace(plane, plane + (1.5 if index == len(source_path)-1 else 4.0), 65)])
             for index, xy in enumerate(source_path)]
    if not np.isfinite(bands).all():
        return None, {"reason": "projection_outside_the_calibrated_camera"}
    strip = np.concatenate(bands)
    pitch = target.local_pitch(bands[-1][0])
    tolerance = .25 * pitch
    low = np.maximum(0, np.floor(strip.min(axis=0) - .6 * pitch)).astype(int)
    high = np.minimum(target.rgb.shape[1::-1], np.ceil(strip.max(axis=0) + .6 * pitch)).astype(int)
    if np.any(high <= low):
        return None, {"reason": "projected_search_strip_out_of_frame"}
    mask = wire_color(target.rgb[low[1]:high[1], low[0]:high[0]], color)
    pixels = np.argwhere(mask)[:, ::-1] + low
    if not len(pixels):
        return None, {"reason": "no_same_color_pixels_in_trimmed_search_strip"}
    initial_band = distance_to_band(pixels, bands[0])
    visited, matches = set(), []
    for index in np.argsort(initial_band, kind="stable"):
        if initial_band[index] > tolerance:
            break
        start = tuple(pixels[index] - low)
        if start in visited:
            continue
        parents, depths = walk_mask(mask, start, limit=20_000)
        visited.update(parents)
        if not depths:
            continue
        coordinates = np.array(list(depths)) + low
        distance = np.array(list(depths.values()))
        bands_at = [distance_to_band(coordinates, band) for band in bands]
        if any((values <= tolerance).sum() < 3 for values in bands_at):
            continue
        path_order = [float(np.median(distance[values <= tolerance])) for values in bands_at]
        if np.any(np.diff(path_order) < .18 * pitch):
            continue
        tail = np.flatnonzero(bands_at[-1] <= tolerance)
        end = min(tail, key=lambda i: (-distance[i], bands_at[-1][i]))
        # A path merely passing the band cannot masquerade as the jacket's end.
        if distance.max() - distance[end] > .2 * pitch:
            continue
        cap_pixels = coordinates[tail[distance[tail] >= distance[end] - 2]]
        cap = np.median(cap_pixels, axis=0)
        key = tuple(coordinates[end] - low)
        path = []
        while key is not None:
            path.append(np.asarray(key) + low)
            key = parents[key]
        matches.append((cap, path[::-1], path_order))
    if len(matches) != 1:
        return None, {"reason": "same_jacket_missing_or_ambiguous", "eligible_components": len(matches),
                      "tip_band_native": rounded(bands[-1][::8])}
    cap, path, path_order = matches[0]
    return cap, {"tip_band_native": rounded(bands[-1][::8]), "jacket_path_native": rounded(path[::4] + [path[-1]]),
                 "ordered_component_samples": len(path_order), "matched_tip_native": rounded(cap)}


def follow_bare_lead(frame, cap, joint_world, plane):
    """Measure the metal and its first dark-sided opening, independently of the hole menu."""
    camera = frame.view["camera"]
    pitch = frame.local_pitch(cap)
    below = projected(camera, [joint_world[0], plane - .6, joint_world[2]])
    direction = unit(below - cap)
    if np.linalg.norm(below - cap) < 3:
        return None, {"reason": "insufficient_baseline_to_observe_a_downward_tip"}
    limit = min(.72 * pitch, np.linalg.norm(below - cap))
    if limit < .28 * pitch or not frame.contains(cap + limit * direction):
        return None, {"reason": "bare_lead_search_path_not_visible"}
    measured = ridge(frame, cap + direction, cap + limit * direction, pitch, flank=.11,
                     count=max(9, int(np.ceil(limit))))
    points = measured["points"]
    normal = np.array([-direction[1], direction[0]])
    flank = .23 * pitch
    sides = np.column_stack([frame.sample(points + sign * flank * normal).mean(axis=1) for sign in (-1, 1)])
    runs = (measured["strength"] >= .035) & (measured["luma"] >= .38)
    starts = np.flatnonzero(runs)
    data = {"bare_search_native": rounded(points), "bare_strength": rounded(measured["strength"]),
            "flank_luminance": rounded(sides)}
    if not len(starts) or np.linalg.norm(points[starts[0]] - cap) > .19 * pitch:
        return None, {**data, "reason": "bare_metal_not_connected_to_the_jacket_tip"}
    begin = int(starts[0])
    end = next((i for i in range(begin, len(runs)) if not runs[i]), len(runs))
    if end-begin < 4 or np.linalg.norm(points[end-1] - points[begin]) < .16 * pitch:
        return None, {**data, "reason": "bare_metal_ridge_too_short_or_interrupted"}
    seated = ((sides.max(axis=1) <= .40) & ((measured["luma"] - sides.max(axis=1)) >= .18))
    entry = next((i for i in range(begin, end-1) if seated[i] and seated[i+1]), None)
    if entry is None:
        return None, {**data, "reason": "bare_metal_does_not_enter_a_visible_dark_sided_opening"}
    # Require termination after entering. A ridge still extending to the edge of
    # the searched region remains ambiguous, as does a dark occluded continuation.
    if end > len(points)-2 or not (sides[end:end+2].min() >= .59):
        return None, {**data, "reason": "no_visible_termination_beyond_the_opening"}
    return points[entry], {**data, "bare_path_native": rounded(points[begin:end]),
                           "measured_entry_native": rounded(points[entry]), "opening_samples": int(seated[begin:end].sum())}


def find_contact(images, frames, plane, source_item, target_obs):
    """Return the measured opening. The function is deliberately not given a candidate hole."""
    source, target = frames[source_item["observation"]], frames[target_obs]
    if source is target or board_tilt(source) <= .95 or board_tilt(target) > .95:
        return None, {"reason": "requires_an_overhead_trace_and_a_distinct_oblique_view"}
    color = source_item.get("color_family")
    path = source_item.get("insulation_path_display", [])
    if color not in {"orange", "red", "yellow", "green", "blue"} or len(path) < 6:
        return None, {"reason": "no_chromatic_source_connected_jacket_to_match"}
    source_path = source.native(path[-6:])
    cap, match = match_jacket(source, target, source_path, color, plane)
    output = {"source_view": source.observation, "oblique_view": target.observation,
              "source_tail_native": rounded(source_path), "source_rgb_sha256": source.raw_sha256,
              "oblique_rgb_sha256": target.raw_sha256, **match}
    if cap is None:
        return None, output
    world = intersect_rays(source, target, source_path[-1], cap)
    residuals = {frame.observation: float(np.linalg.norm(projected(frame.view["camera"], world) - point))
                 for frame, point in ((source, source_path[-1]), (target, cap))}
    output.update(jacket_height_above_board=round(float(world[1] - plane), 3),
                  reprojection_px={key: round(value, 3) for key, value in residuals.items()})
    if not (0 < world[1] - plane <= 1.5 and all(residuals[frame.observation] <= .2 * frame.local_pitch(point)
            for frame, point in ((source, source_path[-1]), (target, cap)))):
        return None, {**output, "reason": "matched_cap_fails_the_two_view_calibration"}
    point, metal = follow_bare_lead(target, cap, world, plane)
    output.update(metal)
    if point is None:
        return None, output
    location = images.locate(target.metadata, target.display(point))
    return location["hole"], {**output, "location": location,
                               "reason": "visible_seated_contact" if location["hole"] else "measured_entry_has_no_unique_hole"}
