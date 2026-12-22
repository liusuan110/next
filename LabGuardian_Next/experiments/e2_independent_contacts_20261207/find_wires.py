"""Locate the plate-level metal seat of an independently tracked instrument wire."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt, label

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENTS / "e2_trace_preflight_20261207"),
                str(EXPERIMENTS / "e2_automatic_wire_join_20261207")]
from trace_evidence import anchor_point, projected, rounded, wire_color, wire_paths
from wire_join import board_tilt, intersect_rays, match_jacket


def jacket_images(frames, anchor):
    """Narrow adjacent chromatic classes with the actual source jacket color."""
    color = anchor["insulation_color"]
    if color != "orange":
        return frames
    source = frames[anchor["observation"]]
    point = anchor_point(source, anchor)
    _, _, patch = source.window(point, 5)
    keep = wire_color(patch, color)
    if not np.any(keep):
        return None

    def hue(rgb):
        red, green, blue = np.moveaxis(rgb, -1, 0)
        return (green - blue) / np.maximum(red - blue, .001)

    center = float(np.median(hue(patch)[keep]))
    views = {}
    for obs, frame in frames.items():
        masked = frame.rgb.copy()
        masked[np.abs(hue(masked) - center) > .11] = 1
        views[obs] = replace(frame, rgb=masked)
    return views


def center_tail(path, frame, distance_transform):
    """Move the ordered suffix into the colored stroke, retaining its distal limit."""
    tail = path[np.linspace(max(0, len(path) - 55), len(path) - 1, 6, dtype=int)]
    pitch = frame.local_pitch(tail[-1])
    radius = max(2, round(.38 * pitch))
    centered = []
    for x, y in tail[:-1]:
        left, top = np.maximum([0, 0], [x - radius, y - radius])
        right, bottom = np.minimum(frame.luma.shape[::-1], [x + radius + 1, y + radius + 1])
        local = distance_transform[top:bottom, left:right]
        yy, xx = np.mgrid[top:bottom, left:right]
        weights = local ** 2 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (.28 * pitch) ** 2)
        centered.append(np.array([(weights * xx).sum(), (weights * yy).sum()]) / weights.sum()
                        if weights.sum() else np.array([x, y]))
    return np.asarray([*centered, tail[-1]])


def metal_seat(frame, cap, holes, images):
    """Look for a connected metallic feature inside the aperture under the cap."""
    nearest, = frame.neighbouring_holes(cap, 1)
    mouth_name = frame.names[nearest]
    mouth = frame.xy[nearest]
    pitch = frame.local_pitch(mouth)
    audit = {"hole_under_cap": mouth_name, "cap_native": rounded(cap), "mouth_native": rounded(mouth)}
    if np.linalg.norm(cap - mouth) > .70 * pitch:
        return None, {**audit, "reason": "terminal_not_close_to_a_calibrated_aperture"}
    radius = .38 * pitch
    left, top = np.maximum([0, 0], np.floor(mouth - radius)).astype(int)
    right, bottom = np.minimum(frame.luma.shape[::-1], np.ceil(mouth + radius) + 1).astype(int)
    yy, xx = np.mgrid[top:bottom, left:right]
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    if not len(xy):
        return None, {**audit, "reason": "aperture_patch_outside_rgb"}
    rgb = frame.sample(xy)
    luminance = rgb.mean(axis=1)
    # Two opposite flanks must be dark. Test board-plane directions so a
    # gray patch on a bright board edge cannot by itself count as a metal seat.
    body = holes[mouth_name]
    camera = frame.view["camera"]
    directions = ((.145, 0, 0), (0, 0, .145), (.109, 0, .109), (.109, 0, -.109))
    darkness = np.ones(len(xy))
    for direction in directions:
        delta = projected(camera, body + direction) - mouth
        side_a = frame.sample(xy - delta).mean(axis=1)
        side_b = frame.sample(xy + delta).mean(axis=1)
        darkness = np.minimum(darkness, np.maximum(side_a, side_b))
    contrast = luminance - darkness
    signal = ((np.linalg.norm(xy - mouth, axis=1) <= .31 * pitch)
              & (np.linalg.norm(xy - cap, axis=1) <= .41 * pitch)
              & (luminance >= .33) & (luminance <= .83)
              & (np.ptp(rgb, axis=1) <= .16) & (darkness <= .38) & (contrast >= .11))
    components, count = label(signal.reshape(xx.shape))
    connected = [xy[components.ravel() == i] for i in range(1, count + 1)]
    connected.sort(key=len, reverse=True)
    sizes = [len(points) for points in connected]
    audit["metal_components_px"] = sizes
    if not connected or sizes[0] < max(4, .01 * pitch ** 2):
        return None, {**audit, "reason": "no_contiguous_bare_metal_in_the_dark_mouth"}
    if len(sizes) > 1 and sizes[1] >= .68 * sizes[0]:
        return None, {**audit, "reason": "ambiguous_metal_components_in_the_dark_mouth"}
    point = np.median(connected[0], axis=0)
    location = images.locate(frame.metadata, frame.display(point))
    if location["hole"] != mouth_name:
        return None, {**audit, "reason": "measured_metal_does_not_uniquely_locate"}
    return {"native_endpoint": rounded(point), "observed_metal_native": rounded(connected[0]),
            "jacket_tip_native": rounded(cap), "view_sha256": frame.raw_sha256, "localized_hole": mouth_name}, {
                **audit, "reason": "connected_metal_with_dark_opposite_flanks",
                "native_endpoint": rounded(point), "location": location}


def calibrated_seat_pair(a, pa, b, pb, holes, plane):
    """Require independent aperture observations to correspond at the board surface."""
    left = np.asarray(pa["native_endpoint"])
    right = np.asarray(pb["native_endpoint"])
    world = intersect_rays(a, b, left, right)
    height = float(world[1] - plane)
    residuals = {frame.observation: float(np.linalg.norm(projected(frame.view["camera"], world) - point))
                 for frame, point in ((a, left), (b, right))}
    same = pa["localized_hole"] == pb["localized_hole"]
    planar_distance = float(np.linalg.norm((world - holes[pa["localized_hole"]])[[0, 2]]))
    supported = (same and min(board_tilt(a), board_tilt(b)) <= .95 and -.20 <= height <= .25
                 and planar_distance <= .28 and all(residuals[frame.observation] <= .12 * frame.local_pitch(point)
                      for frame, point in ((a, left), (b, right))))
    return {"accepted": bool(supported), "height_above_surface_pitches": round(height, 4),
            "planar_distance_to_aperture_pitches": round(planar_distance, 4),
            "reprojection_error_px": {obs: round(x, 3) for obs, x in residuals.items()}}


def route_observations(frames, segmented, source, tail, path, color, holes, plane, images):
    caps = {source.observation: tail[-1]}
    paths = {source.observation: rounded(path[::6].tolist() + [path[-1].tolist()])}
    views = {}
    results = {"jacket_matches": views, "metal_seat_checks": {}, "seat_pairs": []}
    for obs, target in segmented.items():
        if obs == source.observation:
            continue
        cap, details = match_jacket(source, target, tail, color, plane)
        views[obs] = details
        if cap is None:
            continue
        world = intersect_rays(source, target, tail[-1], cap)
        if not (-.20 <= world[1] - plane <= 1.50 and all(
                np.linalg.norm(projected(frame.view["camera"], world) - loc) <= .20 * frame.local_pitch(loc)
                for frame, loc in ((source, tail[-1]), (target, cap)))):
            details["reason"] = "jacket_match_failed_calibrated_identity"
            continue
        caps[obs] = cap
        paths[obs] = details["jacket_path_native"]
    if len(caps) < 2:
        return [], [], results

    metals, proposals = {}, []
    for obs, cap in caps.items():
        found, audit = metal_seat(frames[obs], cap, holes, images)
        results["metal_seat_checks"][obs] = audit
        if found:
            metals[obs] = {**found, "native_jacket_path": paths[obs]}
    for left, right in combinations(metals, 2):
        a, b = metals[left], metals[right]
        proof = calibrated_seat_pair(frames[left], a, frames[right], b, holes, plane)
        results["seat_pairs"].append({"observations": [left, right], **proof})
        if proof["accepted"]:
            proposals.append({"hole": a["localized_hole"], "observations": {left: a, right: b},
                              "proof": proof, "reason": "same_anchored_wire_and_two_visible_board_level_metal_seats"})
    isolated = [{"hole": saw["localized_hole"], "observations": {obs: saw},
                 "reason": "local_metal_without_paired_surface_confirmation"} for obs, saw in metals.items()]
    return proposals, isolated, results


def unique_candidates(rows, roles):
    by_hole = {}
    for row in rows:
        selected = by_hole.setdefault(row["hole"], row)
        selected["observations"].update(row["observations"])
    return [{"role": roles[0], **row} for row in by_hole.values()]


def find(record, frames, holes, plane, images):
    target = record["target"]
    external = set(target["locked_roles"].values())
    roles = [role for role in target["labels"] if role not in target["locked_roles"]]
    if len(roles) != 1:
        return {"contacts": [], "proposals": [], "diagnostics": {"reason": "not_one_fixed_instrument_end"}}
    seated, hypotheses, route_checks = [], [], []
    for anchor in target["public_visual_anchors"]:
        if anchor.get("external") not in external or "insulation_color" not in anchor:
            continue
        source_views = jacket_images(frames, anchor)
        if source_views is None:
            continue
        source = source_views[anchor["observation"]]
        center = anchor_point(source, anchor)
        for color, path in wire_paths(source, anchor):
            if len(path) < 30 or np.linalg.norm(path[0] - center) > .35 * source.local_pitch(center):
                continue
            distance = distance_transform_edt(wire_color(source.rgb, color))
            tail = center_tail(path, source, distance)
            passed, tentative, check = route_observations(frames, source_views, source, tail, path, color,
                                                          holes, plane, images)
            route_checks.append({"source_view": source.observation, "color": color, "instrument": anchor["external"],
                                 "source_anchor_native": rounded(center), "source_tail_native": rounded(tail), **check})
            seated.extend(passed)
            hypotheses.extend(tentative)
    choices = unique_candidates(seated, roles)
    proposals = unique_candidates(hypotheses, roles) if not choices else []
    return {"contacts": choices if len(choices) == 1 else [], "proposals": proposals,
            "diagnostics": {"route_checks": route_checks,
                            "reason": "unique_paired_surface_observation" if len(choices) == 1 else
                            "conflicting_surface_observations" if choices else "no_paired_surface_observation"}}
