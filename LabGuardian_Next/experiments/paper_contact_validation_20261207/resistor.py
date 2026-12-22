"""Confirm a resistor contact when a documented foreground occlusion splits its shaft."""

from pathlib import Path
import sys

import numpy as np


INDEPENDENT = Path(__file__).resolve().parents[1] / "e2_independent_contacts_20261207"
sys.path.insert(0, str(INDEPENDENT))
from find_resistor import find as axis_search
from find_wires import calibrated_seat_pair, metal_seat
from trace_evidence import anchor_point, passive_body, passive_trace, projected, ray_at_height, rounded, unit
from wire_join import board_tilt, intersect_rays


def shaft_samples(frame, trace):
    points = frame.native(trace["shaft_display"])
    supported = np.asarray(trace["shaft_contrast"]) >= .035
    # The pair must independently see the proximal shaft next to the body.
    proximal = np.arange(len(points)) < 2 * len(points) / 3
    return [(index, point) for index, point in enumerate(points) if supported[index] and proximal[index]]


def ordered_matches(a, b, left, right, body, axis, span, plane):
    matches = []
    for i, ap in left:
        for j, bp in right:
            world = intersect_rays(a, b, ap, bp)
            offset = world[[0, 2]] - body[[0, 2]]
            distance = float(offset @ axis)
            lateral = float(axis[0] * offset[1] - axis[1] * offset[0])
            if not (.25 < distance < span and abs(lateral) <= .26 and .15 < world[1] - plane < 1.65):
                continue
            errors = [float(np.linalg.norm(projected(frame.view["camera"], world) - point) / frame.local_pitch(point))
                      for frame, point in ((a, ap), (b, bp))]
            if max(errors) <= .12:
                matches.append({"i": i, "j": j, "distance": distance, "lateral": lateral, "world": world,
                                "native": (ap, bp), "error": sum(errors)})
    if not matches:
        return []
    chains = []

    def rank(rows):
        return len(rows), -sum(row["error"] for row in rows)

    for offset, entry in enumerate(matches):
        shorter = [chain for ending, chain in zip(matches[:offset], chains)
                   if ending["i"] < entry["i"] and ending["j"] < entry["j"]
                   and ending["distance"] < entry["distance"]]
        chains.append([*max(shorter, key=rank, default=[]), entry])
    return max(chains, key=rank)


def occluding_span(frame, start, finish):
    samples = np.linspace(start, finish, max(3, int(np.linalg.norm(finish - start))))
    pixels = frame.sample(samples)
    pitch = frame.local_pitch(finish)
    dark_or_colored = (pixels.mean(axis=1) < .3) | (np.ptp(pixels, axis=1) >= .26)
    # A gap explained by a foreground object must extend beyond a projected hole.
    non_aperture = np.linalg.norm(samples[:, None] - frame.xy, axis=2).min(axis=1) > .42 * pitch
    length = 0
    for occluded in dark_or_colored & non_aperture:
        length = length + 1 if occluded else 0
        if length >= .18 * pitch:
            return True
    return False


def seat_evidence(frames, holes, plane, images, hole, descending_view, descent_point):
    observations = {}
    for obs, frame in frames.items():
        if board_tilt(frame) > .95 or hole not in frame.holes:
            continue
        metal, _ = metal_seat(frame, frame.holes[hole], holes, images)
        if metal:
            observations[obs] = metal
    original = observations.get(descending_view)
    source = frames[descending_view]
    if (not original or np.linalg.norm(np.asarray(original["native_endpoint"]) - descent_point)
            > .24 * source.local_pitch(descent_point)):
        return {}, []
    pairs = []
    for obs, other in observations.items():
        if obs == descending_view:
            continue
        proof = calibrated_seat_pair(source, original, frames[obs], other, holes, plane)
        if proof["accepted"]:
            pairs.append({"observations": [descending_view, obs], **proof})
    return observations, pairs


def transferred_seed(anchor, top, frames, plane):
    """Corroborate an oblique body anchor with reciprocal RGB matching."""
    source = frames[anchor["observation"]]
    point = anchor_point(source, anchor)
    forward = passive_body(source, point, frames, plane)
    if not forward or forward["world"] is None or top.observation not in forward["matches"]:
        return None
    predicted_top, target = forward["matches"][top.observation]
    center = target["centroid"]
    reverse = passive_body(top, center, frames, plane)
    if not reverse or reverse["world"] is None or source.observation not in reverse["matches"]:
        return None
    predicted_source, original = reverse["matches"][source.observation]
    _, source_appearance = forward["matches"][source.observation]
    source_error = float(np.linalg.norm(predicted_source - point) / original["pitch"])
    overhead_error = float(np.linalg.norm(predicted_top - center) / target["pitch"])
    world_error = float(np.linalg.norm(forward["world"] - reverse["world"]))
    height = forward["world"][1]
    ends = [center + sign * .45 * target["pitch"] * target["axis"] for sign in (-1, 1)]
    reprojection = [projected(source.view["camera"], ray_at_height(top, p, height)) for p in ends]
    alignment = abs(float(source_appearance["axis"] @ unit(reprojection[1] - reprojection[0])))
    if (source_error > .4 or overhead_error > .42 or world_error > .45 or alignment < .85
            or target["elongation"] < 1.5 or source_appearance["elongation"] < 1.25):
        return None
    return center, {"source_observation": source.observation, "source_seed_native": rounded(point),
                    "overhead_observation": top.observation, "overhead_seed_native": rounded(center),
                    "source_reprojection_pitches": round(source_error, 3),
                    "overhead_reprojection_pitches": round(overhead_error, 3),
                    "reciprocal_world_gap_pitches": round(world_error, 3),
                    "absolute_axis_cosine": round(alignment, 3)}


def search_record(record, frames, plane):
    target = record["target"]
    anchors = [row for row in target["public_visual_anchors"] if row["observation"] in frames
               and ("point_display" in row or "rect_display" in row)]
    overhead_views = [frame for frame in frames.values() if board_tilt(frame) > .95]
    if len(overhead_views) != 1:
        return record, {"reason": "no_unique_overhead_camera"}
    overhead = overhead_views[0]
    if any(row["observation"] == overhead.observation and "point_display" in row for row in anchors):
        return record, {"reason": "original_overhead_anchor"}
    transfers = [entry for row in anchors if row["observation"] != overhead.observation
                 if (entry := transferred_seed(row, overhead, frames, plane))]
    if not transfers:
        return record, {"reason": "no_calibrated_oblique_to_overhead_body_match"}
    center, evidence = min(transfers, key=lambda entry: entry[1]["source_reprojection_pitches"])
    if any(np.linalg.norm(other - center) > .35 * overhead.local_pitch(center) for other, _ in transfers):
        return record, {"reason": "oblique_body_anchors_disagree_about_the_overhead_object"}
    anchor = {"observation": overhead.observation, "point_display": overhead.display(center),
              "kind": "calibrated_reciprocal_rgb_body_transfer"}
    return {**record, "target": {**target, "public_visual_anchors": [anchor]}}, evidence


def role_geometry(record, frames, plane):
    anchor = next((row for row in record["target"]["public_visual_anchors"]
                   if row["observation"] in frames and "point_display" in row
                   and board_tilt(frames[row["observation"]]) > .95), None)
    if not anchor:
        return None
    source = frames[anchor["observation"]]
    body = passive_body(source, anchor_point(source, anchor), frames, plane)
    if not body:
        return None
    _, basis = body["matches"][source.observation]
    axis = basis["axis"]
    if abs(axis[0]) < .5:
        return None
    return {"observation": source.observation, "center_native": rounded(basis["centroid"]),
            "unit_axis_native": rounded(axis if axis[0] >= 0 else -axis, 6)}


def partial_ownership(record, frames, holes, plane, images, proposal):
    hole = proposal["hole"]
    overhead = next(row for row in record["target"]["public_visual_anchors"]
                    if "point_display" in row and row["observation"] in frames
                    and board_tilt(frames[row["observation"]]) > .95)
    reference = frames[overhead["observation"]]
    body = passive_body(reference, anchor_point(reference, overhead), frames, plane)
    if not body or body["world"] is None:
        return None, {"reason": "body_has_no_cross_view_location"}
    origin = body["world"]
    displacement = holes[hole][[0, 2]] - origin[[0, 2]]
    span = float(np.linalg.norm(displacement))
    if span < .25:
        return None, {"reason": "proposed_hole_is_under_the_resistor_body"}
    axis = displacement / span
    tracks = {}
    for obs in body["matches"]:
        if hole in frames[obs].holes:
            trace = passive_trace(frames[obs], frames[obs].holes[hole], holes[hole], body, hole, True)
            if trace:
                tracks[obs] = shaft_samples(frames[obs], trace)
    checks = []
    for obs, descent in proposal["observations"].items():
        source = frames[obs]
        endpoint = np.asarray(descent["native_endpoint"])
        path = np.asarray(descent["native_path"])
        if len(path) < 4 or np.linalg.norm(path[0] - path[-1]) < .16 * source.local_pitch(endpoint):
            checks.append({"observation": obs, "reason": "no_continuous_observed_descent_at_the_mouth"})
            continue
        mouth_obs, pairs = seat_evidence(frames, holes, plane, images, hole, obs, endpoint)
        if not pairs:
            checks.append({"observation": obs, "reason": "no_two_oblique_observations_of_the_same_metal_at_the_mouth"})
            continue
        if obs not in tracks:
            continue
        for other, samples in tracks.items():
            if other == obs:
                continue
            matched = ordered_matches(source, frames[other], tracks[obs], samples, origin, axis, span, plane)
            check = {"observation": obs, "other_shaft_view": other, "proximal_pairs": len(matched),
                     "mouth_pairs": pairs}
            checks.append(check)
            if len(matched) < 4 or max(matched[0]["i"], matched[0]["j"]) > 3:
                check["reason"] = "insufficient_ordered_body_near_shaft_matches"
                continue
            distances = np.asarray([row["distance"] for row in matched])
            if distances[-1] - distances[0] < .55 or span - distances[-1] > 1.5:
                check["reason"] = "shaft_evidence_too_short_or_unknown_span_too_long"
                continue
            heights = np.asarray([row["world"][1] - plane for row in matched])
            height_fit = np.polyfit(distances, heights, 1)
            residual = float(np.max(np.abs(heights - np.polyval(height_fit, distances))))
            at_bend = float(np.polyval(height_fit, span))
            if residual > .12 or not .15 < at_bend < 1.65 or abs(height_fit[0]) > .32:
                check["reason"] = "the_triangulated_shaft_does_not_extend_physically_to_the_bend"
                continue
            bend = path[0]
            expected_bend = projected(source.view["camera"], holes[hole] + [0, at_bend, 0])
            deviation = float(np.linalg.norm(bend - expected_bend) / source.local_pitch(bend))
            check.update(shaft_height_at_bend=round(at_bend, 3), bend_gap_pitches=round(deviation, 3),
                         shaft_fit_error_pitches=round(residual, 3))
            if deviation > .28 or not occluding_span(source, matched[-1]["native"][0], bend):
                check["reason"] = "no_compatible_visible_bend_across_an_observed_occluder"
                continue
            accepted = {**proposal, "reason": "matched_proximal_shaft_across_observed_occluder_to_two_view_metal_seat",
                        "observations": {view: {**mouth_obs[view], **({"native_path": descent["native_path"]}
                                         if view == obs else {})} for view in pairs[0]["observations"]},
                        "proximal_shaft_native": {obs: rounded([row["native"][0] for row in matched]),
                                                  other: rounded([row["native"][1] for row in matched])},
                        "proof": check}
            check["reason"] = accepted["reason"]
            return accepted, {"checks": checks}
    return None, {"reason": "partial_shaft_and_mouth_not_jointly_confirmed", "checks": checks}


def find(record, frames, holes, plane, images):
    record, transfer = search_record(record, frames, plane)
    result = axis_search(record, frames, holes, plane, images)
    contacts = result["contacts"]
    assigned_roles = {row["role"] for row in contacts}
    attempts, verified = [], []
    for proposal in result["proposals"]:
        if proposal["role"] in assigned_roles:
            continue
        accepted, detail = partial_ownership(record, frames, holes, plane, images, proposal)
        attempts.append({"role": proposal["role"], "hole": proposal["hole"], **detail})
        if accepted:
            verified.append(accepted)
    for row in verified:
        if sum(other["role"] == row["role"] for other in verified) == 1:
            contacts.append(row)
    resolved = {(row["role"], row["hole"]) for row in contacts}
    result["proposals"] = [row for row in result["proposals"] if (row["role"], row["hole"]) not in resolved]
    result["diagnostics"]["body_anchor_provenance"] = transfer
    result["diagnostics"]["role_geometry"] = role_geometry(record, frames, plane)
    result["diagnostics"]["partial_ownership_attempts"] = attempts
    return result
