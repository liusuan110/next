"""Search the calibrated axial lane around a frozen resistor body.

All hypotheses come from the visible body and the public hole grid. A narrow
RGB ridge near the hole mouth is evidence for a possible seat, but cannot
authorize a contact without compatible shaft samples in another view.
"""

import numpy as np

from trace_evidence import anchor_point, cross_view_checks, passive_body, passive_trace, rounded
from wire_join import board_tilt


# Shaft, seating, continued lead, and cross-view thresholds are those of the
# previous frozen RGB verifier. The search lane does not use the old menu.
MAXIMUM_AXIAL_REACH_PITCHES = 8
MAXIMUM_LATERAL_DISTANCE_PITCHES = .75


def _record_trace(frame, trace, projected_site):
    shaft = rounded(frame.native(np.asarray(trace["shaft_display"])))
    descent = (rounded(frame.native(np.asarray(trace["descent_display"])))
               if trace["descent_display"] else [])
    return {
        "shaft_native_path": shaft,
        "descent_native_path": descent,
        "shaft_native_samples_supported": [value >= .035 for value in trace["shaft_contrast"]],
        "descent_native_samples_supported": [value >= .035 for value in trace["descent_contrast"]],
        "native_projected_hole": rounded(projected_site),
        "shaft_support": trace["shaft_contrast_support"],
        "descent_support": trace["descent_contrast_support"],
        "continuation_support": trace["beyond_turn_contrast_support"],
        "oblique": bool(board_tilt(frame) <= .95),
    }


def _search_sites(source, body_center, axis, pitch, labels):
    perpendicular = np.array([-axis[1], axis[0]])
    for hole, projected_site in sorted(source.holes.items()):
        offset = projected_site - body_center
        along = float(offset @ axis) / pitch
        across = float(offset @ perpendicular) / pitch
        if (1.05 <= abs(along) <= MAXIMUM_AXIAL_REACH_PITCHES
                and abs(across) <= MAXIMUM_LATERAL_DISTANCE_PITCHES):
            yield labels[0] if along < 0 else labels[1], hole


def _score_site(role, hole, frames, holes, plane, body, images):
    traces = []
    for obs in body["matches"]:
        frame = frames[obs]
        if hole not in frame.holes:
            continue
        trace = passive_trace(frame, frame.holes[hole], holes[hole], body, hole, True)
        if trace is not None:
            traces.append(trace)
    if not traces:
        return None
    matches = cross_view_checks(frames, traces, plane)
    observations = {}
    verified, plausible = {}, {}
    for trace in traces:
        obs = trace["observation"]
        frame = frames[obs]
        detail = _record_trace(frame, trace, frame.holes[hole])
        observations[obs] = detail
        possible_seat = (detail["oblique"] and (detail["descent_support"] or 0) >= .75
                         and detail["descent_native_samples_supported"][-1]
                         and detail["continuation_support"] <= .25)
        if not possible_seat:
            continue
        detail["possible_descent_at_mouth"] = True
        matching = [row for row in matches if trace["id"] in row["trace_ids"]
                    and row["median_rgb_sample_gap_in_pitches"] <= .25
                    and row["fraction_within_quarter_pitch"] >= .75]
        display_endpoint = trace["descent_display"][-1]
        try:
            measured = images.locate(frame.metadata, display_endpoint)["hole"]
        except ValueError:
            measured = None
        detail["ridge_endpoint_lands_at_proposed_site"] = measured == hole
        last_gap = max((i for i, visible in enumerate(detail["descent_native_samples_supported"])
                        if not visible), default=-1)
        native_contact = {**detail, "native_endpoint": detail["descent_native_path"][-1],
                          "native_path": detail["descent_native_path"][last_gap + 1:]}
        if measured == hole and len(traces) >= 2:
            # Both views have a shaft hypothesis from the anchored body, and
            # the oblique descent reaches a calibrated opening. The visible
            # shafts may still be different physical leads.
            plausible[obs] = native_contact
        if detail["shaft_support"] >= .60 and matching and measured == hole:
            verified[obs] = {**native_contact, "shaft_matches": matching}
    reason = ("same_role_shaft_matched_and_oblique_seat_supported" if verified else
              "oblique_descent_without_reliable_target_owned_shaft"
              if any(row.get("possible_descent_at_mouth") for row in observations.values())
              else "no_supported_oblique_descent")
    return {"role": role, "hole": hole, "observations": observations, "cross_view_checks": matches,
            "candidate_observations": plausible, "verified_observations": verified, "reason": reason}


def find(record, frames, holes, plane, images):
    """Return only uniquely supported own-lead contacts plus possible seats."""
    target = record["target"]
    picks = [row for row in target["public_visual_anchors"]
             if row["observation"] in frames and "point_display" in row]
    if target["category"] != "resistor" or len(target["labels"]) != 2 or not picks:
        return {"contacts": [], "proposals": [], "diagnostics": {"reason": "no_usable_resistor_body_seed"}}
    anchor = next((row for row in picks if board_tilt(frames[row["observation"]]) > .95), None)
    if anchor is None:
        return {"contacts": [], "proposals": [], "diagnostics": {"reason": "no_overhead_axial_role_anchor"}}
    source = frames[anchor["observation"]]
    seed = anchor_point(source, anchor)
    body = passive_body(source, seed, frames, plane)
    if body is None:
        return {"contacts": [], "proposals": [], "diagnostics": {"reason": "body_seed_has_no_axial_body_rgb"}}
    _, basis = body["matches"][source.observation]
    center, axis, pitch = (basis[key] for key in ("centroid", "axis", "pitch"))
    if axis[0] < 0:
        axis = -axis
    if abs(axis[0]) < .5:
        return {"contacts": [], "proposals": [], "diagnostics": {"reason": "overhead_left_right_role_order_is_ambiguous"}}
    labels = target["labels"]
    sites = list(_search_sites(source, center, axis, pitch, labels))
    results = [site for role, hole in sites
               if (site := _score_site(role, hole, frames, holes, plane, body, images)) is not None]
    contacts = []
    for role in labels:
        matches = [row for row in results if row["role"] == role and row["verified_observations"]]
        if len(matches) == 1:
            match = matches[0]
            contacts.append({"role": role, "hole": match["hole"], "observations": match["verified_observations"],
                             "reason": match["reason"]})
        elif len(matches) > 1:
            for match in matches:
                match["reason"] = "more_than_one_supported_hole_for_role"
    return {
        "contacts": contacts,
        "proposals": [{"role": row["role"], "hole": row["hole"], "reason": row["reason"],
                       "observations": row["candidate_observations"]}
                      for row in results if row["candidate_observations"] and not row["verified_observations"]],
        "diagnostics": {
            "method": "public_grid_search_along_rgb_body_axis",
            "source_view": source.observation,
            "role_order": "overhead_left_to_right",
            "body_anchors": {obs: {"native_center": rounded(measured["centroid"])}
                             for obs, (_, measured) in body["matches"].items()},
            "sites_tested": len(sites),
            "possible_seats": [{"role": row["role"], "hole": row["hole"],
                                "reason": row["reason"], "observations": row["observations"]}
                               for row in results if any(obs.get("possible_descent_at_mouth")
                                                         for obs in row["observations"].values())],
            "sites_with_detected_shaft": results,
        },
    }
