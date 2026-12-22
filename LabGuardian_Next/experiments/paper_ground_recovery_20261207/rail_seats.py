"""Re-observe seated metal at a source-bound neutral jacket endpoint.

Candidates start at visible, anchored jacket paths, never an old contact or
an answer hole. A second view must independently supply metal and a nearby
ordered neutral stem. Calibrated geometry tests their agreement. Distinct
source roles cannot claim the same aperture.
"""

from itertools import product
from pathlib import Path
import sys

import numpy as np


EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENTS / "e2_independent_contacts_20261207")]
from find_wires import calibrated_seat_pair, metal_seat
from trace_evidence import anchor_point, projected, ray_at_height, rounded


def local_stem(frame, seat):
    """Measure a short dark neutral ribbon attached to the visible metal."""
    point = np.asarray(seat, dtype=float)
    pitch = frame.local_pitch(point)
    angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    along = np.column_stack((np.cos(angles), np.sin(angles)))
    normal = np.column_stack((-along[:, 1], along[:, 0]))
    radial = np.arange(.27, 1.37, .13)
    centers = point + pitch * along[:, None, :] * radial[None, :, None]
    flanks = pitch * normal[:, None, :] * .28

    def sample(xy):
        shape = xy.shape
        return frame.sample(xy.reshape(-1, 2)).reshape(shape[:-1] + (3,))

    rgb = sample(centers)
    inner = rgb.mean(axis=-1)
    chroma = np.ptp(rgb, axis=-1)
    edge = np.minimum(sample(centers + flanks).mean(axis=-1), sample(centers - flanks).mean(axis=-1))
    exists = ((centers >= 0) & (centers < frame.rgb.shape[1::-1])).all(axis=-1)
    ribbon = exists & (inner < .51) & (chroma < .16) & (edge - inner >= .075)
    faithful = ribbon[:, :6].sum(axis=1) >= 5
    weight = np.where(ribbon, edge - inner, 0).sum(axis=1)
    alternatives = np.argsort(weight)[::-1]
    routes = []
    for index in alternatives:
        if not faithful[index] or ribbon[index].sum() < 6:
            continue
        route = centers[index][ribbon[index]]
        if any(np.linalg.norm(route[-1] - previous[-1]) < .25 * pitch for previous in routes):
            continue
        routes.append(route)
    return routes


def path_from_anchor(record, observation, frame, path):
    external = set(record["target"]["locked_roles"].values())
    public = (a for a in record["target"]["public_visual_anchors"]
              if a["observation"] == observation and a.get("external") in external)
    return any(np.linalg.norm(anchor_point(frame, a) - path[0]) <= .38 * frame.local_pitch(path[0]) for a in public)


def resample(path, positions):
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    return np.column_stack([np.interp(positions, arc, path[:, axis]) for axis in (0, 1)])


def anchor_binding(record, frames, observation, path, track):
    frame = frames[observation]
    if path_from_anchor(record, observation, frame, path):
        return {"kind": "direct_instrument_entry"}
    candidates = track.get("diagnostics", {}).get("transferred_anchors", {}).get(observation, [])
    path_transfer = [row for row in candidates if row.get("unique_prefix") is True
                     and np.linalg.norm(np.asarray(row["point_native"]) - path[0]) <= 1
                     and np.linalg.norm(np.asarray(row["terminal_native"]) - path[-1]) <= 1]
    if len(path_transfer) != 1:
        return None
    transfer = path_transfer[0]
    previous = transfer.get("source_view")
    if previous not in frames or previous == observation:
        return None
    source = frames[previous]
    native = np.asarray(transfer.get("source_path_native", []), dtype=float)
    root = np.asarray(transfer.get("point_native", []), dtype=float)
    if (native.ndim != 2 or native.shape[1] != 2 or len(native) < 8
            or root.shape != (2,) or not np.isfinite(native).all()
            or not path_from_anchor(record, previous, source, native)
            or np.linalg.norm(root - path[0]) > .35 * frame.local_pitch(path[0])):
        return None
    return {"kind": "calibrated_unique_instrument_entry_transfer", "source_view": previous,
            "transferred_view": observation, "match_rank": transfer["match_rank"],
            "competing_prefix_margin": transfer.get("competing_prefix_margin")}


def source_suffix(path, seat, pitch):
    """Retain ordered jacket points behind the contact, sampled by arclength."""
    distance = np.linalg.norm(np.diff(path, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(distance)]
    end = int(np.argmin(np.linalg.norm(path - seat, axis=1)))
    if np.linalg.norm(path[end] - seat) > .62 * pitch or arc[end] < 1.48 * pitch:
        return np.empty((0, 2))
    keep = arc[end] - np.array([.38, .58, .78, .98, 1.2, 1.45]) * pitch
    return resample(path, keep)


def aligned_stem(source, target, source_tail, alt_stems, point, plane):
    """Match a short local ordered stem to physically calibrated epipolar bands."""
    if not len(source_tail) or not alt_stems:
        return None
    pitch = target.local_pitch(point)
    heights = plane + np.linspace(-.15, 1.55, 27)
    bands = np.asarray([[projected(target.view["camera"], ray_at_height(source, xy, height))
                         for height in heights] for xy in source_tail])
    if not np.isfinite(bands).all():
        return None
    matches = []
    for route in alt_stems:
        distances = np.linalg.norm(bands[:, :, None, :] - route[None, None, :, :], axis=-1).min(axis=1)
        closest = distances.argmin(axis=1)
        errors = distances[np.arange(len(closest)), closest] / pitch
        supported = errors <= .3
        if supported.sum() < 4 or np.any(np.diff(closest[supported]) < -1):
            continue
        if np.ptp(closest[supported]) < 2:
            continue
        matches.append((float(np.median(errors[supported])), route, supported))
    if not matches:
        return None
    error, route, supported = min(matches, key=lambda row: (row[0], -int(row[2].sum())))
    return {"native_local_stem": rounded(route), "aligned_source_samples": int(supported.sum()),
            "median_distance_in_pitches": round(error, 4)}


def candidate_anchors(source, path, holes, images):
    """Positive metal must connect to the tracked cap or its observed terminal ribbon."""
    cap = path[-1]
    yield_from = {}
    observed, audit = metal_seat(source, cap, holes, images)
    if observed is not None:
        yield_from[observed["localized_hole"]] = (observed, path, audit)
    pitch = source.local_pitch(cap)
    reverse_prefix = resample(path[::-1], np.arange(0, .97, .11) * pitch)
    back = reverse_prefix[-1] - reverse_prefix[0]
    if np.linalg.norm(back) < .45 * pitch:
        return list(yield_from.values()), audit
    for index in source.neighbouring_holes(cap, 4):
        hole = source.names[index]
        if hole in yield_from:
            continue
        projected_hole = source.xy[index]
        if np.linalg.norm(projected_hole - cap) > .93 * pitch:
            continue
        seen, evidence = metal_seat(source, projected_hole, holes, images)
        if seen is None:
            continue
        point = np.asarray(seen["native_endpoint"])
        if np.linalg.norm(point - cap) > .85 * pitch or np.dot(point - cap, back) > .21 * pitch * np.linalg.norm(back):
            continue
        continuations = []
        for path_tail in local_stem(source, point):
            direction = path_tail[-1] - point
            if np.dot(direction, back) < .7 * np.linalg.norm(direction) * np.linalg.norm(back):
                continue
            distances = np.linalg.norm(path_tail[:, None, :] - reverse_prefix[None, :, :], axis=-1)
            near = distances.min(axis=1) <= .30 * pitch
            if near.sum() < 3:
                continue
            first = np.argmin(distances.min(axis=1))
            target = distances[first].argmin()
            tail = path_tail[:first + 1][::-1]
            remaining = np.linalg.norm(path - reverse_prefix[target], axis=1).argmin()
            continuation = np.concatenate((path[:remaining + 1], tail))
            continuations.append((float(np.median(distances.min(axis=1)[near])), continuation, path_tail))
        if continuations:
            _, continuation, tail = min(continuations, key=lambda entry: entry[0])
            yield_from[hole] = (seen, continuation, {**evidence, "observed_approach_stem": rounded(tail),
                                                    "reason": "metal_connected_to_cap_by_observed_terminal_ribbon"})
    return list(yield_from.values()), audit


def measure_track(record, frames, holes, plane, images, observation, raw_path, track):
    source = frames[observation]
    path = np.asarray(raw_path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 8 or not np.isfinite(path).all():
        return [], [{"reason": "path_missing_or_unusable"}]
    bound = anchor_binding(record, frames, observation, path, track)
    if bound is None:
        return [], [{"reason": "not_a_source_anchored_path"}]
    candidates, reason = candidate_anchors(source, path, holes, images)
    if not candidates:
        return [], [{"observation": observation, "reason": reason}]
    outcomes, audits = [], []
    for seated, continuation, evidence in candidates:
        result, detail = confirm_seat(record, frames, holes, plane, images, observation, continuation, seated, evidence)
        audits.append({**detail, "source_binding": bound, "source_seat": evidence})
        if result is not None:
            outcomes.append(result)
    return outcomes, audits


def confirm_seat(record, frames, holes, plane, images, observation, path, seated, source_evidence):
    source = frames[observation]
    hole = seated["localized_hole"]
    point = np.asarray(seated["native_endpoint"])
    suffix = np.asarray(source_evidence.get("observed_approach_stem", []))
    if not len(suffix):
        suffix = source_suffix(path, point, source.local_pitch(point))
    if not len(suffix):
        return None, {"observation": observation, "hole": hole, "reason": "seat_not_at_end_of_source_path"}
    seated["native_jacket_path"] = rounded(path[np.linspace(0, len(path) - 1, min(len(path), 120), dtype=int)])
    observations = {observation: seated}
    attempts = []
    for other, target in frames.items():
        if other == observation or hole not in target.holes:
            continue
        other_seat, other_audit = metal_seat(target, target.holes[hole], holes, images)
        audit = {"observation": other, "seat_test": other_audit}
        attempts.append(audit)
        if other_seat is None:
            continue
        paired = calibrated_seat_pair(source, seated, target, other_seat, holes, plane)
        audit["calibrated_metal_pair"] = paired
        if not paired["accepted"]:
            continue
        other_point = np.asarray(other_seat["native_endpoint"])
        aligned = aligned_stem(source, target, suffix, local_stem(target, other_point), other_point, plane)
        if aligned is None:
            audit["reason"] = "metal_agrees_but_local_jackets_not_linked"
            continue
        audit["ordered_local_stem"] = aligned
        observations[other] = {**other_seat, **aligned, "proof": paired,
                               "native_jacket_path": aligned["native_local_stem"]}
    roles = [role for role in record["target"]["labels"] if role not in record["target"]["locked_roles"]]
    details = {"observation": observation, "hole": hole, "reason": "metal_and_ordered_jacket_agreement"
               if len(observations) >= 2 else "unconfirmed_other_view_jacket", "attempts": attempts}
    return {"hole": hole, "role": roles[0], "observations": observations,
            "paired": len(observations) >= 2, "reason": details["reason"]}, details


def unique_assignment(options):
    """Commit only roles with the same aperture in every maximal disjoint assignment."""
    indices = list(options)
    if not indices:
        return {}
    assignments = []
    count = -1
    for assignment in product(*[[None, *options[index]] for index in indices]):
        used = [value for value in assignment if value is not None]
        if len(set(used)) != len(used) or len(used) < count:
            continue
        if len(used) > count:
            assignments, count = [], len(used)
        assignments.append(assignment)
    result = {}
    for i, index in enumerate(indices):
        values = {assignment[i] for assignment in assignments}
        if len(values) == 1 and None not in values:
            result[index] = next(iter(values))
    return result


def verify_group(records, frames, holes, plane, images, tracks):
    """Return per-record measurements using only source-connected jacket paths."""
    options, outcomes, proposals, audits = {}, {}, {}, {}
    for record in records:
        identity = record["id"]
        track = tracks.get(identity, {})
        role = [r for r in record["target"]["labels"] if r not in record["target"]["locked_roles"]]
        best, diagnostics = {}, []
        if len(role) == 1:
            for observation, paths in track.get("paths", {}).items():
                if observation not in frames:
                    continue
                for path in paths:
                    results, audit = measure_track(record, frames, holes, plane, images, observation, path, track)
                    diagnostics.extend(audit)
                    for result in results:
                        hole = result["hole"]
                        if hole not in best or len(result["observations"]) > len(best[hole]["observations"]):
                            best[hole] = result
        audits[identity] = {"tracker": track.get("diagnostics", {}), "seat_checks": diagnostics}
        options[identity] = {hole: result for hole, result in best.items() if result["paired"]}
        proposals[identity] = list(best.values())
    selected = unique_assignment(options)
    for identity in options:
        confirmed = [options[identity][selected[identity]]] if identity in selected else []
        outcomes[identity] = {"contacts": confirmed, "proposals": proposals[identity] if not confirmed else [],
                              "diagnostics": {**audits[identity],
                                              "reason": "unique_disjoint_assignment" if confirmed else
                                              "ambiguous_disjoint_assignment" if options[identity] else
                                              "no_paired_anchored_contact_support"}}
    return outcomes
