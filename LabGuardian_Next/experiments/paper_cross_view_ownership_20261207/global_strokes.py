"""Bind verified terminal approaches to the two instrument entrances in a shared view."""

from itertools import product

import numpy as np

from crossing_tracks import shared_entries, traverse
from neutral_tracks import path_length, pitch_of, rounded
from rail_seats import measure_track
from reverse_support import MAX_JOIN_TURN_DEGREES, joining_angles
from oblique_tips import candidate_apertures, confirm_terminal_tips


def parent_path(parent, end):
    result = [end]
    while parent[result[-1]] is not None:
        result.append(parent[result[-1]])
    return result


def entrance_prefix(frame, component, forbidden):
    """Extend a public entrance toward a unique nearby frame-edge continuation."""
    root, parent, edges, _, pitch = component
    width, height = frame.luma.shape[::-1]
    paths = []
    for point in parent:
        x, y = point
        if len(edges[point]) != 1 or min(x, y, width - 1 - x, height - 1 - y) > .35 * pitch:
            continue
        path = parent_path(parent, point)
        length = path_length(path)[-1]
        if forbidden not in path and length <= 2.5 * pitch:
            paths.append((length, path))
    paths.sort(key=lambda item: item[0])
    if not paths or (len(paths) > 1 and paths[1][0] - paths[0][0] < .5 * pitch):
        return [root]
    return paths[0][1]


def routes_to_aperture(record, frames, holes, plane, images, view, component, prefix, tip, forbidden):
    """Permit a cap on an aperture rim even if it is not a graph leaf."""
    root, parent, _, _, pitch = component
    frame = frames[view]
    supports = tip["routing_stems"].get(view)
    if not supports:
        return []
    aperture = np.asarray(supports[0]["native_endpoint"])
    nearby = np.asarray(list(parent))
    nearby = nearby[np.linalg.norm(nearby - aperture, axis=1) <= .36 * pitch]
    candidates = []
    for cap in nearby:
        reverse = parent_path(parent, tuple(cap))
        if len(reverse) < 8 or forbidden in reverse or set(prefix[:-1]).intersection(reverse):
            continue
        directed = np.asarray(reverse[::-1], dtype=float)
        if path_length(directed)[-1] < 1.45 * pitch:
            continue
        observed, _ = measure_track(record, frames, holes, plane, images, view, directed, {})
        expected = next(iter(tip["observations"].values()))["localized_hole"]
        if any(contact["hole"] == expected and contact["paired"] for contact in observed):
            full = np.asarray(prefix[:-1] + reverse[::-1], dtype=float)
            candidates.append((full, directed, root))
    return candidates


def direction_uncertainty(path, points):
    """Bound angular variation from the sampled flank's geometric spread and pixel quantization."""
    start, end = [int(np.linalg.norm(path - np.asarray(point), axis=1).argmin()) for point in points]
    support = path[start:end + 1]
    if len(support) < 5:
        return np.inf
    vector = support[-1] - support[0]
    length = np.linalg.norm(vector)
    if length < 4:
        return np.inf
    centered = support - support.mean(axis=0)
    direction = vector / length
    normal = [-direction[1], direction[0]]
    residual = np.abs(centered @ normal)
    # Use the spread along the whole visible line, never a standard error that
    # treats adjacent skeleton pixels as statistically independent.
    delta = np.quantile(residual, .90) + .5
    return float(np.degrees(np.arctan2(2 * delta, length)))


def fit_paths(first, second, pitch):
    flanks = joining_angles(first, second, pitch)
    if flanks is None:
        return None
    sums, lower, upper, extremes = [], [], [], []
    for band in flanks:
        measured = []
        errors = []
        for path, turn in zip((first, second), band, strict=True):
            measured.append(turn["angle_degrees"])
            bounds = {side: direction_uncertainty(path, turn[f"{side}_native"])
                      for side in ("incoming", "outgoing")}
            errors.append(sum(bounds.values()))
            turn["flank_uncertainty_degrees"] = {side: round(error, 3) for side, error in bounds.items()}
        if not np.isfinite(errors).all():
            return None
        sums.append(sum(measured))
        lower.append(sum(max(0., angle - error) for angle, error in zip(measured, errors, strict=True)))
        upper.append(sum(angle + error for angle, error in zip(measured, errors, strict=True)))
        extremes.append(max(measured))
        for turn, error in zip(band, errors, strict=True):
            turn["measurement_uncertainty_degrees"] = round(error, 3)
    return {"sum_turn_degrees": rounded(sums), "lower_turn_degrees": rounded(lower),
            "upper_turn_degrees": rounded(upper), "worst_turn_degrees": rounded(extremes), "flanks": flanks}


def shared_flank_advantage(selected, swapped):
    """Bound the change in total turn using common pixels rather than independent errors."""
    margins = []
    for direct, other in zip(selected["flanks"], swapped["flanks"], strict=True):
        # The two alternatives must reuse the same incoming evidence per
        # entrance and the same outgoing evidence per aperture.
        if any(direct[i]["incoming_native"] != other[i]["incoming_native"]
               or direct[i]["outgoing_native"] != other[1 - i]["outgoing_native"] for i in (0, 1)):
            return None
        centers, errors = [], []
        for side in ("incoming", "outgoing"):
            for i in (0, 1):
                a, b = np.asarray(direct[i][f"{side}_native"])
                center = np.degrees(np.arctan2((b - a)[1], (b - a)[0]))
                other_i = i if side == "incoming" else 1 - i
                centers.append(center)
                errors.append(max(direct[i]["flank_uncertainty_degrees"][side],
                                  other[other_i]["flank_uncertainty_degrees"][side]))
        centered = (np.asarray(centers) - centers[0] + 180.) % 360. - 180.
        bounds = np.column_stack((centered - errors, centered + errors))
        if np.ptp(bounds) >= 180.:
            return None
        lo_in, hi_in = sorted((0, 1), key=lambda idx: centered[idx])
        lo_out, hi_out = sorted((2, 3), key=lambda idx: centered[idx])
        if lo_in != lo_out - 2:
            return None
        # For four ordered angles on a common branch, the two assignments'
        # total-turn difference is twice the overlap of the incoming and
        # outgoing intervals. Contract each interval by measured uncertainty.
        left = max(bounds[lo_in, 1], bounds[lo_out, 1])
        right = min(bounds[hi_in, 0], bounds[hi_out, 0])
        margins.append(float(2. * (right - left)))
    return margins


def compare_assignments(identities, tips, options, pitch):
    holes = sorted(tips)
    fits = []
    for order in (holes, holes[::-1]):
        alternatives = []
        for left, right in product(*(options[ident].get(hole, []) for ident, hole in zip(identities, order, strict=True))):
            fit = fit_paths(left[0], right[0], pitch)
            if fit is not None:
                alternatives.append((fit, (left, right)))
        if not alternatives:
            return None, {"reason": "unresolved_visible_flanks_for_one_assignment", "alternatives": [row[0] for row in fits]}
        best, routes = min(alternatives, key=lambda row: max(row[0]["sum_turn_degrees"]))
        # Any plausible alternate route can make this assignment less costly.
        best["minimum_lower_bounds_degrees"] = list(map(float,
            np.min([score["lower_turn_degrees"] for score, _ in alternatives], axis=0)))
        fits.append(({**best, "holes": dict(zip(identities, order, strict=True)), "path_pairs": len(alternatives)},
                     routes, [score for score, _ in alternatives]))
    fits.sort(key=lambda row: max(row[0]["sum_turn_degrees"]))
    (best, routes, _), (_, _, opposite_options) = fits
    margins = []
    coupled_count = 0
    for opposite in opposite_options:
        separate = min(low - high for low, high in zip(opposite["lower_turn_degrees"],
                                                       best["upper_turn_degrees"], strict=True))
        shared = shared_flank_advantage(best, opposite)
        if shared is not None:
            coupled_count += 1
        margins.append(max(separate, min(shared)) if shared is not None else separate)
    separation = min(margins)
    audit = {"alternatives": [row[0] for row in fits], "minimum_separation_degrees": round(separation, 3),
             "same_measured_flank_path_pairs": coupled_count}
    if max(best["worst_turn_degrees"]) > MAX_JOIN_TURN_DEGREES or separation <= 0:
        return None, {**audit, "reason": "angular_uncertainty_intervals_overlap"}
    selected = {ident: (best["holes"][ident], route) for ident, route in zip(identities, routes, strict=True)}
    return selected, {**audit, "reason": "separated_joint_assignment_turn_intervals"}


def verify_global_ownership(records, frames, holes, plane, images, tracks, previous):
    """Return an abstention or a pair of source-owned, independently seated terminals."""
    del tracks  # Only camera-verified unowned aperture proposals are inherited.
    if len(records) != 2 or any(previous[r["id"]]["contacts"] for r in records):
        return None
    entries = shared_entries(records, frames)
    if entries is None:
        return None
    view, seeds = entries
    frame = frames[view]
    components = [traverse(frame, seed) for seed in seeds]
    if any(component is None for component in components):
        return None
    roots = [component[0] for component in components]
    if roots[0] == roots[1] or roots[1] not in components[0][1]:
        return None
    tips = confirm_terminal_tips(frames, holes, plane, images, candidate_holes=candidate_apertures(previous))
    if len(tips) != 2:
        return None
    options = {}
    identities = [record["id"] for record in records]
    for record, component, forbidden in zip(records, components, roots[::-1], strict=True):
        prefix = entrance_prefix(frame, component, forbidden)
        options[record["id"]] = {hole: routes_to_aperture(record, frames, holes, plane, images, view,
            component, prefix, tip, forbidden) for hole, tip in tips.items()}
    selected, audit = compare_assignments(identities, tips, options, pitch_of(frame))
    audit = {**audit, "source_view": view, "unowned_apertures": {name: sorted(tip["observations"]) for name, tip in tips.items()},
             "path_counts": {ident: {hole: len(routes) for hole, routes in value.items()} for ident, value in options.items()}}
    result = {}
    for record in records:
        ident = record["id"]
        prior = previous[ident]
        diag = {**prior["diagnostics"], "terminal_ownership": audit}
        if selected is None:
            result[ident] = {**prior, "diagnostics": diag}
            continue
        hole, (route, anchored, root) = selected[ident]
        role, = [label for label in record["target"]["labels"] if label not in record["target"]["locked_roles"]]
        contact = {"role": role, "hole": hole, "paired": True, "observations": tips[hole]["observations"],
                   "reason": "calibrated_aperture_and_supported_joint_orientation"}
        full = route[np.linspace(0, len(route) - 1, min(160, len(route)), dtype=int)]
        result[ident] = {"contacts": [contact], "proposals": [], "diagnostics": {**diag,
            "reason": contact["reason"], "selected_source_path_native": rounded(full), "source_root_native": list(map(int, root)),
            "selected_cap_native": rounded(anchored[-1])}}
    return result
