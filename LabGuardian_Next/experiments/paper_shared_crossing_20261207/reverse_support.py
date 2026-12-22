"""Resolve two instrument leads at a shared, visible crossing.

The alternatives must already bind each source entry to a real seat attested
by two cameras. The shared-camera silhouette then tests which incoming and
outgoing strokes join through their crossing. This never estimates a hole.
"""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from neutral_tracks import path_length, pitch_of


RIBBON_RADII = (.15, .22, .30)
TANGENT_WINDOW = .80
MAX_JOIN_TURN_DEGREES = 35.
MIN_ALTERNATIVE_MARGIN_DEGREES = 20.


def local_turn(path, distances, radius, pitch):
    """Use only visible material outside both sides of the intersecting region."""
    shared = np.flatnonzero(distances <= radius * pitch)
    if shared.size == 0:
        return None
    arc = path_length(path)
    before, after = arc[shared[0]], arc[shared[-1]]
    window = TANGENT_WINDOW * pitch
    offsets = np.array([before - 1.30 * window, before - .25 * window,
                        after + .25 * window, after + 1.30 * window])
    if offsets[0] < 0 or offsets[-1] > arc[-1] or after - before > 4.2 * pitch:
        return None
    points = np.column_stack([np.interp(offsets, arc, path[:, axis]) for axis in (0, 1)])
    incoming, outgoing = points[1] - points[0], points[3] - points[2]
    denominator = np.linalg.norm(incoming) * np.linalg.norm(outgoing)
    if denominator < (.50 * window) ** 2:
        return None
    cosine = np.clip(float(incoming @ outgoing) / denominator, -1., 1.)
    return {"angle_degrees": float(np.degrees(np.arccos(cosine))),
            "incoming_native": points[:2].round(3).tolist(), "outgoing_native": points[2:].round(3).tolist(),
            "crossing_native": path[shared[[0, -1]]].round(3).tolist()}


def joining_angles(first, second, pitch):
    if (np.linalg.norm(first[0] - second[0]) < .55 * pitch
            or np.linalg.norm(first[-1] - second[-1]) < .55 * pitch):
        return None
    first_distances = cKDTree(second).query(first)[0]
    second_distances = cKDTree(first).query(second)[0]
    angles = [[local_turn(first, first_distances, radius, pitch),
               local_turn(second, second_distances, radius, pitch)] for radius in RIBBON_RADII]
    return None if any(turn is None for pair in angles for turn in pair) else angles


def positive_options(entries, hole, view):
    """Accept only an entry-bound original path seated with another picture."""
    for item in entries:
        contact = item["contact"]
        path = np.asarray(item["path"], dtype=float)
        observations = contact.get("observations", {})
        if (contact.get("hole") == hole and contact.get("paired") is True and view in observations
                and any(obs != view and witness.get("proof", {}).get("accepted") is True
                        for obs, witness in observations.items()) and path.ndim == 2
                and path.shape[1] == 2 and len(path) >= 8 and np.isfinite(path).all()):
            yield path, contact


def resolve_joint_crossing(view, options, frames):
    """Return a joint result only when distinct physical tips have stable owners."""
    identities = sorted(options)
    audit = {"view": view, "alternatives": []}
    if len(identities) != 2 or view not in frames:
        return {}, {**audit, "reason": "requires_two_leads_sharing_one_source_image"}
    pitch = pitch_of(frames[view])
    first, second = identities
    fits = []
    for holes in product(sorted(options[first]), sorted(options[second])):
        if holes[0] == holes[1]:
            continue
        confirmed = [list(positive_options(options[identity][hole], hole, view))
                     for identity, hole in zip(identities, holes, strict=True)]
        if not all(confirmed):
            continue
        candidates = []
        for (left, left_contact), (right, right_contact) in product(*confirmed):
            measurements = joining_angles(left, right, pitch)
            if measurements is None:
                continue
            worst = [max(turn["angle_degrees"] for turn in pair) for pair in measurements]
            candidates.append((worst, measurements, (left_contact, right_contact)))
        if not candidates:
            audit["alternatives"].append({"holes": dict(zip(identities, holes, strict=True)),
                                          "reason": "crossing_lacks_two_visible_separated_flanks"})
            continue
        worst, measurements, contacts = min(candidates, key=lambda candidate: max(candidate[0]))
        fits.append((worst, holes, contacts))
        audit["alternatives"].append({"holes": dict(zip(identities, holes, strict=True)),
                                      "worst_turn_degrees": [round(angle, 3) for angle in worst],
                                      "flanks": measurements})
    if len(fits) < 2 or len(fits) != len(audit["alternatives"]):
        return {}, {**audit, "reason": "cannot_compare_competing_seated_joint_assignments"}
    winner = min(fits, key=lambda fit: max(fit[0]))
    turns, holes, contacts = winner
    margin = min(min(other - seen for seen, other in zip(turns, rival_turns, strict=True))
                 for rival_turns, rival_holes, _ in fits if rival_holes != holes)
    if max(turns) > MAX_JOIN_TURN_DEGREES or margin < MIN_ALTERNATIVE_MARGIN_DEGREES:
        return {}, {**audit, "reason": "crossing_turn_support_is_ambiguous", "minimum_margin_degrees": round(margin, 3)}
    return dict(zip(identities, contacts, strict=True)), {**audit,
        "reason": "stable_joint_incoming_outgoing_stroke_continuity", "minimum_margin_degrees": round(margin, 3),
        "selected_holes": dict(zip(identities, holes, strict=True))}
