"""Read a ceramic disk's visible leads in the overhead image and confirm their seats."""

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from .contact_verifier import paired_mouth_observation


def _amber_body(frame, center, pitch, *, edge_on):
    low = np.maximum(0, np.floor(center - 1.3 * pitch)).astype(int)
    high = np.minimum(frame.rgb.shape[1::-1], np.ceil(center + 1.3 * pitch)).astype(int)
    if np.any(high <= low):
        return None
    x, y = low
    right, bottom = high
    rgb = np.rint(frame.rgb[y:bottom, x:right] * 255).astype(np.uint8)
    hue, saturation, value = np.moveaxis(np.asarray(Image.fromarray(rgb).convert('HSV')), -1, 0)
    labels, _ = label((hue >= 14) & (hue <= 32) & (saturation >= 85) & (value >= 85))
    candidates = []
    for ident, (rows, cols) in enumerate(find_objects(labels), 1):
        yy, xx = np.nonzero(labels[rows, cols] == ident)
        count = len(xx)
        extent = np.asarray([cols.stop - cols.start, rows.stop - rows.start]) / pitch
        low_area, high_area = (.16, .75) if edge_on else (.48, 2.85)
        if not low_area * pitch ** 2 <= count <= high_area * pitch ** 2:
            continue
        if edge_on and not (.75 <= max(extent) <= 1.9 and min(extent) <= .55):
            continue
        if not edge_on and not (.58 <= min(extent) <= max(extent) <= 2.25):
            continue
        pixels = np.column_stack((xx + cols.start + x, yy + rows.start + y))
        if np.linalg.norm(pixels.mean(axis=0) - center) <= .42 * pitch:
            candidates.append(pixels)
    return candidates[0] if len(candidates) == 1 else None


def _shaft_witness(top, root, mouth, pitch, reader):
    length = float(np.linalg.norm(mouth - root))
    if length < .45 * pitch:
        return None
    sampled = reader.ridge(top, root, mouth, pitch, flank=.11, count=max(25, round(length)))
    metal = ((sampled['strength'] >= .032) & (sampled['chroma'] <= .14)
             & (sampled['luma'] >= .42) & (sampled['luma'] <= .96))
    n = len(metal)
    if np.mean(metal[:round(.40 * n)]) < .45 or np.mean(metal[-round(.32 * n):]) < .75:
        return None
    inside = np.flatnonzero(metal)
    direction = (mouth - root) / length
    normal = np.array([-direction[1], direction[0]])
    shaft = np.linspace(root, mouth, n)
    obstructions = []
    for left, right in zip(inside, inside[1:]):
        count = right - left - 1
        if not count or count * length / n <= .12 * pitch:
            continue
        if count * length / n > .60 * pitch:
            return None
        gap = shaft[left + 1:right]
        stripes = gap[None, :, :] + np.linspace(-.10, .10, 5)[:, None, None] * pitch * normal
        color = np.ptp(top.sample(stripes.reshape(-1, 2)), axis=1).reshape(stripes.shape[:2]) >= .21
        best = int(np.argmax(color.mean(axis=1)))
        if float(color[best].mean()) < .70:
            return None
        obstructions.append(stripes[best].round(2).tolist())
    return {'root_native': root.tolist(), 'mouth_native': mouth.tolist(),
            'observed_shaft_native': sampled['points'][metal].round(2).tolist(),
            'observed_occlusion_native': obstructions,
            'support_fraction': round(float(np.mean(metal)), 3)}


def _side_shaft(top, sides, bodies, reader, root, mouth, plane, body_height):
    """Confirm the visible initial piece of the same shaft in an oblique view."""
    candidates = []
    for frame in sides:
        def locate(point, proportion):
            world = reader.ray_at_height(top, point, plane + proportion * body_height)
            return reader.projected(frame.view['camera'], world)

        for start_height in (.95, 1.05):
            start = locate(root, start_height)
            for fraction, end_height in ((.42, .75), (.64, .55)):
                end = locate(root + fraction * (mouth - root), end_height)
                if not (frame.contains(start) and frame.contains(end)):
                    continue
                pitch = frame.local_pitch(end)
                if (min(np.linalg.norm(bodies[frame.observation] - start, axis=1)) > .22 * pitch
                        or np.linalg.norm(start - end) < .60 * pitch):
                    continue
                ridge = reader.ridge(frame, start, end, pitch, flank=.14, count=19)
                observed = ((ridge['strength'] >= .041) & (ridge['luma'] >= .39)
                            & (ridge['luma'] <= .92) & (ridge['chroma'] <= .14))
                if np.mean(observed) >= .70 and np.count_nonzero(observed[:6]) >= 4:
                    candidates.append((float(np.mean(observed)), frame, ridge['points'][observed].round(2).tolist()))
    if not candidates:
        return None
    support, frame, points = max(candidates, key=lambda item: (item[0], len(item[2])))
    return {'observation': frame.observation, 'points_native': points, 'support_fraction': round(support, 3)}


def disc_contact_proof(obj, sources, frames, planner, images, kernels, *, occluders=None):
    """Require a visible disk, both own shafts, and independent aperture evidence for both leads."""
    notes = str(obj.get('visual_notes', '')).lower()
    params = obj.get('params') or {}
    if (obj['category'] != 'capacitor' or 'disc' not in notes or obj.get('polarized') or params.get('polarized')
            or {pin['label'] for pin in obj['pins']} != {'p1', 'p2'}
            or any(pin.get('external') or pin.get('connection_state') == 'open' for pin in obj['pins'])):
        return None
    pins = {pin['label']: pin for pin in obj['pins']}
    retained = {role: pin['hole'] for role, pin in pins.items() if pin.get('hole')}
    if len(retained) == 2:
        return None
    sides = [frame for frame in frames.values() if kernels['wire_join'].board_tilt(frame) <= .95]
    top = next((frame for frame in frames.values() if frame.metadata['view_id'] == planner.top), None)
    if top is None or len(sides) != 2:
        return None
    reader = kernels['trace_evidence']
    centers, bodies = {}, {}
    for frame in sides:
        view = frame.metadata['view_id']
        supplied = [part['body_points_native'][0] for part in sources if part['view_id'] == view and part.get('body_points_native')]
        if not supplied or any(np.linalg.norm(np.asarray(point) - supplied[0]) > .30 * planner.pitches[view]
                               for point in supplied):
            return None
        body = _amber_body(frame, np.median(supplied, axis=0), planner.pitches[view], edge_on=False)
        if body is None:
            return None
        bodies[frame.observation] = body
        centers[frame.observation] = body.mean(axis=0)
    a, b = sides
    world = kernels['wire_join'].intersect_rays(a, b, centers[a.observation], centers[b.observation])
    holes = {row['hole_id']: np.asarray([row['center'][key] for key in 'xyz']) for row in images.holes}
    plane = float(np.median([point[1] for point in holes.values()]))
    if not .35 * planner.world_pitch <= world[1] - plane <= 3.2 * planner.world_pitch or any(
            np.linalg.norm(reader.projected(frame.view['camera'], world) - centers[frame.observation])
            > .18 * planner.pitches[frame.metadata['view_id']] for frame in sides):
        return None
    predicted_top = reader.projected(top.view['camera'], world)
    pitch = planner.pitches[planner.top]
    body = _amber_body(top, predicted_top, pitch, edge_on=True)
    if body is None:
        return None
    center = body.mean(axis=0)
    _, _, axes = np.linalg.svd(body - center, full_matrices=False)
    along, across = axes
    if np.ptp((body - center) @ along) < 2 * np.ptp((body - center) @ across):
        return None
    sides_found = {sign: [] for sign in (-1, 1)}
    for hole, mouth in top.holes.items():
        relative = mouth - center
        axial = float(relative @ along)
        if abs(relative @ across) > .42 * pitch or not .72 * pitch <= abs(axial) <= 2.70 * pitch:
            continue
        sign = 1 if axial > 0 else -1
        extent = float(np.max((body - center) @ (sign * along)))
        root = center + sign * along * max(0., extent - .04 * pitch) + .50 * across * (relative @ across)
        if min(np.linalg.norm(body - root, axis=1)) > .15 * pitch:
            continue
        if any(hole not in frame.holes for frame in sides):
            continue
        shaft = _shaft_witness(top, root, mouth, pitch, reader)
        if shaft is None:
            continue
        companion = _side_shaft(top, sides, bodies, reader, root, mouth, plane, world[1] - plane)
        if companion is None:
            continue
        metal = paired_mouth_observation(hole, [top, *sides], holes, plane, images, kernels['find_wires'],
                                        required_camera=top.observation, blocked_regions=occluders)
        if metal is None:
            single, _ = kernels['find_wires'].metal_seat(top, mouth, holes, images)
            if not single or single['localized_hole'] != hole:
                continue
            x, y = single['native_endpoint']
            if any(left <= x <= right and upper <= y <= lower for left, upper, right, lower in
                   (occluders or {}).get(top.observation, ())):
                continue
            metal = {'hole': hole, 'points': {top.observation: single['native_endpoint']}}
        if metal:
            sides_found[sign].append({**metal, 'overhead_shaft': shaft, 'oblique_shaft': companion})
    if any(len(found) != 1 for found in sides_found.values()):
        return None
    seats = {found[0]['hole']: found[0] for found in sides_found.values()}
    if len(seats) != 2 or not set(retained.values()) <= seats.keys():
        return None
    contacts = {role: seats[hole] for role, hole in retained.items()}
    contacts.update(zip(sorted(pins.keys() - retained.keys()), (seats[key] for key in sorted(seats.keys() - set(retained.values()))),
                        strict=True))
    return {'overhead_body_native': center.tolist(), 'oblique_body_native': {obs: pos.tolist() for obs, pos in centers.items()},
            'lead_contacts': contacts}
