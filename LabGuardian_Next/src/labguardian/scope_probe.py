"""Recover a rigid probe's contact from its observed handle and metal point."""

from collections import Counter

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .contact_verifier import observed_frames, readers
from .spatial_jumpers import _world_to_pixels


def _line(points):
    center = points.mean(axis=0)
    _, vectors = np.linalg.eigh((points - center).T @ (points - center))
    return center, vectors[:, -1]


def _measure_barrel(frame, source, pitch, ceiling, chroma):
    left, top, right, bottom = np.rint(source['rect_native']).astype(int)
    region = frame.rgb[top:bottom, left:right]
    neutral = (region.max(axis=2) < ceiling) & (np.ptp(region, axis=2) < chroma)
    labels, count = ndimage.label(neutral)
    if not count:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    if sizes.max() < 7 * pitch ** 2:
        return None
    y, x = np.where(labels == sizes.argmax())
    pixels = np.column_stack((x + left, y + top)).astype(float)
    distance, _ = cKDTree(pixels).query(source['body_points_native'])
    if np.median(distance) >= .60 * pitch:
        return None

    center, direction = _line(pixels)
    for _ in range(2):
        normal = direction[::-1] * [-1., 1.]
        along = (pixels - center) @ direction
        across = (pixels - center) @ normal
        samples = []
        for position in np.arange(along.min() + .9 * pitch, along.max() - .9 * pitch, .6 * pitch):
            slice_pixels = across[np.abs(along - position) < .09 * pitch]
            if len(slice_pixels) < 9:
                continue
            low, high = np.quantile(slice_pixels, [.02, .98])
            if .85 * pitch <= high - low <= 4.5 * pitch:
                samples.append((position, (low + high) / 2, high - low))
        if len(samples) < 8:
            return None
        position, midpoint, width = np.asarray(samples).T
        median_width = np.median(width)
        body = (width >= median_width * .76) & (width <= median_width * 1.36)
        if body.sum() < 6:
            return None
        offsets = np.polyfit(position[body], midpoint[body], 1)
        body &= np.abs(np.polyval(offsets, position) - midpoint) <= .12 * pitch
        if body.sum() < 6 or np.ptp(position[body]) < 5 * pitch:
            return None
        centers = center + position[body, None] * direction + midpoint[body, None] * normal
        center, direction = _line(centers)
    return center, direction, centers


def _fit_axes(sources, frames, planner):
    axes = {}
    for source in sources:
        obs = source.get('observation')
        if obs in axes or obs not in frames or not source.get('rect_native') or not source.get('body_points_native'):
            continue
        frame = frames[obs]
        pitch = planner.pitches[frame.metadata['view_id']]
        for ceiling, chroma in ((154 / 255, 27 / 255), (103 / 255, 32 / 255)):
            fit = _measure_barrel(frame, source, pitch, ceiling, chroma)
            if fit is not None:
                axes[obs] = fit
                break
    return axes


def _world_axis(axes, frames):
    normals = []
    for obs, (center, direction, _) in axes.items():
        camera = frames[obs].view['camera']
        points = np.column_stack((np.stack((center, center + direction)), [1., 1.]))
        rays = np.linalg.solve(camera['K'], points.T).T * [1, -1, -1]
        normal = np.cross(*rays)
        rotation = np.asarray(camera['worldFromCamera']).reshape(4, 4, order='F')[:3, :3]
        normals.append(rotation @ (normal / np.linalg.norm(normal)))
    _, singular, basis = np.linalg.svd(normals, full_matrices=True)
    axis = basis[-1]
    if singular[1] < .08 or abs(axis[1]) < .10:
        return None
    return axis * np.sign(axis[1])


def _unique_aperture(residuals):
    errors = np.sqrt(np.mean(residuals ** 2, axis=0))
    first, second = np.argsort(errors, kind='stable')[:2]
    if residuals[:, first].max() > .25 or errors[second] - errors[first] < .12:
        return None
    return first


def _tip_witness(frame, point, axis, unit, reader):
    # Metal near the board should lead into a darker neutral insulating nose.
    world = point + np.array([.18, 1.75, 2.5, 3.2, 4.0])[:, None] * unit * axis
    pixels = _world_to_pixels(frame.view['camera'], world)
    if not all(frame.contains(xy) for xy in pixels) or np.linalg.norm(pixels[0] - pixels[1]) < 6:
        return None
    pitch = frame.local_pitch(pixels[0])
    ridge = reader.ridge(frame, pixels[0], pixels[1], pitch, flank=.12, count=35)
    silver = (ridge['strength'] > .045) & (ridge['luma'] > .37) & (ridge['chroma'] < .15)
    nose = frame.sample(pixels[2:])
    if (silver.mean() < .30 or silver[:12].mean() < .32 or np.ptp(nose, axis=1).max() > .17
            or np.median(ridge['luma'][silver]) - np.median(nose.mean(axis=1)) < .14):
        return None
    return ridge['points'][silver].round(2).tolist()


def _probe_axes(sources, frames, holes, planner):
    axes = _fit_axes(sources, frames, planner)
    if len(axes) < 2:
        return None, None, None, 'insufficient_handle_views'
    axis = _world_axis(axes, frames)
    if axis is None:
        return None, None, None, 'ambiguous_handle_geometry'
    positions = np.asarray(list(holes.values()))
    errors = []
    for obs, (center, direction, _) in axes.items():
        frame = frames[obs]
        pitch = planner.pitches[frame.metadata['view_id']]
        points = _world_to_pixels(frame.view['camera'], positions)
        errors.append(np.abs((points - center) @ (direction[::-1] * [-1, 1])) / pitch)
    return axes, axis, np.asarray(errors), None


def _forward_handle_centers(axes, frames, point, axis, planner):
    centers = {}
    for obs, (_, direction, midpoints) in axes.items():
        camera = frames[obs].view['camera']
        foot, shaft = _world_to_pixels(camera, np.stack((point, point + axis * 9 * planner.world_pitch)))
        orientation = np.sign((shaft - foot) @ direction)
        projected = (midpoints - foot) @ (orientation * direction)
        if projected.min() <= 0:
            return None
        centers[obs] = midpoints.round(2).tolist()
    return centers


def probe_contact(sources, frames, holes, planner, reader):
    """Require two well-conditioned handle axes, a unique hole and visible metal."""
    axes, axis, residuals, error = _probe_axes(sources, frames, holes, planner)
    if error:
        return {'status': error}
    best = _unique_aperture(residuals)
    if best is None:
        return {'status': 'ambiguous_probe_aperture'}
    hole = list(holes)[best]
    point = holes[hole]
    centers = _forward_handle_centers(axes, frames, point, axis, planner)
    if centers is None:
        return {'status': 'aperture_falls_under_handle'}
    metal = {obs: evidence for obs, frame in frames.items()
             if (evidence := _tip_witness(frame, point, axis, planner.world_pitch, reader))}
    if not metal:
        return {'status': 'probe_tip_unconfirmed', 'candidate': hole}
    return {'status': 'supported', 'hole': hole, 'world_axis': axis.tolist(),
            'handle_centers_native': centers, 'tip_metal_native': metal,
            'axis_error_pitch': dict(zip(axes, residuals[:, best].round(3).tolist(), strict=True))}


def probe_review_proposal(sources, frames, holes, planner, reader, *, assume_board_inserted=False,
                          measure_tip=False):
    """Offer holes along the registered probe axes, optionally requiring visible tip metal."""
    axes, axis, residuals, error = _probe_axes(sources, frames, holes, planner)
    if error:
        return {'status': error}
    error_by_hole = np.sqrt(np.mean(residuals**2, axis=0))
    names = list(holes)
    candidates = []
    for index in np.argsort(error_by_hole, kind='stable')[:8]:
        # An imperfect handle fit can constrain a crop without uniquely locating the hole.
        fit = residuals[:, index]
        if np.count_nonzero(fit <= .32) < 2 or fit.max() > .55:
            continue
        hole = names[index]
        point = np.asarray(holes[hole])
        if _forward_handle_centers(axes, frames, point, axis, planner) is None:
            continue
        evidence = {} if assume_board_inserted and not measure_tip else {
            obs: metal for obs, frame in frames.items()
            if (metal := _tip_witness(frame, point, axis, planner.world_pitch, reader))}
        if evidence or assume_board_inserted:
            path = point + np.linspace(4., 0., 31)[:, None] * planner.world_pitch * axis
            candidate = {'hole': hole, 'points': evidence, 'world_path': path.round(3).tolist()}
            if assume_board_inserted:
                candidate['path_observations'] = [obs for obs, error in zip(axes, fit, strict=True) if error <= .32]
            if measure_tip:
                candidate.update(unique_axis=bool(index == _unique_aperture(residuals)),
                                 residual_pitches={obs: round(float(err), 3) for obs, err in zip(axes, fit)})
            candidates.append(candidate)
    if assume_board_inserted:
        status = 'probe_axis_projected' if candidates else 'probe_aperture_unresolved'
    else:
        status = 'metal_tip_proposed' if candidates else 'no_visible_tip_proposal'
    return {'status': status, 'pair': candidates}


def verify_scope_probes(state, deliveries, planner, *, propose_only=False):
    targets = [obj for obj in state.current['instances']
               if obj['category'] == 'scope_probe' and len(obj['pins']) == 1
               and obj['pins'][0]['connection_state'] in ('unknown', 'board_contact')]
    if not targets:
        return {}
    modules, _ = readers()
    reader = modules['trace_evidence']
    frames = observed_frames(state.images, deliveries, reader.Frame)
    holes = {row['hole_id']: [row['center'][axis] for axis in 'xyz'] for row in state.images.holes}
    receipts = {obj['id']: probe_contact([row for row in state.sources if row['object'] == obj['id']],
                                        frames, holes, planner, reader) for obj in targets}
    claims = Counter(row['hole'] for row in receipts.values() if row['status'] == 'supported')
    for obj in targets:
        ident, pin = obj['id'], obj['pins'][0]
        receipt = receipts[ident]
        if receipt['status'] != 'supported':
            continue
        hole = receipt['hole']
        if pin.get('hole') and pin['hole'] != hole:
            receipt['status'] = 'conflicts_with_recorded_probe'
            continue
        occupied = {end.get('hole') for other in state.current['instances'] if other['id'] != ident
                    for end in other['pins']}
        if claims[hole] != 1 or hole in occupied:
            receipt['status'] = 'probe_aperture_conflict'
            continue
        if propose_only:
            receipt.update(status='proposed', candidate_holes=[hole])
            continue
        if not pin.get('hole'):
            revisions = state.revise([{'op': 'set_contact', 'object_id': ident, 'label': pin['label'],
                                       'position': {'type': 'hole', 'hole_id': hole}}], require_atomic=True)
            receipt['revisions'] = revisions
            if len(revisions) != 1 or revisions[0]['status'] != 'applied':
                receipt['status'] = 'withheld'
                continue
        receipt['status'] = 'reconfirmed' if pin.get('hole') else 'applied'
        state.verified_contacts.setdefault(ident, {})[pin['label']] = hole
    return receipts
