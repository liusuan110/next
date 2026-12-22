"""Geometry proposals on delivered originals, before the contact inventory is frozen."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .chip_pose import templates, package_projection, fit_body_footprint
from .dip8_notch import detect_marked_end
from .electrical import CATALOG
from .provisional_opening import unknown_pin


def add_body(inventory, category, marks, available, description):
    """Create a new identity with no electrical claims. Registration supplies the witnesses."""
    number = 1
    while True:
        owner = f'Geo{category.title()}{number}'
        if owner not in inventory.instances and owner not in inventory.aliases and owner not in inventory.given:
            break
        number += 1
    obj = dict(id=owner, category=category, description=description,
               pins=[unknown_pin(pin) for pin in CATALOG[category]])
    if category == 'ic':
        obj['package'] = 'DIP8'
    view = next(iter(marks))
    inventory.anchors[owner] = inventory._region(dict(
        image_id=available[view], box=marks[view][0], box_space='native'))
    inventory.instances[owner] = obj
    inventory.physical_inventory.append(dict(action='discover', owner=owner, category=category))
    return owner


def _dark(rgb):
    return (rgb.mean(2) < .55) & (np.ptp(rgb, axis=2) < .14)


def discover_dip8(inventory, tools, frames, objects, register):
    """Search central-slot footprints independent of the reported chip or pin positions."""
    images = tools.images
    if set(frames) != set(images.views) or len(frames) < 2:
        return
    centers = {h['hole_id']: h['center'] for h in images.holes}
    sites = sorted({tuple(sorted(m.values())) for m in templates(images.holes)})
    if not sites:
        return
    # Restrict color calculations to the central slot where a template projects.
    options = []
    for footprint in sites:
        boxes, densities = {}, {}
        for v, frame in frames.items():
            projection = package_projection(footprint, centers, images.views[v]['camera'])
            if projection is None:
                continue
            x, y, r, b = box = np.rint(projection['bbox_native']).astype(int).tolist()
            if 0 <= x < r <= frame.rgb.shape[1] and 0 <= y < b <= frame.rgb.shape[0]:
                boxes[v] = box
                rgb = frame.rgb[y:b, x:r]
                densities[v] = float(_dark(rgb).mean())
        if len(boxes) == len(frames):
            options.append((float(np.mean(list(densities.values()))), footprint, boxes, densities))
    if not options:
        return
    options.sort(reverse=True)
    best, footprint, boxes, densities = options[0]
    margin = best - (options[1][0] if len(options) > 1 else 0)
    if best < .6 or margin < .07 or sum(d > .6 for d in densities.values()) < 2:
        return
    # A dark rectangle alone is insufficient. Demand a consistent notch in distinct cameras.
    _, notch = detect_marked_end(images, inventory.originals, footprint, centers, boxes)
    if not notch['board_end']:
        return
    chips = [o['id'] for o in objects if o['category'] == 'ic']
    if len(chips) > 1 or (not chips and any(o['category'] == 'ic' for o in inventory.instances.values())):
        return
    marks = {}
    for v, (x, y, r, b) in boxes.items():
        if densities[v] < .6:
            continue
        yy, xx = np.nonzero(_dark(frames[v].rgb[y:b, x:r]))
        pixels = np.column_stack((xx+x, yy+y))
        targets = [[x + t*(r-x), (y+b)/2] for t in (.4, .6)]
        distance, indices = cKDTree(pixels).query(targets)
        if max(distance) <= .1*(r-x) and np.linalg.norm(np.diff(pixels[indices], axis=0)) >= 2:
            marks[v] = boxes[v], pixels[indices]
    if len(marks) < 2:
        return
    evidence = dict(density=densities, margin=margin, marked_end=notch['board_end'])
    if chips:
        owner = chips[0]
        observed = {inventory.frames[r['image_id']]['view_id']: r['rect_native']
                    for k, r in inventory.observed() if k == owner}
        fit, _ = fit_body_footprint(sites, centers, images.views, observed)
        if fit == footprint and sum(k == owner for k, _ in inventory.surfaces) >= 2:
            return  # Keep an independently confirmed, already well localized opening intact.
    else:
        owner = add_body(inventory, 'ic', marks, tools._available_originals(), 'DIP8 marked package')
    register(owner, marks, 'dip8_silhouette_and_notch', evidence)


def disc_seeds(hsv, pitch):
    """Seed a calibrated disc search without needing an opening point."""
    h, s, v = np.moveaxis(hsv, -1, 0)
    labels, _ = ndimage.label((h >= 14) & (h <= 32) & (s >= 85) & (v >= 85))
    for index, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
        extents = np.array([xs.stop-xs.start, ys.stop-ys.start]) / pitch
        if .75 <= max(extents) <= 1.9 and min(extents) <= .55:
            yy, xx = np.nonzero(labels[ys, xs] == index)
            if .16 <= len(xx) / pitch**2 <= .75:
                yield np.array([xx.mean()+xs.start, yy.mean()+ys.start])


def center_votes(rows, centers, planner):
    """Bounded region evidence when the opening lacks a surface mark."""
    errors = {}
    for row in rows:
        v = row['view_id']
        if v not in centers:
            continue
        x, y, r, b = row['rect_native']
        pitch = planner.pitches[v]
        if max(r-x, b-y) > 4.5*pitch:
            continue
        err = float(np.linalg.norm(centers[v]-np.array([(x+r)/2, (y+b)/2])) / pitch)
        errors[v] = min(err, errors.get(v, np.inf))
    return {v: e for v, e in errors.items() if e <= 1.95}


def register_probe(owner, sources, observed, images, planner, register):
    if len({s['view_id'] for s in sources if s.get('body_points_native')}) >= 2:
        return
    fit = probe_barrel(sources, observed, images, planner)
    if fit:
        _, marks = fit
        register(owner, marks, 'probe_barrel_axis', dict(views=sorted(marks)))


def probe_barrel(sources, observed, images, planner):
    """Recover an under-observed probe by fitting its barrel across cameras.

    Require the overhead component to intersect the reported handle. The axis
    must point toward one common aperture. Do not assign an electrical contact.
    """
    from .scope_probe import _probe_axes, _unique_aperture, _forward_handle_centers

    top = planner.top
    anchors = [s['rect_native'] for s in sources if s['view_id'] == top]
    if not anchors:
        return
    candidates = []
    for image, frame in observed.items():
        view = frame.metadata['view_id']
        pitch = planner.pitches[view]
        high = frame.rgb.max(2)
        spread = np.ptp(frame.rgb, axis=2)
        for level, chroma in ((154, 27), (103, 32)):
            labels, _ = ndimage.label((high < level/255) & (spread < chroma/255))
            sizes = np.bincount(labels.ravel())
            for i, (ys, xs) in enumerate(ndimage.find_objects(labels), 1):
                if not 7*pitch**2 <= sizes[i] <= .15*labels.size:
                    continue
                if max(xs.stop-xs.start, ys.stop-ys.start) < 5*pitch:
                    continue
                yy, xx = np.nonzero(labels[ys, xs] == i)
                pixels = np.column_stack((xx+xs.start, yy+ys.start))
                if view == top and not any(
                        np.mean(((pixels >= box[:2]) & (pixels < box[2:])).all(1)) > .55 for box in anchors):
                    continue
                box = [max(0, xs.start-2), max(0, ys.start-2),
                       min(labels.shape[1], xs.stop+2), min(labels.shape[0], ys.stop+2)]
                tree = cKDTree(pixels)
                center = tree.data[tree.query(pixels.mean(0))[1]]
                source = dict(observation=image, rect_native=box, body_points_native=[center.tolist()])
                candidates.append((view, source, tree))
    holes = {h['hole_id']: np.array([h['center'][axis] for axis in 'xyz']) for h in images.holes}
    if len(holes) < 2:
        return
    solutions = {}
    for a, first, left in candidates:
        if a != top:
            continue
        for b, second, right in candidates:
            if b == top:
                continue
            axes, axis, residuals, error = _probe_axes([first, second], observed, holes, planner)
            if error:
                continue
            best = _unique_aperture(residuals)
            if best is None or not _forward_handle_centers(axes, observed, list(holes.values())[best], axis, planner):
                continue
            marks = {}
            for view, source, tree in [(a, first, left), (b, second, right)]:
                mid, direction, _ = axes[source['observation']]
                pitch = planner.pitches[view]
                targets = mid + np.array([[-.5], [.5]]) * pitch * direction
                distances, nearest = tree.query(targets)
                if max(distances) < .2*pitch:
                    marks[view] = source['rect_native'], tree.data[nearest]
            if len(marks) == 2:
                solutions.setdefault(best, {}).update(marks)
    if len(solutions) == 1:
        (index, marks), = solutions.items()
        return list(holes)[index], marks
