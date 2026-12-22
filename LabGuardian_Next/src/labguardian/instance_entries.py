"""Show the path from a public lead entry to the nearby registered wires."""

from math import ceil, floor, hypot

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .files import sha256


WIRE_COLORS = ('#01e0db', '#db87ff', '#d8f67b', '#6cb3ff')


def visible_entry_path(rgb, anchor, body_points):
    """Check that an unbroken narrow strip of insulation reaches both body points."""
    anchor = np.asarray(anchor, dtype=float)
    points = np.asarray(body_points, dtype=float)
    offsets = points - anchor
    lengths = np.linalg.norm(offsets, axis=1)
    length = lengths.max()
    if lengths.min() < 18 or np.linalg.norm(points[0] - points[1]) < 4:
        return None
    tangent = offsets[lengths.argmax()] / length
    normal = np.array([-tangent[1], tangent[0]])
    samples = np.arange(-14, 15)
    axis = np.linspace(0, length, ceil(length) + 1)
    pixels = np.rint(anchor + axis[:, None, None] * tangent + samples[None, :, None] * normal).astype(int)
    cols, rows = np.moveaxis(pixels, -1, 0)
    height, width = rgb.shape[:2]
    if (rows < 0).any() or (cols < 0).any() or (rows >= height).any() or (cols >= width).any():
        return None

    stripes = rgb[rows, cols].astype(float)
    seed = stripes[0, len(samples) // 2]
    mask = (np.abs(stripes - seed).max(axis=-1) <= 22)
    paths, widths, previous = [], [], (0, 0)
    for row, line in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.r_[False, line, False]))
        runs = [(samples[start], samples[stop - 1]) for start, stop in zip(edges[::2], edges[1::2])
                if stop - start >= 2]
        nearby = [(start, stop) for start, stop in runs
                  if start <= previous[1] and stop >= previous[0]]
        if len(nearby) != 1:
            return None
        start, stop = nearby[0]
        span = stop - start + 1
        if row == 0:
            if not (start <= 0 <= stop and 3 <= span <= 12):
                return None
            entry_width = span
        middle = (start + stop) / 2
        if (start == samples[0] or stop == samples[-1] or abs(middle) > entry_width
                or not max(2, entry_width // 2) <= span <= min(14, ceil(1.55 * entry_width) + 1)):
            return None
        paths.append(middle)
        widths.append(span)
        previous = start, stop

    for along, lateral in zip(offsets @ tangent, offsets @ normal, strict=True):
        index = round(along / length * (len(axis) - 1))
        if not 0 <= index < len(axis) or abs(paths[index] - lateral) > widths[index] / 2:
            return None
    centers = anchor + axis[:, None] * tangent + np.asarray(paths)[:, None] * normal
    path_indices = np.linspace(0, len(axis) - 1, min(24, len(axis))).round().astype(int)
    return {'entry_native': anchor.tolist(), 'body_points_native': points.tolist(),
            'path_native': centers[path_indices].round(2).tolist(),
            'length_px': round(float(length), 2), 'section_width_px': [int(min(widths)), int(max(widths))]}


def entry_path_proposals(images, originals, choices, surfaces, wire_ids):
    """Check delivered entry options against model-marked insulation in that camera."""
    observations = {delivery.frame['view_id']: delivery.frame['observation'] for delivery in originals}
    photos, paths = {}, []
    for entry in images.known.get('external_identity_evidence', []):
        lead, view, terminal = entry['object_id'], entry['view_id'], entry['external']
        image = observations.get(view)
        allowed = {wire for row in choices.get(lead, []) if row['image_id'] == image and row['external'] == terminal
                   for wire in row['wire_ids']}
        for wire in sorted(allowed & wire_ids):
            if (mark := surfaces.get((wire, image))) is None:
                continue
            if view not in photos:
                with Image.open(images.sources[view][0]) as raw:
                    photos[view] = np.asarray(raw.convert('RGB'))
            if proof := visible_entry_path(photos[view], entry['anchor_native'], mark['body_points_native']):
                paths.append({'object_id': lead, 'wire_id': wire, 'image_id': image, 'view_id': view,
                              'external': terminal, **proof})
    return paths


def _distance(point, rect):
    x, y = point
    left, top, right, bottom = rect
    return hypot(max(left - x, x - right, 0), max(top - y, y - bottom, 0))


def _entry_crop(point, size):
    x, y = point
    width, height = size
    horizontal = min(x, width - x) <= min(y, height - y)
    dx, dy = (width * .34, height * .14) if horizontal else (width * .14, height * .34)
    return max(0, floor(x - dx)), max(0, floor(y - dy)), min(width, ceil(x + dx)), min(height, ceil(y + dy))


def _overlaps(a, b):
    return a[0] < b[2] and a[1] < b[3] and b[0] < a[2] and b[1] < a[3]


def _draw_entry(rgb, entry, nearby, crop):
    left, top, right, bottom = crop
    area = rgb.crop(crop)
    draw = ImageDraw.Draw(area)
    x, y = (entry['anchor_native'][0] - left, entry['anchor_native'][1] - top)
    draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline='#fa9329', width=2)
    for (_, (x0, y0, x1, y1)), color in zip(nearby, WIRE_COLORS):
        a, b, c, d = max(left, x0) - left, max(top, y0) - top, min(right, x1) - left, min(bottom, y1) - top
        arm = min(9, (c - a) / 3, (d - b) / 3)
        for u, du in ((a, arm), (c, -arm)):
            for v, dv in ((b, arm), (d, -arm)):
                draw.line([(u + du, v), (u, v), (u, v + dv)], fill=color, width=2)
    return area


def entry_sheet(images, originals, observed, leads):
    """Return visual choices in the camera that actually supplies each public entry."""
    names_by_view = {delivery.frame['view_id']: delivery.frame['observation'] for delivery in originals}
    records, panels, choices = [], [], {}
    for entry in images.known.get('external_identity_evidence', []):
        ident, view = entry['object_id'], entry['view_id']
        if ident not in leads or entry['external'] != leads[ident] or view not in names_by_view:
            continue
        image = names_by_view[view]
        with Image.open(images.sources[view][0]) as raw:
            rgb = raw.convert('RGB')
        point = entry['anchor_native']
        crop = _entry_crop(point, rgb.size)
        nearby = [(key, rect) for key, rect in observed.get(image, {}).items() if _overlaps(rect, crop)]
        nearby.sort(key=lambda item: (_distance(point, item[1]), item[0]))
        nearby = nearby[:len(WIRE_COLORS)]
        if not nearby:
            continue
        choices.setdefault(ident, []).append({'image_id': image, 'external': entry['external'],
                                              'wire_ids': [key for key, _ in nearby]})
        title = f'{ident}  {entry["external"]}  {image}     Orange circle: public entry'
        panels.append((title, [key for key, _ in nearby], _draw_entry(rgb, entry, nearby, crop)))

    if panels:
        font = ImageFont.load_default(size=18)
        paths = range(0, len(panels), 4)
        for index, start in enumerate(paths, 1):
            page = panels[start:start + 4]
            width = max(max(tile.width, ceil(font.getlength(title))) for title, _, tile in page)
            sheet = Image.new('RGB', (width + 16, sum(tile.height + 60 for _, _, tile in page)), '#17262d')
            draw, top = ImageDraw.Draw(sheet), 0
            for title, labels, tile in page:
                draw.text((8, top + 5), title, font=font, fill='white')
                label_x = 8
                for key, color in zip(labels, WIRE_COLORS):
                    draw.text((label_x, top + 29), key, font=font, fill=color)
                    label_x += ceil(font.getlength(key)) + 22
                sheet.paste(tile, (8, top + 53))
                top += tile.height + 60
            path = originals[0].path.with_name(f'instance_entries_{index:02d}.png')
            sheet.save(path)
            records.append({'image': path.name, 'sha256': sha256(path)})
    return records, choices
