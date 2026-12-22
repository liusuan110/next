"""Generate view-local body marks from public RGB and the projected hole grid."""

from itertools import product
from math import cos, pi, sin

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from .files import sha256


def _board_band(shape, holes, pitch):
    # The hole hull defines a conservative board band, including the nearby rail margins.
    hull = ConvexHull(holes)
    y, x = np.ogrid[:shape[0], :shape[1]]
    band = np.ones(shape, dtype=bool)
    for a, b, c in hull.equations:
        band &= a * x + b * y + c <= 1.7 * pitch
    return band


def _hole_pixels(shape, holes, radius):
    height, width = shape
    seed = np.zeros(shape, dtype=bool)
    xy = np.rint(holes).astype(int)
    xy = xy[(xy[:, 0] < width) & (xy[:, 1] < height)]
    seed[xy[:, 1], xy[:, 0]] = True
    return ndimage.distance_transform_edt(~seed) <= radius


def _foreground(rgb, holes, pitch):
    # Suppress the repeating dark hole apertures and long printed stripes before
    # grouping high-contrast pixels. Colour channels are shared by every object.
    high = rgb.max(axis=2).astype(np.int16)
    chroma = high - rgb.min(axis=2)
    geometric_band = _board_band(high.shape, holes, pitch)
    pale = (rgb.min(axis=2) >= 155) & (chroma <= 34)
    pale_share = ndimage.uniform_filter1d(pale.astype(np.float32), size=141, axis=1)
    board_rows = pale_share >= .34
    has_board = board_rows.any(axis=0)
    first = np.argmax(board_rows, axis=0)
    last = board_rows.shape[0] - np.argmax(board_rows[::-1], axis=0)
    rows = np.arange(high.shape[0])[:, None]
    board = geometric_band & (~has_board | ((rows >= first) & (rows < last)))
    coloured = (chroma >= 22) & (chroma >= .13 * high) & ((high >= 149) | (chroma >= 38))
    dark = (high < 108) & ~coloured
    joined_stripes = ndimage.binary_closing(coloured & board, structure=np.ones((1, 41), bool), border_value=1)
    printed = ndimage.binary_opening(joined_stripes, structure=np.ones((1, rgb.shape[1] // 8), bool))
    printed = ndimage.binary_dilation(printed, iterations=2)
    grid = cKDTree(holes)
    labels, _ = ndimage.label(dark & board, structure=np.ones((3, 3), bool))
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        y, x = box
        if max(y.stop - y.start, x.stop - x.start) > 1.35 * pitch:
            continue
        blob = labels[box] == index
        nearest = grid.query([(x.start + x.stop - 1) / 2, (y.start + y.stop - 1) / 2])[0]
        if nearest < .7 * pitch and blob.sum() < .57 * pitch**2:
            dark[box] &= ~blob
    # Outside the board, require either a strong local dark contrast or very
    # dark neutral pixels. This suppresses broad textured background regions.
    size = round(4 * pitch) | 1
    outside_share = ndimage.uniform_filter((~board).astype(np.float32), size=size)
    outside_sum = ndimage.uniform_filter((high * ~board).astype(np.float32), size=size)
    local = outside_sum / np.maximum(outside_share, .01)
    outside = ~board & (high < 115) & (chroma <= 20) & ((local - high >= 23) | (high < 62))
    return board & coloured & ~printed, (board & dark) | outside


def _components(mask):
    labels, _ = ndimage.label(mask, structure=np.ones((3, 3), bool))
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        yield box, labels[box] == index


def _split(box, pixels, span):
    y, x = box
    height, width = pixels.shape
    if max(height, width) <= 1.5 * span:
        yield box, pixels
        return
    rows = np.linspace(0, height, max(1, round(height / span)) + 1).round().astype(int)
    cols = np.linspace(0, width, max(1, round(width / span)) + 1).round().astype(int)
    for (top, bottom), (left, right) in product(zip(rows, rows[1:]), zip(cols, cols[1:])):
        for (dy, dx), piece in _components(pixels[top:bottom, left:right]):
            yield (slice(y.start + top + dy.start, y.start + top + dy.stop),
                   slice(x.start + left + dx.start, x.start + left + dx.stop)), piece


def _depth(mask):
    # Pad the crop so that its edges cannot become artificial interior maxima.
    return ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]


def _surface_points(mask, x, y):
    depth = _depth(mask)
    peak = float(depth.max())
    if peak < 1.4:
        return None
    interior = np.argwhere(depth >= max(1.4, min(3, peak * .6)))
    if len(interior) < 2:
        return None
    strengths = depth[tuple(interior.T)]
    # Two separated points in the mask interior. Break ties towards the region centre.
    center_distance = np.linalg.norm(interior - np.median(interior, axis=0), axis=1)
    first = interior[np.argmax(strengths - .025 * center_distance)]
    distances = np.linalg.norm(interior - first, axis=1)
    viable = distances >= 6
    if not viable.any():
        # Short objects still need two distinct visible surface points.
        viable = distances >= 2
    if not viable.any():
        return None
    second = interior[viable][np.argmax(strengths[viable] - .12 * np.abs(distances[viable] - 9))]
    return [[int(px) + x, int(py) + y] for py, px in (first, second)]


def _regions(mask, pitch):
    # Connect small gaps in a region without using the interpolated pixels as witnesses.
    grouped = ndimage.binary_closing(np.pad(mask, 2), iterations=2)[2:-2, 2:-2]
    for box, blob in _components(grouped):
        if blob.sum() < 17:
            continue
        picked = []
        for (y, x), piece in _split(box, blob, max(48, 2.8 * pitch)):
            core = mask[y, x] & piece
            if core.sum() < 17:
                continue
            rect = list(map(int, (x.start, y.start, x.stop, y.stop)))
            if points := _surface_points(core, rect[0], rect[1]):
                picked.extend(points)
                yield {'rect_native': rect, 'body_points_native': points}
        if min(blob.shape) < 16 or not picked:
            continue
        # Connected regions may contain several thick interiors linked by thin
        # foreground. Keep an extra mark for each independently visible core.
        y0, x0 = box[0].start, box[1].start
        interior = _depth(mask[box] & blob)
        for (y, x), piece in _components(interior >= max(3.6, .42 * interior.max())):
            if piece.sum() < 17 or any(x.start - 2 <= px - x0 < x.stop + 2 and y.start - 2 <= py - y0 < y.stop + 2
                                      for px, py in picked):
                continue
            rect = [x0 + x.start, y0 + y.start, x0 + x.stop, y0 + y.stop]
            if points := _surface_points(piece, rect[0], rect[1]):
                yield {'rect_native': rect, 'body_points_native': points}


def foreground_regions(rgb, projected, *, include_core=False):
    """Return visible regions plus an annotation protection mask, in native pixels."""
    holes = np.asarray([row['xy'] for row in projected])
    pitch = float(np.clip(np.median(cKDTree(holes).query(holes, k=2)[0][:, 1]), 10, 35))
    coloured, dark = _foreground(rgb, holes, pitch)
    marks = [*_regions(coloured, pitch), *_regions(dark, pitch)]
    marks.sort(key=lambda mark: (mark['rect_native'][1] // 25, mark['rect_native'][0], mark['rect_native'][1]))

    luminance = rgb.astype(np.int16).mean(axis=2)
    detail = ndimage.maximum_filter(luminance, size=3) - ndimage.minimum_filter(luminance, size=3) > 27
    protected = ndimage.binary_dilation(coloured | dark | detail, iterations=1)
    protected |= _hole_pixels(dark.shape, holes, max(5, .32 * pitch))
    if include_core:
        return marks, protected, (coloured, dark)
    return marks, protected


def _badge_location(occupied, x, y, width, height):
    rows, cols = occupied.shape
    for radius in (19, 28, 40, 55, 72, 94, 120, 150, 185):
        for direction in range(16):
            angle = direction * pi / 8
            left = int(round(x + radius * cos(angle) - width / 2))
            top = int(round(y + radius * sin(angle) - height / 2))
            right, bottom = left + width, top + height
            if (1 <= left < right < cols - 1 and 1 <= top < bottom < rows - 1
                    and not occupied[top - 1:bottom + 2, left - 1:right + 2].any()):
                return left, top, right, bottom
    return None


def opening_marks(delivery, record, projected):
    """Label the marked copy while preserving the original content hash and ruler metadata."""
    path = delivery.path.with_name(record.get('marked_image', delivery.path.name))
    left, top, right, bottom = delivery.frame['content_rect_display']
    with Image.open(path) as original:
        display = original.convert('RGB')
    content = display.crop((left, top, right, bottom))
    marks, protected = foreground_regions(np.asarray(content), projected)
    occupied = protected.copy()
    lines = Image.new('L', content.size)
    line_draw = ImageDraw.Draw(lines)
    badges = []
    font = ImageFont.load_default(size=10)
    visible = {}
    for mark in marks:
        ident = f'M{len(visible) + 1}'
        text = f'[{ident}]'
        width = int(font.getlength(text)) + 6
        x, y = mark['body_points_native'][0]
        box = _badge_location(occupied, x, y, width, 13)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        occupied[y0:y1 + 1, x0:x1 + 1] = True
        line_draw.line([(x, y), ((x0 + x1) // 2, (y0 + y1) // 2)], fill=255)
        badges.append((box, text))
        visible[ident] = mark
    content.paste('#14b8a6', (0, 0, *content.size),
                  Image.fromarray(np.where(protected, 0, np.asarray(lines)).astype(np.uint8)))
    draw = ImageDraw.Draw(content)
    for (x0, y0, x1, y1), text in badges:
        draw.rectangle((x0, y0, x1, y1), fill='#112831', outline='#14b8a6')
        draw.text((x0 + 3, y0 + 6), text, font=font, fill='white', anchor='lm')
    display.paste(content, (left, top))
    output = delivery.path.with_name(f'body_marks_{delivery.path.name}')
    display.save(output)
    return {**record, 'marked_image': output.name, 'marked_sha256': sha256(output),
            'body_mark_count': len(visible)}, visible
