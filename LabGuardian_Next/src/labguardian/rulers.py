"""Public-calibration rulers drawn exclusively outside the original image pixels."""
from collections import defaultdict
from copy import deepcopy
from math import hypot, isfinite
import re

from PIL import Image, ImageDraw, ImageFont


POLICY = 'outside_image_board_rulers_v1'
SIDE = 74
BAND = 92
COMPACT_POLICY = 'compact_board_rulers_with_target_cues_v1'
COMPACT_SIDE = 18
COMPACT_BAND = 28


def geometry_frame(metadata):
    """Adapt padded display coordinates for the unchanged affine vendor geometry."""
    result = deepcopy(metadata)
    if 'content_rect_display' in metadata:
        left, top, right, bottom = metadata['content_rect_display']
        x0, y0, x1, y1 = metadata['rect_native']
        sx, sy = (x1-x0)/(right-left), (y1-y0)/(bottom-top)
        width, height = metadata['display_size']
        result['rect_native'] = [x0-left*sx, y0-top*sy,
                                 x1+(width-right)*sx, y1+(height-bottom)*sy]
    return result


def require_content(metadata, xy):
    """A ruler is not a measurable physical image point."""
    rect = metadata.get('content_rect_display')
    if rect is not None and not (rect[0] <= xy[0] < rect[2] and rect[1] <= xy[1] < rect[3]):
        raise ValueError('measurement is in the annotation margin, not the source image')


def require_content_rect(metadata, rect):
    """Validate a half-open rectangle whose exclusive edges may meet the source bounds."""
    if (not isinstance(rect, (list, tuple)) or len(rect) != 4
            or any(type(value) not in (int, float) or not isfinite(value) for value in rect)):
        raise ValueError('rectangle must contain four finite display coordinates')
    left, top, right, bottom = metadata.get('content_rect_display', [0, 0, *metadata['display_size']])
    if not (left <= rect[0] < rect[2] <= right and top <= rect[1] < rect[3] <= bottom):
        raise ValueError('rectangle must have positive area inside the source image')


def _intersections(p, q, width, height):
    dx, dy = q[0]-p[0], q[1]-p[1]
    found = []
    if abs(dy) > 1e-8:
        for name, y in [('top', 0), ('bottom', height)]:
            x = p[0] + (y-p[1])*dx/dy
            if 0 <= x <= width:
                found.append((name, x, y))
    if abs(dx) > 1e-8:
        for name, x in [('left', 0), ('right', width)]:
            y = p[1] + (x-p[0])*dy/dx
            if 0 <= y <= height:
                found.append((name, x, y))
    return found


def render_rulers(raw, projected, rect_native, scale):
    """No object detector, segmentation, circuit answer, or occupancy assumption."""
    width, height = raw.size
    canvas = Image.new('RGB', (width+2*SIDE, height+2*BAND), '#f3f5f7')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=12)
    x0, y0, _, _ = rect_native
    rows, columns, rails = defaultdict(list), defaultdict(list), defaultdict(list)
    landmarks = []
    for hole in projected:
        name = hole['hole_id']; x, y = hole['xy']
        px, py = (x-x0)*scale, (y-y0)*scale
        m = re.fullmatch(r'([a-j])(\d+)', name)
        if m:
            row, col = m.group(1), int(m.group(2))
            rows[row].append((col, px, py)); columns[col].append((row, px, py))
        else:
            m = re.fullmatch(r'(top[+-]|bot[+-])(\d+)', name)
            if m:
                rails[m.group(1)].append((int(m.group(2)), px, py))
        if 0 <= px < width and 0 <= py < height:
            landmarks.append({'hole_id': name, 'display_xy': [px+SIDE, py+BAND]})
    labels = []
    for row, values in rows.items():
        values.sort()
        if len(values) < 2:
            continue
        for edge, x, y in _intersections(values[0][1:], values[-1][1:], width, height):
            if edge not in ['left', 'right']:
                continue
            at = SIDE-12 if edge == 'left' else SIDE+width+12
            draw.text((at, BAND+y), row, font=font, fill='#125488', anchor='rm' if edge == 'left' else 'lm')
            draw.line((SIDE+x-5, BAND+y, SIDE+x+5, BAND+y), fill='#125488', width=1)
            labels.append({'text': row, 'edge': edge, 'anchor_display': [SIDE+x, BAND+y]})
    column_marks = []
    for col, values in sorted(columns.items()):
        values.sort()
        if len(values) < 2:
            continue
        for edge, x, y in _intersections(values[0][1:], values[-1][1:], width, height):
            if edge not in ['top', 'bottom']:
                continue
            column_marks.append((col, edge, x, y))
    for edge in ['top', 'bottom']:
        marks = sorted((m for m in column_marks if m[1] == edge), key=lambda m: m[2])
        crowded = any(b[2]-a[2] < 25 for a, b in zip(marks, marks[1:]))
        for i, (col, edge, x, y) in enumerate(marks):
            shift = 20*(i % 2) if crowded else 0
            at = BAND-12-shift if edge == 'top' else BAND+height+12+shift
            draw.text((SIDE+x, at), str(col), font=font, fill='#125488', anchor='mb' if edge == 'top' else 'mt')
            draw.line((SIDE+x, BAND+y-5, SIDE+x, BAND+y+5), fill='#125488', width=1)
            labels.append({'text': str(col), 'edge': edge, 'anchor_display': [SIDE+x, BAND+y]})
    rail_lanes = {'top': 0, 'bottom': 0}
    for row, values in sorted(rails.items(), key=lambda item: sum(v[2] for v in item[1])/len(item[1])):
        visible = [v for v in values if 0 <= v[1] < width and 0 <= v[2] < height]
        if not visible:
            continue
        mean_y = sum(v[2] for v in visible)/len(visible)
        edge = 'top' if mean_y < height/2 else 'bottom'
        lane = rail_lanes[edge]; rail_lanes[edge] += 1
        yy = 16+lane*22 if edge == 'top' else BAND+height+57+lane*22
        color = '#a23524' if '+' in row else '#4d526b'
        draw.text((SIDE-8, yy), row, font=small, fill=color, anchor='rm')
        for number, x, y in visible:
            draw.text((SIDE+x, yy), str(number), font=small, fill=color, anchor='mm')
        for name, x, y in _intersections(values[0][1:], values[-1][1:], width, height):
            if name in ['left', 'right']:
                at = SIDE-9 if name == 'left' else SIDE+width+9
                draw.text((at, BAND+y), row, font=small, fill=color, anchor='rm' if name == 'left' else 'lm')
    # Paste last: even edge ticks cannot alter a single content pixel.
    canvas.paste(raw, (SIDE, BAND))
    return canvas, {'annotation_policy': POLICY,
        'content_rect_display': [SIDE, BAND, SIDE+width, BAND+height],
        'content_size': list(raw.size), 'landmarks': landmarks, 'ruler_labels': labels,
        'ruler_meaning': 'Blue edge rulers: main-board row letters and column numbers. '
            'Opposite column marks define a perspective column line; do not assume vertical columns. '
            'Rail numbers use their own top+/top-/bot+/bot- strips. '
            'All annotations are outside the untouched image; labels never establish occupancy.'}


def _sparse_labels(draw, labels, font, extent, *, gap=4):
    previous_end = 1
    for position, text, color in sorted(labels):
        half_width = draw.textlength(text, font=font) / 2
        if position - half_width < previous_end or position + half_width > extent - 1:
            continue
        yield position, text, color
        previous_end = position + half_width + gap


def _target_pointers(draw, width, height, centers, protected):
    records = []
    for center in centers:
        x, y = center
        pointer = None
        for dx, dy in ((1, 0), (-1, 0), (0, -1), (0, 1)):
            tip = (x + 6 * dx, y + 6 * dy)
            wings = [(x + 12 * dx + side * 4 * dy, y + 12 * dy - side * 4 * dx) for side in (-1, 1)]
            path = [wings[0], tip, wings[1]]
            if not all(2 <= px < width-2 and 2 <= py < height-2 for px, py in path):
                continue
            samples = [(tip[0] + t * (wx - tip[0]), tip[1] + t * (wy - tip[1]))
                       for wx, wy in wings for t in (0, .25, .5, .75, 1)]
            if any(hypot(px - hx, py - hy) < 4 for px, py in samples for hx, hy in protected):
                continue
            pointer = [[px + COMPACT_SIDE, py + COMPACT_BAND] for px, py in path]
            draw.line(pointer, fill='#103441', width=3)
            draw.line(pointer, fill='#00ffef', width=1)
            break
        records.append({'center_display': [x + COMPACT_SIDE, y + COMPACT_BAND], 'pointer_display': pointer})
    return records


def render_compact_rulers(raw, projected, rect_native, scale, anchors):
    """Preserve context and the crop transform while adding small visual cues."""
    width, height = raw.size
    side, band = COMPACT_SIDE, COMPACT_BAND
    canvas = Image.new('RGB', (width + 2 * side, height + 2 * band), '#f3f5f7')
    canvas.paste(raw, (side, band))
    draw = ImageDraw.Draw(canvas)
    main_font = ImageFont.load_default(size=10)
    rail_font = ImageFont.load_default(size=9)
    main_color = '#125488'
    x0, y0, _, _ = rect_native
    rows, columns, rails = defaultdict(list), defaultdict(list), defaultdict(list)
    visible = []
    for hole in projected:
        name = hole['hole_id']
        x, y = hole['xy']
        px, py = (x - x0) * scale, (y - y0) * scale
        main = re.fullmatch(r'([a-j])(\d+)', name)
        if main:
            row, column = main.group(1), int(main.group(2))
            rows[row].append((column, px, py))
            columns[column].append((row, px, py))
        if 0 <= px < width and 0 <= py < height:
            visible.append((px, py))
            rail = re.fullmatch(r'(top[+-]|bot[+-])(\d+)', name)
            if rail:
                rails[rail.group(1)].append((rail.group(2), px, py))

    for row, values in sorted(rows.items()):
        values.sort()
        for edge, _, y in _intersections(values[0][1:], values[-1][1:], width, height):
            if edge in ('left', 'right') and 5 <= y <= height - 5:
                at = side - 4 if edge == 'left' else side + width + 4
                draw.text((at, band + y), row, font=main_font, fill=main_color,
                          anchor='rm' if edge == 'left' else 'lm')

    main_edges = defaultdict(list)
    for column, values in columns.items():
        values.sort()
        for edge, x, _ in _intersections(values[0][1:], values[-1][1:], width, height):
            if edge in ('top', 'bottom'):
                main_edges[edge].append((x, str(column), main_color))
    for edge, labels in main_edges.items():
        y = band - 5 if edge == 'top' else band + height + 5
        for x, text, color in _sparse_labels(draw, labels, main_font, width):
            draw.text((side + x, y), text, font=main_font, fill=color, anchor='mm')

    rail_edges = defaultdict(list)
    for rail, values in rails.items():
        color = '#9b3227' if rail.endswith('+') else '#4d526b'
        prefix = rail[0].upper() + rail[-1]
        edge = 'top' if sum(py for _, _, py in values) / len(values) < height / 2 else 'bottom'
        rail_edges[edge, rail[-1]].extend((px, prefix + column, color) for column, px, _ in values)
        py = sum(py for _, _, py in values) / len(values)
        if 5 <= py <= height - 5:
            draw.text((side - 3, band + py), prefix, font=rail_font, fill=color, anchor='rm')
    rail_labels = []
    for (edge, sign), labels in sorted(rail_edges.items()):
        inset = 5 if sign == '+' else 14
        y = inset if edge == 'top' else band + height + band - inset
        for x, text, color in _sparse_labels(draw, labels, rail_font, width, gap=5):
            draw.text((side + x, y), text, font=rail_font, fill=color, anchor='mm')
            rail_labels.append({'text': text, 'display_xy': [side + x, y]})

    centers = [((x - x0) * scale, (y - y0) * scale) for x, y in anchors]
    markers = _target_pointers(draw, width, height, centers, visible + centers)
    for marker, anchor in zip(markers, anchors):
        marker['center_native'] = list(anchor)
    return canvas, {'annotation_policy': COMPACT_POLICY,
        'content_rect_display': [side, band, side + width, band + height],
        'content_size': list(raw.size), 'target_markers': markers, 'rail_labels': rail_labels,
        'ruler_meaning': 'Small edge labels indicate ordinary rows/columns and prefixed rail indices. '
            'Cyan pointers sit beside proposed target anchors. They neither mark insertion nor prove identity. '
            'Pixels are measured in the displayed frame including its margin.'}
