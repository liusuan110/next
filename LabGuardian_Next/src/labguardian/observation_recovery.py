"""Sparse visual search helpers; all inputs are public images or model witnesses."""

from collections import defaultdict
from math import dist

from PIL import Image, ImageDraw, ImageFont

from .files import sha256


def sparse_search_rulers(delivery, *, gap=80):
    """Thin only the external rail rulers, leaving every source-content pixel intact."""
    frame = delivery.frame
    labels = frame.get('rail_labels', [])
    if not labels:
        return delivery
    with Image.open(delivery.path) as source:
        image = source.convert('RGB')
    draw = ImageDraw.Draw(image)
    _, top, _, bottom = frame['content_rect_display']
    # The compact renderer reserves the outer 18 pixels for two rail-label rows.
    # Keep the ordinary board-column ruler and the complete content rectangle.
    draw.rectangle((0, 0, image.width - 1, top - 11), fill='#f3f5f7')
    draw.rectangle((0, bottom + 11, image.width - 1, image.height - 1), fill='#f3f5f7')
    by_line = defaultdict(list)
    for label in labels:
        by_line[label['display_xy'][1]].append(label)
    retained = []
    font = ImageFont.load_default(size=9)
    for line in by_line.values():
        last = -float('inf')
        for label in sorted(line, key=lambda row: row['display_xy'][0]):
            x, y = label['display_xy']
            if x - last < gap:
                continue
            color = '#9b3227' if '+' in label['text'] else '#4d526b'
            draw.text((x, y), label['text'], font=font, fill=color, anchor='mm')
            retained.append(label)
            last = x
    image.save(delivery.path)
    frame['rail_labels'] = retained
    frame['ruler_density'] = 'sparse_search_v1'
    delivery.digest = sha256(delivery.path)
    return delivery


def endpoint_menu(projected, seeds, pitch, *, limit=12, neighbors=4):
    """Balance a small neutral menu across proposed endpoints, never by rail type."""
    seeds = list(dict.fromkeys(hole for hole in seeds if hole in projected))[:limit]
    menus = []
    for seed in seeds:
        near = sorted((hole for hole in projected if dist(projected[hole], projected[seed]) <= 1.35 * pitch),
                      key=lambda hole: (dist(projected[hole], projected[seed]), hole))
        menus.append(near[:neighbors])
    selected = list(seeds)
    for rank in range(neighbors):
        for menu in menus:
            if rank < len(menu) and menu[rank] not in selected:
                selected.append(menu[rank])
                if len(selected) == limit:
                    return selected
    return selected
