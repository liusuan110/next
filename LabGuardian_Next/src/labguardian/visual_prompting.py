"""Visual prompting helpers: bilingual colors, Set-of-Mark choices, and clean overlays."""

from hashlib import sha256 as hash_bytes
from itertools import cycle
from math import cos, dist, pi, sin
import re

from PIL import Image, ImageDraw, ImageFont

from .files import sha256
from .geometry import point, to_display
from .rulers import require_content


CHINESE_WIRE_COLORS = {
    '红': 'red',
    '红色': 'red',
    '橙': 'orange',
    '橙色': 'orange',
    '黄': 'yellow',
    '黄色': 'yellow',
    '绿': 'green',
    '绿色': 'green',
    '蓝': 'blue',
    '蓝色': 'blue',
    '黑': 'black',
    '黑色': 'black',
    '白': 'white',
    '白色': 'white',
    '棕': 'brown',
    '棕色': 'brown',
    '灰': 'gray',
    '灰色': 'gray',
    '青': 'cyan',
    '青色': 'cyan',
    '紫': 'violet',
    '紫色': 'violet',
}
ENGLISH_WIRE_PATTERN = re.compile(
    r'(?<![A-Za-z])(?:w[_ -]?)?(black|red|orange|yellow|green|blue|white|brown|gray|grey|cyan|violet)(?![A-Za-z])',
    re.IGNORECASE,
)
CHINESE_WIRE_PATTERN = re.compile(r'红色?|橙色?|黄色?|绿色?|蓝色?|黑色?|白色?|棕色?|灰色?|青色?|紫色?')
CHOICE_LABELS = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
CHOICE_COLORS = ('#ff4d4f', '#faad14', '#52c41a', '#1890ff', '#eb2f96', '#13c2c2', '#722ed1', '#fa8c16')


def extract_wire_colors(text, *, allowed=None):
    """Extract canonical English wire color names from English or Chinese text."""
    if not isinstance(text, str) or not text:
        return set()
    found = {match.lower() for match in ENGLISH_WIRE_PATTERN.findall(text)}
    for token in CHINESE_WIRE_PATTERN.findall(text):
        mapped = CHINESE_WIRE_COLORS.get(token)
        if mapped:
            found.add(mapped)
    if allowed is not None:
        found &= set(allowed)
    return found


def single_wire_color(obj, *, include_id=True, include_visual_notes=False, allowed=None):
    if isinstance(obj, str):
        text = obj
    else:
        fields = ['id', 'description', 'notes'] if include_id else ['description', 'notes']
        text = ' '.join(obj[key] for key in fields if isinstance(obj.get(key), str))
    colors = extract_wire_colors(text, allowed=allowed)
    if not colors and include_visual_notes and isinstance(obj, dict) and isinstance(obj.get('visual_notes'), str):
        colors = extract_wire_colors(obj['visual_notes'], allowed=allowed)
    return next(iter(colors)) if len(colors) == 1 else None


def build_candidate_choices(route, state, candidate_holes, *, limit=8):
    """Assign deterministic Set-of-Mark choice badges (A, B, ...) to candidate holes visible in the crop."""
    if not route or not candidate_holes:
        return []
    action = route['action']
    view = action['view']
    rect = action['rect']
    projected = {row['hole_id']: row['xy'] for row in state.images.projected.get(view, ())}
    board = state.images.board
    target = route.get('target') or action.get('object_id')
    roles = list(route.get('target_roles') or ())
    if not roles:
        roles = sorted(candidate_holes)
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    hole_roles = {}
    for role in roles:
        for hole_id in candidate_holes.get(role, ()):
            hole_roles.setdefault(hole_id, [])
            if role not in hole_roles[hole_id]:
                hole_roles[hole_id].append(role)
    seen_holes = set()
    items = []
    for role in roles:
        role_hits = []
        for hole_id in candidate_holes.get(role, ()):
            if hole_id in seen_holes or hole_id not in projected:
                continue
            x, y = projected[hole_id]
            if not (rect[0] <= x < rect[2] and rect[1] <= y < rect[3]):
                continue
            role_hits.append(((x - cx) ** 2 + (y - cy) ** 2, role, hole_id, [round(float(x), 2), round(float(y), 2)]))
        for _, role_name, hole_id, xy in sorted(role_hits, key=lambda row: row[0]):
            if hole_id in seen_holes:
                continue
            seen_holes.add(hole_id)
            items.append((role_name, hole_id, xy))
    if not items or len(items) > limit:
        # If there are multiple roles with too many hypotheses, cap evenly per role.
        per_role = max(1, limit // max(1, len(roles)))
        trimmed = []
        counts = {}
        for item in items:
            if counts.get(item[0], 0) < per_role:
                trimmed.append(item)
                counts[item[0]] = counts.get(item[0], 0) + 1
        items = trimmed[:limit]
    choices = []
    for index, (role, hole_id, xy) in enumerate(items):
        choices.append({
            'choice_id': CHOICE_LABELS[index],
            'object_id': target,
            'role': role,
            'eligible_roles': hole_roles.get(hole_id, [role]),
            'hole_id': hole_id,
            'group': board.get(hole_id),
            'view_id': view,
            'point_native': xy,
        })
    return choices


def _badge_position(x, y, text_w, text_h, all_points, bounds):
    left, top, right, bottom = bounds
    best = None
    for angle in range(0, 360, 45):
        rad = angle * pi / 180
        offset = 22
        cx = x + offset * cos(rad)
        cy = y + offset * sin(rad)
        bx0 = min(max(round(cx - text_w / 2), left + 2), max(left + 2, right - text_w - 4))
        by0 = min(max(round(cy - text_h / 2), top + 2), max(top + 2, bottom - text_h - 4))
        center = (bx0 + text_w / 2, by0 + text_h / 2)
        clearance = min((dist(center, pt) for pt in all_points), default=100.0)
        score = (clearance, -dist(center, (x, y)))
        if best is None or score > best[0]:
            best = (score, bx0, by0)
    return best[1], best[2]


def render_calibrated_crop_guides(delivery, projected_rows, prefix, *, base_record=None):
    """Draw non-occluding calibrated row/column coordinate guides on a zoomed crop using public camera projection."""
    frame = delivery.frame
    rect = frame.get('rect_native')
    record = dict(base_record) if base_record is not None else delivery.record()
    if not rect or not projected_rows:
        return record
    left_n, top_n, right_n, bottom_n = rect
    main_holes = {}
    rail_rows = {}
    for row in projected_rows:
        hid = row.get('hole_id', '')
        xy = row.get('xy')
        if not xy or not (left_n <= xy[0] < right_n and top_n <= xy[1] < bottom_n):
            continue
        disp = to_display(frame, xy)
        m = re.fullmatch(r'([a-j])(\d+)', hid)
        if m:
            main_holes[(m.group(1), int(m.group(2)))] = disp
        else:
            rm = re.fullmatch(r'(top[+-]|bot[+-])(\d+)', hid)
            if rm:
                rail_rows.setdefault(rm.group(1), []).append((int(rm.group(2)), disp))
    if not main_holes and not rail_rows:
        return record

    source_path = delivery.path.with_name(record['marked_image']) if record.get('marked_image') else delivery.path
    with Image.open(source_path) as base:
        image = base.convert('RGBA')
    overlay = Image.new('RGBA', image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()
    c_left, c_top, c_right, c_bottom = frame.get('content_rect_display', [0, 0, image.width, image.height])
    pitch = float(frame.get('local_pitch') or 20.0) * float(frame.get('display_scale', 1))

    # 1. Column labels in empty horizontal gaps (center e-f trough first, else outer margins).
    cols = sorted({col for _, col in main_holes})
    for col in cols:
        label = str(col)
        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        tw, th = r - l + 2, b - t + 2
        anchors = []
        if ('e', col) in main_holes and ('f', col) in main_holes:
            xe, ye = main_holes[('e', col)]
            xf, yf = main_holes[('f', col)]
            anchors.append(((xe + xf) / 2, (ye + yf) / 2))
        else:
            col_pts = [(row, main_holes[(row, col)]) for row in 'abcdefghij' if (row, col) in main_holes]
            if col_pts:
                top_row, (tx, ty) = col_pts[0]
                bot_row, (bx, by) = col_pts[-1]
                if top_row == 'a' and ty - 0.72 * pitch >= c_top + th / 2:
                    anchors.append((tx, ty - 0.68 * pitch))
                elif bot_row == 'j' and by + 0.72 * pitch <= c_bottom - th / 2:
                    anchors.append((bx, by + 0.68 * pitch))
                else:
                    anchors.append((tx, max(c_top + th / 2 + 1, ty - 0.55 * pitch)))
        for ax, ay in anchors:
            x0 = min(max(round(ax - tw / 2), c_left + 1), max(c_left + 1, c_right - tw - 1))
            y0 = min(max(round(ay - th / 2), c_top + 1), max(c_top + 1, c_bottom - th - 1))
            draw.rectangle((x0, y0, x0 + tw, y0 + th), fill=(15, 23, 42, 165))
            draw.text((x0 + 1 - l, y0 + 1 - t), label, fill=(125, 211, 252, 235), font=font)

    # 2. Row letters tucked along the left inside edge of the crop.
    for row_name in 'abcdefghij':
        pts = [main_holes[(row_name, c)] for c in cols if (row_name, c) in main_holes]
        if not pts:
            continue
        ly = pts[0][1]
        l, t, r, b = draw.textbbox((0, 0), row_name, font=font)
        tw, th = r - l + 4, b - t + 2
        x0 = c_left + 2
        y0 = min(max(round(ly - th / 2), c_top + 1), max(c_top + 1, c_bottom - th - 1))
        draw.rectangle((x0, y0, x0 + tw, y0 + th), fill=(15, 23, 42, 165))
        draw.text((x0 + 2 - l, y0 + 1 - t), row_name, fill=(253, 224, 71, 235), font=font)
    for rail_name, items in sorted(rail_rows.items()):
        items.sort(key=lambda pair: pair[0])
        ly = items[0][1][1]
        l, t, r, b = draw.textbbox((0, 0), rail_name, font=font)
        tw, th = r - l + 4, b - t + 2
        x0 = c_left + 2
        y0 = min(max(round(ly - th / 2), c_top + 1), max(c_top + 1, c_bottom - th - 1))
        draw.rectangle((x0, y0, x0 + tw, y0 + th), fill=(15, 23, 42, 165))
        draw.text((x0 + 2 - l, y0 + 1 - t), rail_name, fill=(253, 224, 71, 235), font=font)

    composed = Image.alpha_composite(image, overlay).convert('RGB')
    file = delivery.path.with_name(f'{prefix}_{frame["observation"]}.png')
    composed.save(file)
    record.update(
        marked_image=file.name,
        marked_sha256=sha256(file),
    )
    return record


def render_candidate_marks(delivery, choices, prefix, *, base_record=None):
    """Draw non-occluding micro-crosshairs and offset Set-of-Mark badges around candidate holes."""
    frame = delivery.frame
    view = frame['view_id']
    relevant = [item for item in choices if item['view_id'] == view]
    record = dict(base_record) if base_record is not None else delivery.record()
    if not relevant:
        return record, []
    source_path = delivery.path.with_name(record['marked_image']) if record.get('marked_image') else delivery.path
    with Image.open(source_path) as base:
        image = base.convert('RGB')
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    content_rect = frame.get('content_rect_display', [0, 0, image.width, image.height])
    display_points = [to_display(frame, item['point_native']) for item in relevant]
    marked_records = []
    for index, (item, (x, y)) in enumerate(zip(relevant, display_points)):
        color = item.get('mark_color', CHOICE_COLORS[index % len(CHOICE_COLORS)])
        # Keep the center hole mouth and lead tip completely uncovered: draw a thin ring + offset tag.
        ring = 5 if frame.get('display_scale', 1) >= 2 else 4
        draw.ellipse((x - ring, y - ring, x + ring, y + ring), outline=color, width=1)
        label = item['choice_id']
        l, t, r, b = draw.textbbox((0, 0), label, font=font)
        tw, th = r - l + 4, b - t + 2
        bx, by = _badge_position(x, y, tw, th, display_points, content_rect)
        # Leader line starts at ring edge toward badge edge, never crossing the center pixel.
        dx, dy = (bx + tw / 2) - x, (by + th / 2) - y
        length = max(1e-6, (dx * dx + dy * dy) ** 0.5)
        sx, sy = x + (ring + 1) * dx / length, y + (ring + 1) * dy / length
        draw.line((sx, sy, bx + tw / 2, by + th / 2), fill=color, width=1)
        draw.rectangle((bx, by, bx + tw, by + th), fill='#11161d', outline=color, width=1)
        draw.text((bx + 2 - l, by + 1 - t), label, fill='#ffffff', font=font)
        marked_records.append({
            **item,
            'image_id': frame['observation'],
            'point_display': [round(x, 2), round(y, 2)],
        })
    file = delivery.path.with_name(f'{prefix}_{frame["observation"]}.png')
    image.save(file)
    record.update(
        marked_image=file.name,
        marked_sha256=sha256(file),
        candidate_choices=marked_records,
    )
    return record, marked_records


def render_lead_path_ticks(delivery, paths, holes, *, shaft_samples=()):
    """Mark a projected route beside the metal, leaving the lead and mouths visible."""
    frame = delivery.frame
    left, top, right, bottom = frame['content_rect_display']
    with Image.open(delivery.path) as source:
        image = source.convert('RGB')
    draw = ImageDraw.Draw(image)
    excluded = [to_display(frame, xy) for xy in holes]
    painted = False
    for path, color in zip(paths, cycle(('#00aeff', '#f98ace', '#f6ac28', '#48c564'))):
        display = [to_display(frame, xy) for xy in path]
        for index in range(3, len(display) - 5, 4):
            a, b = display[index - 1], display[index + 1]
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = dist(a, b)
            if length < 1:
                continue
            x, y = display[index]
            end = [(x - dy / length * gap, y + dx / length * gap) for gap in (6, 9)]
            if all(left < u < right and top < v < bottom and
                   all(dist((u, v), hole) > 6 for hole in excluded) for u, v in end):
                draw.line(end, fill=color, width=2)
                painted = True
    for xy in shaft_samples:
        x, y = to_display(frame, xy)
        if left + 3 < x < right - 3 and top + 3 < y < bottom - 3 and all(
                dist((x, y), hole) > 7 for hole in excluded):
            draw.arc((x - 4, y - 4, x + 4, y + 4), 35, 145, fill='#70e6ff', width=1)
            draw.arc((x - 4, y - 4, x + 4, y + 4), 215, 325, fill='#70e6ff', width=1)
            painted = True
    record = delivery.record()
    if painted:
        path = delivery.path.with_name(f'lead_paths_{frame["observation"]}.png')
        image.save(path)
        record.update(marked_image=path.name, marked_sha256=sha256(path))
    return record


def _has_choice_lead(entry, image_id, frames):
    lead_image = entry.get('lead_image_id') or image_id
    if not isinstance(lead_image, str) or lead_image not in frames:
        return False
    frame = frames[lead_image]
    try:
        xy = point(entry.get('lead_px'), *frame['display_size'])
        require_content(frame, xy)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def resolve_choice_observations_audited(value, candidate_choices, frames, state, *, require_lead=True):
    """Map strictly verified Set-of-Mark choice_id answers back to delivered pixel/role bindings."""
    if not isinstance(value, dict) or not candidate_choices:
        return value, []
    from .reader_encoding import strip_internal_evidence_fields
    by_id = {item['choice_id']: item for item in candidate_choices if isinstance(item, dict) and 'choice_id' in item}
    resolved = dict(value)
    evidence = dict(value.get('evidence') or {}) if isinstance(value.get('evidence'), dict) else {}
    raw_obs = evidence.get('observations')
    observations = list(raw_obs) if isinstance(raw_obs, list) else []
    audit = []
    new_obs = []
    blocked_roles = set()
    blocked_choices = set()
    for row in observations:
        if not isinstance(row, dict):
            new_obs.append(row)
            continue
        row = dict(row)
        strip_internal_evidence_fields({'evidence': {'observations': [row]}})
        meas = row.get('measurement')
        cid = row.get('choice_id')
        if cid is None and isinstance(meas, dict) and meas.get('type') == 'choice':
            cid = meas.get('choice_id')
        obj_id = row.get('object_id')
        pin = row.get('pin')
        status = row.get('status')
        if status in {'uncertain', 'open', 'rejected'}:
            if isinstance(obj_id, str) and isinstance(pin, str):
                blocked_roles.add((obj_id, pin))
            if isinstance(cid, str):
                blocked_choices.add(cid)
            new_obs.append(row)
            continue
        if cid is not None:
            choice = by_id.get(cid) if isinstance(cid, str) else None
            eligible = set(choice.get('eligible_roles') or [choice['role']]) if choice else set()
            img = row.get('image_id')
            valid = (
                choice is not None
                and choice['image_id'] in frames
                and (obj_id is None or obj_id == choice['object_id'])
                and (pin is None or pin in eligible)
                and (img is None or img == choice['image_id'])
            )
            has_lead = valid and (_has_choice_lead(row, choice['image_id'], frames)
                                  if require_lead else (row.get('lead_px') is None
                                                        or _has_choice_lead(row, choice['image_id'], frames)))
            if not has_lead:
                row['status'] = 'invalid_choice_reference'
                row.pop('som_choice_verified', None)
                audit.append({'kind': 'observation', 'choice_id': cid, 'status': 'rejected',
                              'reason': 'missing_choice_lead' if valid else 'choice_binding_mismatch'})
                if isinstance(cid, str):
                    blocked_choices.add(cid)
                new_obs.append(row)
                continue
            row.setdefault('object_id', choice['object_id'])
            row.setdefault('pin', choice['role'])
            row.setdefault('status', 'supported')
            if row.get('status') == 'supported':
                row.setdefault('image_id', choice['image_id'])
                row.setdefault('entry_px', choice['point_display'])
                row['choice_id'] = cid
                row['som_choice_verified'] = True
                row['som_hole'] = choice['hole_id']
                audit.append({'kind': 'observation', 'choice_id': cid, 'object_id': row['object_id'],
                              'role': row['pin'], 'hole_id': choice['hole_id'], 'status': 'accepted'})
        new_obs.append(row)

    edits = value.get('edits')
    if isinstance(edits, list):
        new_edits = []
        for edit in edits:
            if not isinstance(edit, dict):
                new_edits.append(edit)
                continue
            edit = dict(edit)
            pos = edit.get('position')
            if isinstance(pos, dict) and pos.get('type') == 'choice':
                cid = pos.get('choice_id')
                choice = by_id.get(cid) if isinstance(cid, str) else None
                eligible = set(choice.get('eligible_roles') or [choice['role']]) if choice else set()
                edit_obj = edit.get('object_id')
                edit_role = edit.get('label')
                target_role = edit_role if edit_role is not None else (choice['role'] if choice else None)
                valid = (
                    choice is not None
                    and choice['image_id'] in frames
                    and (edit_obj is None or edit_obj == choice['object_id'])
                    and (edit_role is None or edit_role in eligible)
                    and cid not in blocked_choices
                    and (choice['object_id'], target_role) not in blocked_roles
                )
                observation = next((o for o in new_obs
                                    if isinstance(o, dict)
                                    and o.get('object_id') == choice['object_id']
                                    and o.get('pin') == target_role
                                    and o.get('status') == 'supported'
                                    and o.get('image_id') == choice['image_id']
                                    and o.get('choice_id') in (None, cid)
                                    and (_has_choice_lead(o, choice['image_id'], frames)
                                         if require_lead else (o.get('lead_px') is None
                                                               or _has_choice_lead(o, choice['image_id'], frames)))), None) if valid else None
                if observation is None:
                    audit.append({'kind': 'edit', 'choice_id': cid, 'object_id': edit_obj,
                                  'role': edit_role, 'status': 'rejected',
                                  'reason': 'missing_choice_lead' if valid else 'choice_binding_mismatch_or_uncertain'})
                    edit['position'] = {'type': 'invalid_choice', 'choice_id': cid}
                    new_edits.append(edit)
                    continue
                edit.setdefault('op', 'set_contact')
                edit.setdefault('object_id', choice['object_id'])
                edit.setdefault('label', target_role)
                edit['position'] = {'type': 'pixel', 'image_id': choice['image_id'], 'xy': choice['point_display']}
                observation.setdefault('entry_px', choice['point_display'])
                observation.update(choice_id=cid, som_choice_verified=True, som_hole=choice['hole_id'])
                audit.append({'kind': 'edit', 'choice_id': cid, 'object_id': choice['object_id'],
                              'role': target_role, 'hole_id': choice['hole_id'], 'status': 'accepted'})
            new_edits.append(edit)
        resolved['edits'] = new_edits
    if isinstance(raw_obs, list) or new_obs:
        evidence['observations'] = new_obs
        resolved['evidence'] = evidence
    return resolved, audit


def resolve_choice_observations(value, candidate_choices, frames, state):
    """Map Set-of-Mark choice_id answers back to delivered pixel/role bindings."""
    resolved, _ = resolve_choice_observations_audited(value, candidate_choices, frames, state)
    return resolved


def complementary_crop_spec(route, state, crop_fn, *, transistor=None, candidate_holes=None):
    """Find a complementary camera crop covering the same 3D target for paired local inspection."""
    if not route:
        return None
    action = route['action']
    primary_view = action['view']
    target = route.get('target') or action.get('object_id')
    targets = {target} if target else set(route.get('inventory_candidates') or ())
    if not targets:
        return None
    # Prefer the route's declared source_view if it is a different camera, else any other oblique/top view.
    candidates = []
    source_view = route.get('source_view')
    if source_view and source_view != primary_view and source_view in state.images.views:
        candidates.append(source_view)
    for view in sorted(state.images.views):
        if view != primary_view and view not in candidates:
            candidates.append(view)

    # Try TO-92 pose bounds first if applicable.
    if transistor is not None and route['route'] == 'to92_lead_contact':
        pose = route.get('to92_pose') or {}
        by_view = pose.get('by_view', {})
        for view in candidates:
            check = by_view.get(view)
            if check:
                bounds = check['seat_search_rect_native']
                local = [check['body_top_native'], *check['proximal_native'].values(), bounds[:2], bounds[2:]]
                rect = crop_fn(view, local)
                if rect:
                    return {'view': view, 'rect': rect}

    # Otherwise gather target sources + projected candidate holes in another view.
    for view in candidates:
        points = []
        for source in state.sources:
            if source.get('object') in targets and source.get('view_id') == view:
                points.extend(source.get('body_points_native') or ())
                if source.get('rect_native'):
                    r = source['rect_native']
                    points.extend([r[:2], r[2:]])
        projected = {row['hole_id']: row['xy'] for row in state.images.projected.get(view, ())}
        for holes in (candidate_holes or route.get('candidate_holes') or {}).values():
            for h in holes:
                if h in projected:
                    points.append(projected[h])
        if points:
            rect = crop_fn(view, points)
            if rect:
                return {'view': view, 'rect': rect}
    return None


def _trim_turn_summary(turn):
    if not isinstance(turn, dict):
        return turn
    keep = ('index', 'stage', 'version', 'observation', 'update_error',
            'continuity', 'revisions', 'identity_body_sources')
    return {k: turn[k] for k in keep if k in turn}


def build_route_prompt(base_prompt, route, action, *, continuity_prompt='', pair_prompt='',
                       infer_package_contacts=False, infer_to92_groups=False,
                       candidate_choices=(), require_choice_lead=True):
    """Build a single non-contradictory prompt tailored to the selected route."""
    kind = (route or {}).get('route', '')
    purpose = (route or {}).get('package_purpose')
    parts = [base_prompt]
    if continuity_prompt:
        parts.append(continuity_prompt)
    if kind == 'resolve_wire_pair':
        if pair_prompt:
            parts.append(pair_prompt)
        if action and action.get('question'):
            parts.append(action['question'])
    elif kind == 'object_identity' and (route or {}).get('reason') == 'cross_view_body_swap':
        pair_ids = ', '.join((route or {}).get('inventory_candidates') or ())
        parts.append(
            f'Cross-view swap check: return fresh body_sources for BOTH objects ({pair_ids}) in the delivered '
            'cropped views using their persistent object_id values. Return edits: [].'
        )
    elif kind in {'object_identity', 'jumper_identity', 'resistor_identity', 'to92_housing'}:
        parts.append(
            'Identity-only step: return target_id (if a single named target is reviewed) and fresh '
            'body_sources in the delivered image coordinates. Return edits: [] for this identity step.'
        )
    elif kind == 'package_geometry' and infer_package_contacts and purpose in {
        'marked_end', 'package_footprint', 'package_seating', 'screw_and_footprint'
    }:
        parts.append(
            'Package-pose step: report the full housing in body_sources and target_id. For DIP8 orientation, report '
            'evidence.package_landmarks with object_id, image_id, kind ("notch" or "pin_1_mark"), and point_display. '
            'If the housing is visibly raised or tilted, report evidence.package_seating with object_id, image_id, and '
            'status "raised" or "tilted". The calibrated geometry derives individual pins once seated; return edits: [] '
            'and do not guess buried pins.'
        )
    elif kind == 'package_geometry':
        parts.append(
            'Package-contact step: confirm target_id and the full housing in body_sources. For DIP8, submit '
            'op "replace_object" with object_id, non-empty reason, and object {category, pins: [], chip_pose.contacts '
            'keyed by 8 physical site holes preserving prior/null entries}; back each visibly changed site '
            'in evidence.observations (object_id, pin equal to the site hole, status "supported", image_id, lead_px, '
            'and entry_px). For a trimmer/potentiometer, submit set_contact edits only for visibly confirmed terminals.'
        )
    elif kind == 'to92_lead_contact':
        parts.append(
            'Transistor lead step: use geometry labels E (emitter), B (base), and C (collector) beside the housing. '
            'Return target_id and a fresh body_sources mark for the transistor. For each supported pin, include an '
            'observation in evidence.observations with object_id, pin, status "supported", image_id, lead_px near the '
            'labeled root in that same oblique image, and entry_px (or choice_id if marked) on the actual occupied hole. '
            'Return no edit for an occluded lead.'
        )
        if infer_to92_groups:
            parts.append(
                'If only a distal segment is visible, preserve it in evidence.to92_segments with object_id, pin, '
                'image_id, root_px, and tail_px (two ordered points toward the board).'
            )
    elif kind == 'shared_fallback' and not (route or {}).get('target_roles'):
        parts.append(
            'Exploratory observation step: report body_sources or evidence.observations for clearly visible features '
            'and propose next_observation if another target needs zoom inspection. Return edits: [] on this fallback step.'
        )
    else:
        parts.append(
            'Contact-verification step: confirm target_id and the target in body_sources, trace its own lead across '
            'the delivered views to the actual board entry, and submit set_contact edits only for visibly supported pins '
            'within target_roles. Leave obscured or competing pins unchanged.'
        )
    if candidate_choices:
        if require_choice_lead:
            parts.append(
                'Candidate holes are marked with non-occluding rings and offset badges [A], [B], ... beside each hole. '
                'If one marked candidate is clearly entered by the target lead, you may cite "choice_id": "<LETTER>" in '
                'evidence.observations and/or position {"type": "choice", "choice_id": "<LETTER>"} in edits, while still '
                'reporting lead_px on the target lead itself so ownership is confirmed. '
                'If a different visible hole is entered, give its pixel or hole_id alongside lead_px; if uncertain or occluded, omit the edit.'
            )
        else:
            parts.append(
                'Candidate holes are marked with non-occluding rings and offset badges [A], [B], ... beside each hole. '
                'If one marked candidate is clearly entered by the target lead, just cite "choice_id": "<LETTER>" in '
                'evidence.observations and position {"type": "choice", "choice_id": "<LETTER>"} in edits '
                '(the calibrated tool resolves hole coordinates automatically). If another visible hole is entered, '
                'give its hole_id; if uncertain or occluded, omit the edit.'
            )
    return '\n'.join(part.strip() for part in parts if isinstance(part, str) and part.strip())


def slim_review_request(request, route, candidate_choices):
    """Strip internal diagnostic bloat from a review request while keeping actionable state."""
    ctx = request.get('object_context')
    if isinstance(ctx, dict):
        trimmed = dict(ctx)
        if 'previous_turn' in trimmed:
            trimmed['previous_turn'] = _trim_turn_summary(trimmed['previous_turn'])
        if isinstance(trimmed.get('prior_target_turns'), list):
            trimmed['prior_target_turns'] = [_trim_turn_summary(item) for item in trimmed['prior_target_turns']]
        request['object_context'] = trimmed
    if isinstance(route, dict):
        request['component_route'] = {
            k: route[k] for k in ('route', 'target', 'target_roles', 'reason', 'source_view', 'package_purpose')
            if k in route
        }
    if candidate_choices:
        request['candidate_choices'] = candidate_choices
    if (route or {}).get('route') != 'package_geometry':
        request.pop('package_geometry', None)
    request.pop('catalog', None)
    return request
