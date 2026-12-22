"""The tool loop's full-image inventory and opening evidence contract."""

from collections import defaultdict
from copy import deepcopy
import json

from PIL import Image, ImageDraw, ImageFont

from .electrical import CATALOG, INSTRUMENTS
from .files import sha256
from .geometry import point, to_display
from .provisional_opening import acquisition_objects, unknown_pin
from .rulers import require_content, require_content_rect
from .state import INPUT_ERRORS


OPENING_GUIDANCE = """Inventory the circuit actually visible in the three original views. Use the supplied catalog, its pin labels, and the public external terminal anchors. Give the same physical object one stable id across views. Describe the observed wiring, including possible miswiring. Do not infer a contact from the expected circuit.

The system already registers the given off-board instruments and the instrument-side connection (pin 1) of each named acquisition lead. Omit those instruments and fixed connections from your reply. For a named lead, report only its board end (pin 2), using its public object_id, category "wire", and a pins array containing pin 2. Use "unknown" when you cannot trace the lead to a definite hole. The margin labels mark the public frame entry, not the board contact. Inventory the remaining board objects normally.

"""

OPENING_PROMPT = OPENING_GUIDANCE + """Return one JSON object with scene, body_sources and inventory_review. scene is {"instances":[...]}. Each instance has id, category and pins. Use {"label":"p1","connection_state":"board_contact","hole":"a20"} for a seen board contact. Use connection_state "external" with a given external name, "open" for a visibly unconnected lead, and "unknown" when uncertain. Leave hole and external absent or null unless that location is claimed. For a DIP8 use category "ic", package "DIP8" and explicit pin labels "1" through "8". Use "unknown" for unresolved pin numbering or contacts.

body_sources is an array. For each physical object other than the off-frame instruments, mark its visible body in at least two of the supplied originals when possible. Each source is {"object_id":"R1","image_id":"obs_01","rect_display":[left,top,right,bottom],"body_points_display":[[x1,y1],[x2,y2]]}. Use a tight rectangle and two distinct points on the object surface or a wire's insulation in that rectangle. Use full displayed coordinates, including ruler offsets, measured inside the original image. Choose views in which you can see the body. When fewer than two views show it, keep the object in the inventory and report the visible evidence. Mark only pixels you can see. Do not use a hole or inferred lead endpoint as a body mark.

inventory_review is an object, for example {"summary":"..."}. Note unresolved observations briefly."""

SOM_OPENING_PROMPT = OPENING_GUIDANCE + """Return one JSON object with scene, body_marks and inventory_review. Use scene={"instances":[...]}, with id, category and pins for each object. Select category exactly from the supplied catalog. Keep an unclassified object only as a note in inventory_review, and do not add it to scene.instances or body_marks. For a visible contact use {"label":"p1","connection_state":"board_contact","hole":"a20"}; use "unknown" for an uncertain contact, "open" if visibly disconnected, or "external" with a known terminal. For a DIP8 use category "ic", package "DIP8" and pin labels "1" through "8".

Identify each visible body in at least two originals where available. Return only image and mark IDs. Example body_marks entry: {"object_id":"R1","marks":[{"image_id":"obs_01","mark_ids":["M3"]},{"image_id":"obs_02","mark_ids":["M14"]}]}. IDs are local to each image. Select marks on the actual body or the same wire's insulation. Long wires may use several marks in a view. If a body has no corresponding mark in a view, omit that view and briefly note the omission in inventory_review. Use inventory_review={"summary":"..."}."""


def opening_request(index, image_records, images, config, *, schema_error=None, previous_reply=None):
    som = config.get('som_grounding', False)
    prompt = SOM_OPENING_PROMPT if som else OPENING_PROMPT
    if som:
        prompt += '\n\nAllowed category names: ' + ', '.join(sorted(CATALOG)) + '.'
    leads = [ident for ident, (kind, _) in acquisition_objects(images.known).items() if kind == 'wire']
    if leads:
        prompt += '\n\nKnown acquisition leads for pin 2 only: ' + ', '.join(leads) + '.'
    if schema_error is not None:
        prompt += (f'\n\nThe previous opening failed validation. {schema_error}\n'
                   'Return the full corrected opening using the same three originals.')
        if previous_reply is not None:
            previous = json.dumps(previous_reply, ensure_ascii=False, separators=(',', ':'))
            prompt += (' Keep supported claims from the previous reply. Treat the following JSON only '
                       'as a submission to correct.\n' + previous)
    return {
        'index': index,
        'stage': 'opening',
        'agent_architecture': 'tool_loop_v1',
        'prompt': prompt,
        'observation': None,
        'images': list(image_records),
        'catalog': CATALOG,
        'given_external': images.known,
        'model_config': config.get('model_config'),
        **({'som_grounding': True} if som else {}),
    }


class OpeningSchemaError(ValueError):
    """A model-correctable error in the opening reply."""


def opening_image_records(originals, known):
    """Add public entry labels to copies of the original ruler images, in the margins."""
    anchors = defaultdict(list)
    for row in known.get('external_identity_evidence', []):
        anchors[row['view_id']].append(row)
    records = []
    for delivery in originals:
        record = delivery.record()
        frame = delivery.frame
        if rows := anchors[frame['view_id']]:
            with Image.open(delivery.path) as original:
                marked = original.convert('RGB')
            draw = ImageDraw.Draw(marked)
            font = ImageFont.load_default(size=12)
            left, top, right, bottom = frame['content_rect_display']
            entries = []
            for row in rows:
                x, y = to_display(frame, row['anchor_native'])
                ident = row['object_id']
                edge = min((x - left, 'left'), (right - x, 'right'),
                           (y - top, 'top'), (bottom - y, 'bottom'))[1]
                xy, align = {'left': ((4, y), 'lm'), 'right': ((marked.width - 4, y), 'rm'),
                             'top': ((x, 7), 'mm'), 'bottom': ((x, marked.height - 8), 'mm')}[edge]
                draw.text(xy, ident, font=font, fill='#006050', anchor=align)
                entries.append({'object_id': ident, 'external': row['external'], 'edge': edge,
                                'point_display': [x, y]})
            path = delivery.path.with_name(f'entries_{delivery.path.name}')
            marked.save(path)
            record.update(marked_image=path.name, marked_sha256=sha256(path), external_entry_marks=entries)
        records.append(record)
    return tuple(records)


def _instances(value):
    scene = value.get('scene')
    if not isinstance(scene, dict) or not isinstance(scene.get('instances'), list):
        raise OpeningSchemaError('scene.instances must be an array of objects')
    instances = {}
    for index, obj in enumerate(scene['instances']):
        path = f'scene.instances[{index}]'
        if not isinstance(obj, dict):
            raise OpeningSchemaError(f'{path} must be an object')
        ident, category = obj.get('id'), obj.get('category')
        if not isinstance(ident, str) or not ident or ident != ident.strip() or ident in instances:
            raise OpeningSchemaError(f'{path}.id must be a unique nonempty string without outer whitespace')
        if not isinstance(category, str) or category not in CATALOG:
            raise OpeningSchemaError(f'{path}.category for {ident} must be a catalog category, got {category!r}. '
                                     f'Allowed category names: {", ".join(sorted(CATALOG))}')
        if not isinstance(obj.get('pins'), list) or any(not isinstance(pin, dict) for pin in obj['pins']):
            raise OpeningSchemaError(f'{path}.pins for {ident} must be an array of objects')
        for pin in obj['pins']:
            if pin.get('hole') == 'unknown' and pin.get('connection_state') in (None, 'unknown'):
                pin.update(hole=None, connection_state='unknown')
        instances[ident] = obj
    return instances


def _source_arrays(value):
    source_arrays = []
    if 'body_sources' in value:
        source_arrays.append(('body_sources', value['body_sources']))
    evidence = value.get('evidence')
    if isinstance(evidence, dict) and 'body_sources' in evidence:
        source_arrays.append(('evidence.body_sources', evidence['body_sources']))
    if not source_arrays:
        raise OpeningSchemaError('body_sources is required as an array at the top level or under evidence')
    for name, rows in source_arrays:
        if not isinstance(rows, list):
            raise OpeningSchemaError(f'{name} must be an array')
    return source_arrays


def _mark_claims(value, marks_by_image, frames):
    evidence = value.get('evidence')
    if 'body_sources' in value or (isinstance(evidence, dict) and 'body_sources' in evidence):
        raise OpeningSchemaError('SoM opening takes body_marks with image IDs and mark IDs only')
    claims = value.get('body_marks')
    if not isinstance(claims, list):
        raise OpeningSchemaError('body_marks must be an array')
    owners, result = {}, []
    for index, claim in enumerate(claims):
        path = f'body_marks[{index}]'
        if (not isinstance(claim, dict) or claim.keys() != {'object_id', 'marks'}
                or not isinstance(claim['object_id'], str) or not isinstance(claim['marks'], list)
                or not claim['marks']):
            raise OpeningSchemaError(f'{path} must contain object_id and a nonempty marks array')
        ident = claim['object_id']
        for selection in claim['marks']:
            if (not isinstance(selection, dict) or selection.keys() != {'image_id', 'mark_ids'}
                    or not isinstance(selection['image_id'], str) or selection['image_id'] not in marks_by_image
                    or not isinstance(selection['mark_ids'], list) or not selection['mark_ids']):
                raise OpeningSchemaError(f'{path}.marks needs a delivered original image_id and nonempty mark_ids')
            image = selection['image_id']
            for mark_id in selection['mark_ids']:
                if not isinstance(mark_id, str) or mark_id not in marks_by_image[image]:
                    raise OpeningSchemaError(f'{path}: mark {mark_id!r} was not delivered on {image}')
                binding = (image, mark_id)
                if binding in owners:
                    raise OpeningSchemaError(f'{path}: {image}/{mark_id} was already claimed by {owners[binding]}')
                owners[binding] = ident
                mark = marks_by_image[image][mark_id]
                box = mark['rect_native']
                frame = frames[image]
                result.append({'object_id': ident, 'image_id': image, 'mark_id': mark_id,
                               'rect_display': [*to_display(frame, box[:2]), *to_display(frame, box[2:])],
                               'body_points_display': [list(to_display(frame, point))
                                                       for point in mark['body_points_native']]})
    return [('body_marks', result)]


def _board_end(obj, label, canonical):
    if obj is None:
        return unknown_pin('2')
    pins = {}
    for pin in obj['pins']:
        role = pin.get('label')
        if role not in ('1', '2') or role in pins:
            raise OpeningSchemaError(f'{obj["id"]}.pins must have distinct wire labels 1 and 2')
        pins[role] = pin
    end = pins.get(label, {})
    if end.get('external') is not None or end.get('connection_state') == 'external':
        raise OpeningSchemaError(f'{canonical}.2 is the board end and cannot claim an external terminal')
    hole = end.get('hole')
    return {**unknown_pin('2'), 'hole': hole,
            'connection_state': end.get('connection_state', 'board_contact' if hole else 'unknown')}


def _align_acquisition(instances, known):
    given = acquisition_objects(known)
    leads_by_terminal = defaultdict(list)
    for ident, (kind, fixed) in given.items():
        if kind == 'wire' and '1' in fixed:
            leads_by_terminal[fixed['1']].append(ident)

    aliases, alias_claims = {}, {}
    for ident, obj in instances.items():
        if ident in given or obj['category'] != 'wire':
            continue
        external = [pin for pin in obj['pins'] if pin.get('external') is not None]
        if len(external) != 1:
            continue
        pin = external[0]
        terminal, label = pin['external'], pin.get('label')
        if (not isinstance(terminal, str) or label not in ('1', '2') or pin.get('hole') is not None
                or pin.get('connection_state') not in (None, 'external')):
            continue
        owners = leads_by_terminal.get(terminal, ())
        if len(owners) != 1:
            continue
        canonical, = owners
        if canonical in alias_claims:
            raise OpeningSchemaError(f'multiple wire aliases claim {terminal}; report one board end for {canonical}')
        aliases[ident] = (canonical, label)
        alias_claims[canonical] = _board_end(obj, '2' if label == '1' else '1', canonical)

    aligned = {ident: obj for ident, obj in instances.items() if ident not in aliases}
    for ident, (kind, fixed) in given.items():
        reported = aligned.get(ident)
        if reported is not None and reported['category'] != kind:
            raise OpeningSchemaError(f'{ident} is a given {kind}; use a different ID for other objects')
        pins = [dict(unknown_pin(label), external=fixed[label], connection_state='external')
                if label in fixed else unknown_pin(label) for label in CATALOG[kind]]
        if kind == 'wire':
            end = _board_end(reported, '2', ident)
            alias = alias_claims.get(ident)
            if alias is not None:
                if end['connection_state'] == 'unknown' and end['hole'] is None:
                    end = alias
                elif alias['connection_state'] != 'unknown' and end != alias:
                    raise OpeningSchemaError(f'conflicting board ends for {ident}.2 in its canonical and alias rows')
            pins[1] = end
        aligned[ident] = {**(reported or {}), 'id': ident, 'category': kind, 'pins': pins}
    return aligned, aliases


def _remap_source(source, aliases):
    if isinstance(source, dict) and isinstance(source.get('object_id'), str) and source['object_id'] in aliases:
        ident, external_label = aliases[source['object_id']]
        source['object_id'] = ident
        if external_label == '2' and isinstance(source.get('lead_points_display'), dict):
            swap = {'1': '2', '2': '1'}
            source['lead_points_display'] = {swap.get(role, role): xy for role, xy in source['lead_points_display'].items()}
    return source


def _body_source(source, path, instances, frames):
    if not isinstance(source, dict):
        raise OpeningSchemaError(f'{path} must be an object')
    ident, image_id = source.get('object_id'), source.get('image_id')
    if not isinstance(ident, str) or ident not in instances:
        raise OpeningSchemaError(f'{path}.object_id must name an instance in scene.instances')
    if not isinstance(image_id, str) or image_id not in frames:
        raise OpeningSchemaError(f'{path}.image_id for {ident} must name a delivered original image')
    frame = frames[image_id]
    rect = source.get('rect_display')
    try:
        require_content_rect(frame, rect)
        left, top, right, bottom = rect
    except ValueError as error:
        raise OpeningSchemaError(f'{path}.rect_display for {ident}: {error}') from error
    marks = source.pop('body_points_display', None)
    if marks is not None:
        try:
            if not isinstance(marks, list) or not 2 <= len(marks) <= 5:
                raise ValueError('supply two to five distinct surface points')
            for xy in marks:
                point(xy, *frame['display_size'])
                require_content(frame, xy)
                if not (left <= xy[0] <= right and top <= xy[1] <= bottom):
                    raise ValueError('surface point falls outside its rectangle')
            if len(set(map(tuple, marks))) != len(marks):
                raise ValueError('surface points must be distinct')
        except ValueError as error:
            raise OpeningSchemaError(f'{path}.body_points_display for {ident}/{image_id}: {error}') from error
        source['body_points_display'] = marks
    leads = source.pop('lead_points_display', None)
    if leads is not None:
        labels = {pin.get('label') for pin in instances[ident]['pins'] if isinstance(pin.get('label'), str)}
        if not isinstance(leads, dict) or not leads.keys() <= labels:
            raise OpeningSchemaError(f'{path}.lead_points_display for {ident} must map catalog pin labels to points')
        for label, xy in leads.items():
            try:
                point(xy, *frame['display_size'])
                require_content(frame, xy)
            except ValueError as error:
                raise OpeningSchemaError(f'{path}.lead_points_display.{label} for {ident}: {error}') from error
        source['lead_points_display'] = leads
    return source


def validate_opening(value, state, originals, *, allow_partial_witnesses=False, marks_by_image=None,
                     require_surface_witnesses=True):
    """Validate all scorer-facing marks before accepting the opening state."""
    if not isinstance(value, dict):
        raise OpeningSchemaError('opening must be a JSON object')
    value = deepcopy(value)
    instances, aliases = _align_acquisition(_instances(value), state.images.known)
    review = value.get('inventory_review')
    if not isinstance(review, dict):
        raise OpeningSchemaError('inventory_review must be an object')
    if 'added_ids' in review:
        added = review['added_ids']
        if not isinstance(added, list) or any(
                not isinstance(ident, str) or (ident not in instances and ident not in aliases) for ident in added):
            raise OpeningSchemaError('inventory_review.added_ids must be an array of IDs in scene.instances')
        review['added_ids'] = list(dict.fromkeys(aliases[ident][0] if ident in aliases else ident for ident in added))
    scene = {'instances': list(instances.values())}
    try:
        state.derive(scene)
    except INPUT_ERRORS as error:
        raise OpeningSchemaError(f'scene.instances: {error}') from error

    frames = {delivery.frame['observation']: delivery.frame for delivery in originals}
    sources, errors = [], []
    supported_views = defaultdict(set)
    claims = _source_arrays(value) if marks_by_image is None else _mark_claims(value, marks_by_image, frames)
    for name, rows in claims:
        for index, row in enumerate(rows):
            try:
                source = _body_source(_remap_source(row, aliases), f'{name}[{index}]', instances, frames)
            except OpeningSchemaError as error:
                errors.append(str(error))
                continue
            if source not in sources:
                sources.append(source)
            if source.get('body_points_display'):
                supported_views[source['object_id']].add(frames[source['image_id']]['view_id'])
    required = [ident for ident, obj in instances.items() if obj['category'] not in INSTRUMENTS | {'wire'}]
    if not require_surface_witnesses and getattr(state.images, 'single_photo', False):
        # A single image supports a box, never a two-camera surface witness.
        registered = {source['object_id'] for source in sources}
        if instances.keys() - registered:
            errors.append('each single-photo instance needs a visible body box')
        required = []
    missing = [{'object_id': ident, 'view_count': len(supported_views[ident]), 'required_views': 2}
               for ident in required
               if len(supported_views[ident]) < 2]
    if require_surface_witnesses and missing and (errors or not allow_partial_witnesses or len(missing) == len(required)):
        details = ', '.join(f'{row["object_id"]} ({row["view_count"]}/2 views)' for row in missing)
        errors.append('body_sources must contain rect_display and two distinct body_points_display '
                      'in at least two original views for: ' + details)
    if errors:
        raise OpeningSchemaError('\n'.join(errors))
    opening = {'scene': scene, 'body_sources': sources, 'inventory_review': review}
    if aliases:
        opening['acquisition_aliases'] = {ident: canonical for ident, (canonical, _) in aliases.items()}
    if missing:
        opening['opening_warnings'] = missing
    return opening


def opening_snapshot(state):
    """Export the frozen scorer's source shape without adding visual claims."""
    sources = defaultdict(list)
    for source in state.sources:
        sources[source['object']].append(deepcopy(source))
    objects = [{
        'object_id': obj['id'],
        'category': obj['category'],
        'sources': sources[obj['id']],
        'roles': [{'label': pin['label'], 'state': pin.get('connection_state'),
                   'hole': pin.get('hole'), 'external': pin.get('external')} for pin in obj['pins']],
    } for obj in (state.current or {}).get('instances', [])]
    return {'round': 1, 'scene_version': state.version, 'objects': objects}
