"""An explicit, original-image contact read shared by all comparison arms.

This prepares an opening proposal only. The executor remains the sole state writer.
"""

from copy import deepcopy


PROMPT = '''Read the board-side hole of every pin in contact_inventory using these original
images. They show the SAME board. The inventory and public external connections have
already been registered. Do not add objects, change IDs, or change external terminals.
Assume board-side leads are inserted; determine which hole each lead belongs to.
Use the overhead view first and the other originals only if needed. Do not infer wiring
from the expected circuit. Copy actual hole names, including main-board holes such as
a20 or j32 and rail holes such as top-3 or bot+6. External leads may end in either area.
Return {"contacts":{"R1":{"p1":"a20","p2":"unknown"},"input":{"2":"j32"}}}.
Include all listed board-side pins. Use "unknown" for a hole or pin assignment you
cannot determine. Do not report pixels, tool actions, body locations, or explanations.
This is the initial prediction shared by Direct, Fixed and Active, before any local
inspection. Unknown predictions and visible mistakes remain available for later review.'''


def blank_contacts(opening):
    proposal = deepcopy(opening)
    for obj in proposal['scene']['instances']:
        for pin in obj['pins']:
            if not pin.get('external'):
                pin.update(hole=None, external=None, connection_state='unknown')
    return proposal


PHOTO_PROMPT = """Read each registered contact on the single original obs_01. Use the ID tags to follow
the actual metal leads to their insertion holes, even for unexpected wiring. Do not change the inventory.
Use the outside rulers. Main rows are a through j from top to bottom, indexed 0..62 from left to right.
Power rails from top to bottom are top-, top+, bot-, bot+, each indexed 0..49 independently.
Report "open" only for a visibly loose end, "unknown" for insufficient evidence. Return all listed pins as
{"contacts":{"R1":{"p1":"b36","p2":"unknown"},"W1":{"1":"j40","2":"top-34"}}}. Use no other fields."""


def contact_request(index, opening, records, model_config, *, errors=None, single_photo=False):
    inventory = [
        {'object_id': obj['id'], 'category': obj['category'],
         'pins': [pin['label'] for pin in obj['pins'] if not pin.get('external')]}
        for obj in opening['scene']['instances']
        if any(not pin.get('external') for pin in obj['pins'])
    ]
    request = {'index': index, 'stage': 'opening', 'agent_architecture': 'tool_loop_v1',
               'instance_opening_task': 'initial_contacts', 'prompt': PHOTO_PROMPT if single_photo else PROMPT,
               'images': list(records), 'contact_inventory': inventory, 'model_config': model_config}
    if errors:
        request['contact_errors'] = errors
        request['retained_contacts'] = {
            obj['id']: {pin['label']: pin.get('hole') or ('open' if pin.get('connection_state') == 'open' else 'unknown') for pin in obj['pins']
                        if not pin.get('external')}
            for obj in opening['scene']['instances'] if any(not pin.get('external') for pin in obj['pins'])}
        request['prompt'] += ('\nRepair only the listed errors or omitted pins. Valid earlier values are retained. '
                              'Do not change a visual choice merely because another field was malformed.')
    return request


def merge_contacts(opening, reply, board, *, previous_claims=(), allow_open=False):
    """Keep independently valid pin predictions; never infer an invalid field."""
    if not isinstance(reply, dict) or set(reply) != {'contacts'} or not isinstance(reply['contacts'], dict):
        raise ValueError('expected {"contacts": {object_id: {pin: hole_name_or_unknown}}}')
    proposal = deepcopy(opening)
    objects = {obj['id']: obj for obj in proposal['scene']['instances']}
    claimed = set(previous_claims)
    errors = []
    for ident, row in reply['contacts'].items():
        if ident not in objects or not isinstance(row, dict):
            errors.append({'object_id': ident, 'error': 'use a registered object ID and a pin map'})
            continue
        pins = {pin['label']: pin for pin in objects[ident]['pins'] if not pin.get('external')}
        for label, hole in row.items():
            if label not in pins:
                errors.append({'object_id': ident, 'pin': label,
                               'error': 'not an editable board-side pin', 'allowed_pins': sorted(pins)})
                continue
            if allow_open and hole == 'open':
                pins[label].update(hole=None, external=None, connection_state='open')
                claimed.add((ident, label))
                continue
            if hole is not None and (not isinstance(hole, str) or (hole != 'unknown' and hole not in board)):
                errors.append({'object_id': ident, 'pin': label,
                               'error': 'use a public hole name or unknown', 'received': hole})
                continue
            pin = pins[label]
            pin.update(hole=None if hole in (None, 'unknown') else hole, external=None,
                       connection_state='unknown' if hole in (None, 'unknown') else 'board_contact')
            claimed.add((ident, label))
    missing = [{'object_id': ident, 'pin': pin['label'], 'error': 'pin was omitted; report a hole or unknown'}
               for ident, obj in objects.items() for pin in obj['pins']
               if not pin.get('external') and (ident, pin['label']) not in claimed]
    return proposal, errors + missing, claimed
