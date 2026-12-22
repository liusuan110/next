"""The single-action protocol shared by local readers and chat providers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .reader_encoding import decode_model_reply


ARCHITECTURE = 'tool_loop_v1'
SOM = 'som'

_STRING = {'type': 'string'}
_POINT = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2}
_RECT = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}
_POINTS = {'type': 'array', 'items': _POINT, 'minItems': 1}
_FOCUS_POINTS = {'anyOf': [_POINT, _POINTS, {'type': 'object', 'minProperties': 1,
                                          'additionalProperties': {'anyOf': [_POINT, _POINTS]}}]}


def _object(properties, required=()):
    return {'type': 'object', 'properties': properties, 'required': list(required),
            'additionalProperties': False}


_CONTACT = {'object_id': _STRING, 'pin': _STRING, 'image_id': _STRING,
            'choice_id': _STRING, 'entry_px': _POINT}
_EDIT = _object({**_CONTACT, 'hole_id': _STRING, 'state': {'enum': ['open', 'unknown', 'external']},
                 'terminal': _STRING}, ('object_id', 'pin'))
_OBSERVATION = _object({**_CONTACT, 'lead_px': _POINT, 'status': {'enum': ['supported', 'uncertain']}},
                       ('object_id', 'pin'))

_TOOLS = {
    'inspect_region': ('Magnify a calibrated image region for the target objects.',
                       _object({'view_id': _STRING, 'rect_native': _RECT,
                                'target_ids': {'type': 'array', 'items': _STRING}, 'paired': {'type': 'boolean'}},
                               ('view_id', 'rect_native', 'target_ids'))),
    'show_pin_candidates': ('Show lettered hole candidates near native focus points on a calibrated crop.',
                            _object({'object_id': _STRING, 'view_id': _STRING, 'rect_native': _RECT,
                                     'focus_points': _FOCUS_POINTS},
                                    ('object_id', 'view_id', 'rect_native', 'focus_points'))),
    'inspect_package_pose': ('Show an unconfirmed package pose and pin-projection guide.',
                             _object({'object_id': _STRING}, ('object_id',))),
    'commit_contacts': ('Confirm contact edits, or retract contact claims by setting state to unknown.',
                        _object({'edits': {'type': 'array', 'items': _EDIT},
                                 'observations': {'type': 'array', 'items': _OBSERVATION}}, ('edits', 'observations'))),
    'finish': ('Finish the run and compile its current scene.', _object({})),
}

_SIGNATURES = {
    'inspect_region': 'inspect_region(view_id, rect_native, target_ids, paired=false)',
    'show_pin_candidates': 'show_pin_candidates(object_id, view_id, rect_native, focus_points)',
    'inspect_package_pose': 'inspect_package_pose(object_id)',
    'commit_contacts': 'commit_contacts(edits, observations)',
    'finish': 'finish()',
}

_SOM_EDIT = _object({key: value for key, value in _EDIT['properties'].items()
                     if key not in {'entry_px', 'hole_id'}}, ('object_id', 'pin'))
_SOM_HOLE_EDIT = _object({**_SOM_EDIT['properties'], 'hole_id': _STRING}, ('object_id', 'pin'))
_SOM_HOLE_COMMIT = _object({'edits': {'type': 'array', 'items': _SOM_HOLE_EDIT}}, ('edits',))
_SOM_TOOLS = {
    'inspect_marked_holes': ('Crop around an object or within an inclusive board window and label projected holes.',
                             _object({'view_id': _STRING, 'object_id': _STRING, 'pin': _STRING,
                                      'paired': {'type': 'boolean'},
                                      'window': {'anyOf': [
                                          _object({'row': _STRING, 'cols': {'type': 'array',
                                              'items': {'type': 'integer'}, 'minItems': 2, 'maxItems': 2}}, ('row', 'cols')),
                                          _RECT]}},
                                     ('view_id', 'object_id'))),
    'inspect_package_pose': _TOOLS['inspect_package_pose'],
    'commit_contacts': (_TOOLS['commit_contacts'][0], _object({'edits': {'type': 'array', 'items': _SOM_EDIT}}, ('edits',))),
    'finish': _TOOLS['finish'],
    'skip_object': ('Leave the unresolved pins of the current object unknown.',
                    _object({'reason': _STRING}, ('reason',))),
}
_GROUP_HOLES = _object({**_SOM_TOOLS['inspect_marked_holes'][1]['properties'],
                       'target_ids': {'type': 'array', 'items': _STRING, 'minItems': 2,
                                      'maxItems': 3, 'uniqueItems': True}}, ('view_id',))


@dataclass(frozen=True)
class ToolPolicy:
    mode: str
    max_steps: int
    fixed_view: str | None
    transport: str
    require_choice_lead: bool
    allow_hole_projection: bool
    review_interface: str = 'pixel'
    som_grounding: bool = False
    instance_opening: bool = False
    assume_board_inserted: bool = False
    sequential_review: bool = False
    max_review_attempts: int = 0
    recovery_policy: str = 'legacy'
    opening_contacts: bool = False
    identity_repair: bool = False
    passive_review: str = 'legacy'
    global_review: bool = False
    evidence_hypotheses: bool = False
    evidence_graph: bool = False
    terminal_review: bool = False

    @classmethod
    def from_config(cls, config):
        mode = config['mode']
        steps = config.get('max_tool_steps', 0)
        if (mode not in ('direct', 'fixed', 'active') or type(steps) is not int or steps < 0
                or (mode == 'direct') != (steps == 0)):
            raise ValueError('tool_loop_v1 requires direct with max_tool_steps=0 or fixed/active with a positive budget')
        view = config.get('fixed_review_view', 'v05') if mode == 'fixed' else None
        if mode == 'fixed' and (not isinstance(view, str) or not view):
            raise ValueError('fixed_review_view must name a camera')
        transport = config.get('tool_transport', 'json')
        if transport not in ('json', 'native'):
            raise ValueError('tool_transport must be json or native')
        lead, projection = config.get('require_choice_lead', False), config.get('allow_hole_projection', True)
        if type(lead) is not bool or type(projection) is not bool:
            raise ValueError('require_choice_lead and allow_hole_projection must be booleans')
        som_grounding = config.get('som_grounding', False)
        if type(som_grounding) is not bool:
            raise ValueError('som_grounding must be boolean')
        instance_opening = config.get('instance_opening', False)
        if type(instance_opening) is not bool or (instance_opening and som_grounding):
            raise ValueError('instance_opening must be boolean and uses a separate protocol from som_grounding')
        interface = config.get('review_interface', SOM if som_grounding else 'pixel')
        if interface not in ('pixel', SOM):
            raise ValueError('review_interface must be pixel or som')
        if som_grounding and interface != SOM:
            raise ValueError('som_grounding requires the som review interface')
        if interface == SOM and lead:
            raise ValueError('the SoM review interface uses image-scoped choices without lead_px')
        assumed = config.get('assume_board_inserted', instance_opening)
        if type(assumed) is not bool:
            raise ValueError('assume_board_inserted must be boolean')
        recovery = config.get('recovery_policy', 'legacy')
        if recovery not in ('legacy', 'evidence_v2'):
            raise ValueError('recovery_policy must be legacy or evidence_v2')
        eligible = (mode == 'active' or (mode == 'fixed' and recovery == 'evidence_v2')) and assumed and interface == SOM
        sequential = config.get('sequential_review', instance_opening and eligible)
        if type(sequential) is not bool or (sequential and not eligible):
            raise ValueError('sequential_review requires Active SoM, or evidence_v2 Fixed SoM, with assume_board_inserted')
        attempts = config.get('max_review_attempts', steps + 3 if sequential else steps)
        if type(attempts) is not int or attempts < steps:
            raise ValueError('max_review_attempts must be at least max_tool_steps')
        if recovery == 'evidence_v2' and mode != 'direct' and not sequential:
            raise ValueError('evidence_v2 review requires sequential_review')
        initial = config.get('opening_contacts', False)
        if type(initial) is not bool or (initial and not instance_opening):
            raise ValueError('opening_contacts requires instance_opening and must be boolean')
        identity = config.get('identity_repair', False)
        if type(identity) is not bool or (identity and (not instance_opening or recovery != 'evidence_v2')):
            raise ValueError('identity_repair requires evidence_v2 instance_opening and must be boolean')
        passive = config.get('passive_review', 'legacy')
        if passive not in ('legacy', 'pair_control', 'blind_pair', 'blind_end', 'blind_active'):
            raise ValueError('unknown passive_review mode')
        if passive != 'legacy' and not (mode == 'active' and recovery == 'evidence_v2' and sequential
                                         and initial and projection and transport == 'json'):
            raise ValueError('passive_review requires Active evidence_v2, sequential opening contacts and JSON named holes')
        targets = config.get('passive_review_targets')
        if targets is not None and (passive == 'legacy' or not isinstance(targets, list) or not targets
                                    or any(not isinstance(ident, str) or not ident for ident in targets)
                                    or len(set(targets)) != len(targets)):
            raise ValueError('passive_review_targets requires a nonempty list of distinct object IDs in passive_review')
        if 'review_topology_hint' in config:
            if passive != 'blind_active':
                raise ValueError('review_topology_hint requires blind_active review')
            from .contact_review import review_priority
            review_priority(config['review_topology_hint'])
        global_review = config.get('global_review', False)
        if type(global_review) is not bool or (global_review and passive != 'blind_active'):
            raise ValueError('global_review requires blind_active review')
        hypotheses = config.get('evidence_hypotheses', False)
        if type(hypotheses) is not bool or (hypotheses and not global_review):
            raise ValueError('evidence_hypotheses requires global_review')
        evidence_graph = config.get('evidence_graph', False)
        if type(evidence_graph) is not bool or (evidence_graph and not hypotheses):
            raise ValueError('evidence_graph requires evidence_hypotheses')
        terminals = config.get('terminal_review', False)
        if type(terminals) is not bool or (terminals and not evidence_graph):
            raise ValueError('terminal_review requires evidence_graph')
        for key in ('fixed_schedule', 'disable_registration', 'disable_spatial_review', 'formal_trace', 'single_call'):
            if key in config and type(config[key]) is not bool:
                raise ValueError(f'{key} must be boolean')
        if config.get('single_call') and (mode != 'direct' or instance_opening):
            raise ValueError('single_call requires a one-shot direct reader')
        if any(config.get(key) for key in ('fixed_schedule', 'disable_registration', 'disable_spatial_review')):
            if not (evidence_graph and instance_opening and initial and mode == 'active' and assumed):
                raise ValueError('formal interventions require the registered active chain')
        return cls(mode, steps, view, transport, lead, projection, interface, som_grounding, instance_opening, assumed,
                   sequential, attempts, recovery, initial, identity, passive, global_review, hypotheses, evidence_graph,
                   terminals)

    @property
    def direct_hole_commits(self):
        return self.assume_board_inserted and self.allow_hole_projection and self.review_interface == SOM

    @property
    def tools(self):
        if self.mode == 'direct':
            return ()
        tools = _SOM_TOOLS if self.review_interface == SOM else _TOOLS
        return tuple(name for name in tools if name != 'skip_object'
                     and (self.mode == 'active' or name != 'inspect_package_pose'))

    @property
    def grouped_hole_inspection(self):
        return self.mode == 'active' and self.instance_opening and self.review_interface == SOM

    def review_prompt(self, *, primary_view=None):
        if self.assume_board_inserted:
            return self._hole_review_prompt(primary_view)
        primary = (f'Start with overhead view {primary_view}. If the lead and actual insertion are clear from '
                   'overhead, commit using that evidence. Use a single overhead crop if more detail is needed. '
                   'Request a side view or paired=true only for a specific contact that remains obscured, '
                   'ambiguous between adjacent holes, or hard to link to its object from overhead. '
                   if primary_view is not None else '')
        if self.review_interface == SOM:
            guides = ('inspect_marked_holes can mark passive leads, probe tips and external wire ends with colored '
                      'ticks. proposal.choice_ids are suggestions. Check pending_guided_contacts before asking for '
                      'another crop. One commit_contacts can include supported pins for several targets, each '
                      'with its own image ID. Keep one step to commit. If a pin is still obscured, use '
                      'proposal.suggested_side_view to see it from the side. '
                      'mouth_views_by_choice reports where geometry found the mouth. jacket_views_by_choice '
                      'locates insulation only. If the tool includes a side crop for an unseen jacket end, '
                      'check that crop for its actual entry. A hidden entry is unknown; use open for a visible '
                      'free metal tip. Cite only images delivered in review. '
                      if primary_view is not None else '')
            grouped = ('Save review steps by inspecting two or three nearby objects at once. Call '
                       'inspect_marked_holes with view_id and target_ids for one shared crop. '
                       'Use each object’s own choices in target_observations. Request paired=true only if '
                       'the primary crop leaves a contact ambiguous. Use object_id for pin or window. '
                       if self.grouped_hole_inspection else '')
            return primary + grouped + guides + self._som_review_prompt()
        signatures = ', '.join(_SIGNATURES[name] for name in self.tools)
        package = ('For npn, ic, or potentiometer pins whose contact or orientation is unclear from overhead, '
                   'call inspect_package_pose(object_id). ' if primary_view is not None else
                   'For unresolved npn, ic, or potentiometer pins, start with inspect_package_pose(object_id). ')
        return (
            primary + 'Verify actual contacts using the delivered images. Keep uncertain contacts unknown. '
            'Choose exactly one action per reply. For JSON use {"action":"tool_name","arguments":{...}}. '
            f'Available actions are {signatures}. '
            + (f'Use only {self.fixed_view} with paired=false. ' if self.fixed_view else
               'Use paired=true for a complementary view when useful. ')
            + (package + 'It delivers oblique package guides, lettered hole candidates when available, and seating '
               'geometry for potentiometers. Use these together to trace the lead and identify its actual hole. '
               'For ambiguous adjacent holes, use show_pin_candidates, then confirm the matching ring [A] or [B] '
               'by its choice_id ("A" or "B") and image_id. Avoid consecutive minor inspect_region adjustments '
               'for the same object. Switch to a different view or a more specific tool. '
               if self.mode == 'active' else '')
            + 'Use native [left,top,right,bottom] for crops. For focus_points use a native [x,y] pair, a list of '
            'pairs, or either form keyed by pin. '
            'Use full displayed [x,y] for entry_px and lead_px. Lettered choices are scoped to their image. '
            'Guides and poses are hypotheses. Inspect the actual lead and seating before committing. '
            + ('For hidden pin mouths, if inspect_package_pose reports housing_seating.status == '
               '"seated_geometry_supported", hole_conflicts is empty, and the nominal_holes do not conflict '
               'with existing contacts or other visible evidence, you may commit those nominal_holes from the '
               'seated fit. Use hole_id and cite a delivered image_id containing the projected hole. '
               if self.mode == 'active' and self.allow_hole_projection else '')
            + 'If hole_conflicts is nonempty, use an observation tool to check the listed leads, then correct '
            'their holes or retract uncertain contacts with state "unknown". '
            'rejected_hole_conflicts records earlier rejected proposals. Do not resubmit both endpoints '
            'for the same physical hole. Each wire must be traced to its own hole. '
            'Use unresolved_pins to choose the next contacts to check. Use the images and mappings in '
            'latest_observation and recent_tool_observations before asking for another crop. '
            'Reserve a step to commit supported contacts before finishing. '
            'Each edit names object_id and pin and one of choice_id, hole_id, entry_px, or state. '
            'Use image_id for a choice, hole or pixel. A physical observation may include object_id, pin, image_id, '
            'entry_px, lead_px and "status": "supported" | "uncertain". An observation for a located contact edit '
            'must use "status": "supported". Use at most one observation per edited pin. '
            'A pixel must name a delivered image. Use state unknown to retract. '
            'Use state external with terminal, or state open when visibly disconnected. '
            + ('Every choice needs lead_px. ' if self.require_choice_lead else '')
            + ('A hole_id also needs a measured entry_px. ' if not self.allow_hole_projection else '')
            + 'For finish use empty arguments.'
        )

    def _hole_review_prompt(self, primary_view):
        prompt = ('Assume registered board-side leads are inserted. Identify which hole belongs to each pin. '
                  'A visible lead path or a unique package fit can locate a hole even when the metal at the '
                  'hole is hidden. Leave unresolved holes unknown. Choose exactly one action per reply. '
                  'For JSON use {"action":"tool_name","arguments":{...}}. ')
        if self.fixed_view:
            prompt += f'Use only {self.fixed_view} with paired=false. '
        if primary_view:
            prompt += (f'Start with overhead view {primary_view}. Commit from that image if the hole is clear. '
                       'If you need detail, magnify the overhead view first. Request a side view or paired=true '
                       'only when the hole or which object owns the lead is still ambiguous. ')
        if self.review_interface == SOM:
            prompt += ('Use inspect_marked_holes(view_id, object_id) to show lettered holes. For a specific '
                       'pin pass pin. To widen the search use a board window such as '
                       '{"row":"a-e","cols":[20,26]}. Use each object’s own choices and delivered image ID. '
                       'Do not repeat an identical inspection. ')
            if primary_view:
                prompt += 'If a side view is needed, use proposal.suggested_side_view when available. '
            if self.grouped_hole_inspection:
                prompt += ('Use target_ids with two or three nearby objects for a shared crop. Read each object '
                           'in target_observations. Use object_id for a pin or window. ')
            if self.direct_hole_commits:
                prompt += ('In commit_contacts, each edit can give object_id, pin, image_id and hole_id directly '
                           'if the hole is clear in a delivered image, or choice_id from a crop. ')
            else:
                prompt += 'In commit_contacts, each located edit gives object_id, pin, image_id and choice_id. '
        else:
            prompt += ('Available actions are ' + ', '.join(_SIGNATURES[name] for name in self.tools) + '. '
                       'Use native coordinates for crop rectangles and focus_points, and full displayed '
                       'coordinates for optional entry_px and lead_px. Cite image_id when committing a hole. ')
            if self.require_choice_lead:
                prompt += 'Every choice needs lead_px. '
            if not self.allow_hole_projection:
                prompt += 'A named hole also needs a measured entry_px. '
        if self.mode == 'active':
            prompt += ('For unclear package placement or pin numbering, use inspect_package_pose(object_id). '
                       'Use nominal_holes when the pose and orientation identify a single mapping and it agrees '
                       'with visible evidence and current contacts. ')
        return (prompt + 'Guides suggest holes. Use the lead path to check ownership and location. Check '
                'pending_guided_contacts and retained images before asking for another crop. Resolve '
                'hole_conflicts and rejected_hole_conflicts by checking the competing pins. Use state unknown '
                'to retract an uncertain hole. Use unresolved_pins to plan review and keep a step to commit. '
                'Finish with empty arguments.')

    def _som_review_prompt(self):
        return (
            'Verify actual contacts using the delivered images. Choose one action as JSON '
            '{"action":"tool_name","arguments":{...}}. If a retained image answers the question, '
            'commit its letter, or finish when no further claim is supported. For a new observation, '
            'inspect_marked_holes takes view_id and object_id. Prefer its default object neighborhood '
            'for the first look. Optionally specify pin or a window such as '
            '{"row":"a-e","cols":[20,26]} (inclusive). Use a single row letter, a letter range, or a rail '
            'name such as "bot-". If an endpoint lies beyond the window, expand its cols or change the row. '
            'Use fewer rows if the wider window would exceed the candidate limit. Never repeat identical arguments. '
            + (f'Use only {self.fixed_view} with paired=false. ' if self.fixed_view else
               'Use paired=true for a complementary view. For a package you can also call inspect_package_pose(object_id). ')
            + 'Rings label projected board holes. Confirm the actual lead before selecting its ring. '
            + ('For hidden pin mouths, if inspect_package_pose reports housing_seating.status == '
               '"seated_geometry_supported" and the nominal_holes agree with visible evidence and '
               'conflict with no current contacts, you may select their matching rings. If necessary, '
               'request a small board window containing the nominal holes. '
               if self.mode == 'active' and self.allow_hole_projection else '')
            + 'To write contacts, call commit_contacts with edits such as '
            '[{"object_id":"Q1","pin":"emitter","image_id":"tool_001_1","choice_id":"B"}]. '
            'Use the letter and its delivered image ID. If choices_visible_in_image lists that image, '
            'select only a letter listed for it. To retract use state "unknown". '
            'Use state "open" for a visibly open lead, or "external" with its known terminal. '
            'If hole_conflicts is nonempty, inspect the listed leads, then correct their rings or retract '
            'uncertain contacts. Use rejected_hole_conflicts to avoid repeating contested assignments. '
            'Use unresolved_pins and retained observations to plan the next step. Finish with empty arguments.'
        )


def _tool_schema(tools, action, grouped, direct_hole_commits):
    if direct_hole_commits and tools is _SOM_TOOLS and action == 'commit_contacts':
        return _SOM_HOLE_COMMIT
    return _GROUP_HOLES if grouped and action == 'inspect_marked_holes' else tools[action][1]


def native_tools(names, *, review_interface='pixel', grouped_hole_inspection=False, direct_hole_commits=False):
    tools = _SOM_TOOLS if review_interface == SOM else _TOOLS
    return [{'type': 'function', 'function': {'name': name, 'description': tools[name][0],
                                             'parameters': _tool_schema(tools, name, grouped_hole_inspection,
                                                                        direct_hole_commits)}}
            for name in names]


def normalize_focus_points(value):
    """Accept a single native point wherever a list of native points is accepted."""
    def is_point(point):
        return isinstance(point, list) and len(point) == 2 and all(
            type(coordinate) is int or (type(coordinate) is float and isfinite(coordinate))
            for coordinate in point)

    def point_list(points):
        if is_point(points):
            return [points]
        if not isinstance(points, list) or not points or not all(map(is_point, points)):
            raise ValueError('focus_points must contain one or more native pixel pairs')
        return points

    if isinstance(value, dict) and value:
        return {pin: point_list(points) for pin, points in value.items()}
    return point_list(value)


def normalize_action_envelope(value, allowed):
    """Move unambiguous, already named arguments into the tool's standard envelope."""
    if not isinstance(value, dict) or not isinstance(value.get('action'), str):
        return value
    action = value['action']
    if action not in allowed or 'arguments' in value or 'tool_calls' in value:
        return value
    payload = {key: val for key, val in value.items() if key != 'action'}
    if set(payload) == {'args'} and isinstance(payload['args'], dict):
        payload = payload['args']
    # Leave unfamiliar or mixed fields untouched. Normal tool validation still runs.
    spec = _TOOLS.get(action) or _SOM_TOOLS.get(action)
    aliases = {'image_id', 'board_window'} if action in ('inspect_marked_holes', 'inspect_package_pose') else set()
    if action == 'inspect_marked_holes':
        aliases.add('target_ids')
    if action == 'skip_object':
        aliases.add('object_id')
    if spec and set(payload) <= (spec[1]['properties'].keys() | aliases):
        return {'action': action, 'arguments': payload}
    return value


def decode_action(value, allowed, *, review_interface='pixel', grouped_hole_inspection=False,
                  direct_hole_commits=False, review_target=None):
    value = normalize_action_envelope(value, allowed)
    if set(value) == {'tool_calls'}:
        calls = value['tool_calls']
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ValueError('tool_calls must contain exactly one function call')
        call = calls[0]
        function = call.get('function')
        if call.get('type') != 'function' or not isinstance(function, dict):
            raise ValueError('tool_calls[0] must name a function')
        action = function.get('name')
        arguments = decode_model_reply(function.get('arguments'))
    elif set(value) == {'action', 'arguments'}:
        action, arguments = value['action'], value['arguments']
    else:
        raise ValueError('expected one action and arguments object')
    if not isinstance(action, str) or action not in allowed:
        raise ValueError(f'action is unavailable in this mode: {action!r}')
    if not isinstance(arguments, dict):
        raise ValueError(f'{action}.arguments must be an object')
    if review_target is not None:
        if action == 'skip_object':
            arguments = {key: value for key, value in arguments.items() if key != 'object_id'}
        elif action in ('inspect_marked_holes', 'inspect_package_pose'):
            arguments = {'object_id': review_target['object_id'], **arguments}
            arguments.pop('image_id', None)
            if action == 'inspect_marked_holes':
                arguments = {'view_id': review_target['primary_view'], **arguments}
                if 'board_window' in arguments:
                    window = arguments.pop('board_window')
                    if 'window' in arguments and arguments['window'] != window:
                        raise ValueError('window and board_window disagree')
                    arguments['window'] = window
                if isinstance(window := arguments.get('window'), dict):
                    row = window.get('row', window.get('rows'))
                    cols = window.get('cols', window.get('columns'))
                    if (isinstance(row, list) and len(row) in (1, 2)
                            and all(isinstance(label, str) and label in 'abcdefghij' and len(label) == 1
                                    for label in row)):
                        row = '-'.join(dict.fromkeys(row))
                    arguments['window'] = {'row': row, 'cols': cols} if row is not None and cols is not None else {}
            else:
                arguments.pop('view_id', None)
        elif action == 'commit_contacts' and isinstance(arguments.get('edits'), list):
            defaults = {'object_id': review_target['object_id']}
            if review_target['default_image_id']:
                defaults['image_id'] = review_target['default_image_id']
            arguments = {**arguments, 'edits': [dict(
                defaults if edit.get('object_id', review_target['object_id']) == review_target['object_id']
                else {'object_id': review_target['object_id']}, **edit) if isinstance(edit, dict) else edit
                                                 for edit in arguments['edits']]}
    tools = _SOM_TOOLS if review_interface == SOM else _TOOLS
    schema = _tool_schema(tools, action, grouped_hole_inspection, direct_hole_commits)
    missing = sorted(set(schema['required']) - arguments.keys())
    extras = sorted(arguments.keys() - schema['properties'].keys())
    if missing or extras:
        raise ValueError(f'{action}.arguments has missing fields {missing} and unexpected fields {extras}')
    if grouped_hole_inspection and action == 'inspect_marked_holes':
        targets, ident = arguments.get('target_ids'), arguments.get('object_id')
        if isinstance(targets, list) and len(targets) == 1 and isinstance(targets[0], str):
            target, = targets
            if ident is None or ident == target:
                arguments = {key: arg for key, arg in arguments.items() if key != 'target_ids'}
                arguments['object_id'] = target
            elif (isinstance(ident, str) and target.isascii() and target.isdecimal()
                  and arguments.get('pin') in (None, target)):
                # Instance IDs start with a letter. A numeric singleton beside
                # a named object is a pin selector, validated against the object.
                arguments = {key: arg for key, arg in arguments.items() if key != 'target_ids'}
                arguments['pin'] = target
        if ('object_id' in arguments) == ('target_ids' in arguments):
            raise ValueError('inspect_marked_holes requires either object_id or target_ids')
        if 'target_ids' in arguments:
            targets = arguments['target_ids']
            if (not isinstance(targets, list) or not 2 <= len(targets) <= 3
                    or any(not isinstance(ident, str) for ident in targets) or len(set(targets)) != len(targets)):
                raise ValueError('target_ids must name two or three distinct objects')
            if arguments.keys() & {'pin', 'window'} or type(arguments.get('paired', False)) is not bool:
                raise ValueError('use object_id for pin or window; paired must be boolean')
    if action == 'show_pin_candidates':
        arguments = {**arguments, 'focus_points': normalize_focus_points(arguments['focus_points'])}
    if review_interface == SOM and action == 'commit_contacts':
        edits = arguments['edits']
        if not isinstance(edits, list):
            raise ValueError('commit_contacts.edits must be an array')
        fields = schema['properties']['edits']['items']['properties']
        locations = ('choice_id', 'hole_id') if direct_hole_commits else ('choice_id',)
        for edit in edits:
            if not isinstance(edit, dict) or edit.keys() - (fields.keys() | {'position'}):
                raise ValueError(f'SoM edits accept only {", ".join(fields)}')
            supplied = [field for field in (*locations, 'state') if edit.get(field) is not None]
            if len(supplied) != 1:
                raise ValueError(f'a SoM edit needs exactly one of {", ".join((*locations, "state"))}')
            field, = supplied
            if field in locations and (not isinstance(edit[field], str) or not isinstance(edit.get('image_id'), str)):
                raise ValueError(f'a SoM {field} needs its delivered image_id')
            if 'position' in edit:
                position = edit['position']
                if (field != 'choice_id' or not isinstance(position, dict) or set(position) != {'type', 'hole_id'}
                        or position['type'] != 'hole' or not isinstance(position['hole_id'], str)):
                    raise ValueError('a redundant position must name the hole referenced by the delivered choice_id')
    return action, arguments
