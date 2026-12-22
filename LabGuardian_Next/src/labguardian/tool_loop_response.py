"""Recover one complete structured reply without guessing a model's intent."""

from .reader_encoding import decode_model_reply

RESPONSE_FIELDS = {'action', 'tool_calls', 'objects', 'matches', 'supports', 'scene', 'body_sources', 'body_marks',
                   'contacts', 'relocalize', 'replace_regions', 'regenerate_surfaces', 'uncertain'}


def truncated_response(reply):
    receipt = reply.receipt or {}
    return reply.raw is None and receipt.get('http_status') == 200 and receipt.get('finish') == 'length'


def answer_deadline_exceeded(reply):
    receipt = reply.receipt or {}
    return (reply.raw is None and receipt.get('http_status') == 200
            and receipt.get('answer_gate') == 'deadline_exceeded')


def decode_response(raw):
    """Return the parsed object and an auditable, content-free normalization receipt.

    A damaged structured reply stays damaged: do not turn a valid nested object into
    a replacement answer. Prose may quote state records and wrap one response object.
    Multiple responses, duplicate keys, non-finite numbers and truncated objects remain errors.
    """
    try:
        return decode_model_reply(raw), None
    except ValueError as original:
        text = raw.decode('utf-8') if isinstance(raw, (bytes, bytearray)) else raw
        if not isinstance(text, str) or text.lstrip().startswith(('{', '[', '```')):
            raise
        spans, start, depth, quoted, escaped = [], None, 0, False, False
        for index, char in enumerate(text):
            if start is None:
                if char == '{':
                    start, depth = index, 1
                continue
            if quoted:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    spans.append((start, index + 1))
                    start = None
        if start is not None:
            raise ValueError('Reply contains a truncated JSON object; return the complete action only') from original
        decoded = [(first, last, decode_model_reply(text[first:last])) for first, last in spans]
        responses = [item for item in decoded if set(item[2]) & RESPONSE_FIELDS]
        if len(responses) != 1:
            raise ValueError('Reply must contain exactly one complete JSON object; '
                             'return only that object, without commentary or alternatives') from original
        first, last, value = responses[0]
        return value, {'kind': 'single_json_from_prose', 'character_span': [first, last],
                       'removed_characters': len(text) - (last - first),
                       'quoted_state_objects_ignored': len(decoded) - 1}
