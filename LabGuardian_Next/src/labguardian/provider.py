"""Recorded replies and explicit live OpenAI-compatible VLM transports."""
from base64 import b64encode
from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .files import read_json, sha256
from .strategy import observation_key
from .tool_loop_protocol import ARCHITECTURE, native_tools


@dataclass
class Reply:
    raw: bytes = None
    dispatched: bool = False
    delivered: bool = False
    error: str = None
    receipt: dict = None
    network_request: bool = False


class ReplayProvider:
    name = 'replay'

    def __init__(self, opening, following):
        self.opening = opening
        self.following = following

    def complete(self, request):
        if request['stage'] == 'opening':
            entry = self.opening
        else:
            index = request['index'] - 2
            if index >= len(self.following):
                return Reply(error='no_recorded_reply_for_this_observation')
            entry = self.following[index]
            if 'object_context' in request:
                expected = entry.get('continuity_request_sha256')
                digest = hash_bytes(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                if expected != digest:
                    return Reply(error='recorded_reply_requires_the_same_object_context')
            if observation_key(entry['observation']) != observation_key(request['observation']):
                return Reply(error='recorded_reply_belongs_to_a_different_observation')
            expected_frame = entry.get('frame')
            actual = request['images'][-1]
            if expected_frame and any(actual['frame'][key] != value for key, value in expected_frame.items()):
                return Reply(error='recorded_reply_uses_a_different_image_coordinate_frame')
            if entry.get('content_rgb_sha256') and entry['content_rgb_sha256'] != actual['content_rgb_sha256']:
                return Reply(error='recorded_reply_requires_the_same_cropped_source_pixels')
        receipt = read_json(entry['receipt']) if 'receipt' in entry else {}
        if 'response' not in entry:
            return Reply(dispatched=entry.get('dispatched', False), delivered=entry.get('delivered', False),
                         error=entry.get('stop', 'recorded_provider_stop'), receipt=receipt)
        path = entry['response']
        if sha256(path) != entry['sha256']:
            return Reply(error='recorded_reply_checksum_mismatch')
        return Reply(path.read_bytes(), dispatched=True, delivered=request['stage'] == 'review', receipt=receipt)


MODELSCOPE_ENDPOINT = 'https://api-inference.modelscope.cn/v1/chat/completions'
QWEN_MODEL = 'Qwen/Qwen3.8-Flash-Next'
MAX_RESPONSE_BYTES = 8_000_000
IMAGE_TYPES = {'.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg'}
IMAGE_DETAIL_VALUES = {'low', 'high', 'auto'}

PROVIDER_PRESETS = {
    'modelscope': {
        'endpoint': MODELSCOPE_ENDPOINT,
        'api_key_envs': ('MODELSCOPE_API_KEY', 'MODELSCOPE_API_TOKEN'),
        'default_model': QWEN_MODEL,
        'extra_payload': {'chat_template_kwargs': {'enable_thinking': False}},
        'default_image_detail': None,
    },
    'openai': {
        'endpoint': 'https://api.openai.com/v1/chat/completions',
        'api_key_envs': ('OPENAI_API_KEY',),
        'default_model': 'gpt-6.1-terra',
        'extra_payload': {},
        'default_image_detail': 'high',
    },
    'qwen': {
        'endpoint': 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions',
        'api_key_envs': ('DASHSCOPE_API_KEY', 'QWEN_API_KEY'),
        'default_model': 'qwen3-vl-plus',
        'extra_payload': {'enable_thinking': False},
        'default_image_detail': 'high',
    },
    'kimi': {
        'endpoint': 'https://api.moonshot.cn/v1/chat/completions',
        'api_key_envs': ('MOONSHOT_API_KEY', 'KIMI_API_KEY'),
        'default_model': 'moonshot-v1-vision-preview',
        'extra_payload': {},
        'default_image_detail': 'high',
    },
    'glm': {
        'endpoint': 'https://open.bigmodel.cn/api/paas/v4/chat/completions',
        'api_key_envs': ('ZHIPUAI_API_KEY', 'GLM_API_KEY'),
        'default_model': 'glm-4.6v',
        'extra_payload': {},
        'default_image_detail': 'high',
    },
}

OPENING_REPLY = (
    'The opening reply contains action {"kind":"finish"}, scene {"instances":[...]}, and inventory_review {}. '
    'Use a distinct id, category and pins per instance. Use label, hole, external and connection_state in each pin. '
    'Use connection_state board_contact, external, open or unknown as appropriate. For DIP8, use chip_pose with pins []. '
    'Include body_sources where supported. A body source contains object_id, image_id and rect_display, '
    'with body_points_display and lead_points_display when the marked features are visible. '
    'Each image_id names a delivered observation.'
)
OPENING_REPLY_LITE = (
    'The opening reply contains action {"kind":"finish"}, scene {"instances":[...]}, '
    'and inventory_review {"summary":"..."}. '
    'Use a distinct id, category and pins per instance. Use label, hole, external and connection_state in each pin. '
    'Use connection_state board_contact, external, open or unknown as appropriate. For DIP8, use chip_pose with pins []. '
    'Omit body_sources on opening for ordinary components; only include compact body_sources '
    '(object_id, image_id, rect_display) for a DIP8/trimmer housing or an uncertain lookalike needing follow-up.'
)
OPENING_REPLY_COMPACT = (
    'The opening reply contains action {"kind":"finish"}, scene {"instances":[...]}, '
    'and inventory_review {"summary":"..."}. '
    'Use a distinct id, category and pins per instance. Use label, hole, external and connection_state in each pin. '
    'Use connection_state board_contact, external, open or unknown as appropriate. For DIP8, use chip_pose with pins []. '
    'Include compact body_sources with object_id, image_id and rect_display [left,top,right,bottom] per visible object; '
    'body_points_display and lead_points_display are optional.'
)
REVIEW_REPLY = (
    'The review reply contains edits and next_observation. '
    'For identity, pose, seating, or landmark-only routes, leave edits empty unless the prompt asks for a contact edit; '
    'otherwise a contact edit has op "set_contact", object_id, label, and position '
    '({"type":"hole","hole_id":...}, {"type":"pixel","image_id":...,"xy":[x,y]}, or {"type":"choice","choice_id":...}). '
    'An entry in evidence.observations has object_id, pin, status ("supported" or "uncertain"), image_id, and reason, '
    'with top-level entry_px (or choice_id) and lead_px when the lead is marked. '
    'For package geometry or seating routes, include package_landmarks or package_seating. '
    'For a named review target, return target_id and body_sources with object_id, image_id, rect_display and '
    'fresh body_points_display for the same physical object. '
    'A next_observation has view, native rect, question and object_id if known. Use null when finished.'
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _normalize_model_id(name):
    text = str(name or '').strip().casefold()
    if '/' in text:
        text = text.rsplit('/', 1)[-1]
    return text


def _match_reported_model(requested, reported):
    req_full = str(requested or '').strip().casefold()
    rep_full = str(reported or '').strip().casefold()
    if not req_full or not rep_full:
        return False
    req_base = _normalize_model_id(req_full)
    rep_base = _normalize_model_id(rep_full)
    if rep_full in {req_full, req_base} or rep_base == req_base:
        return True
    if rep_base.startswith(req_base + '-'):
        suffix = rep_base[len(req_base) + 1:]
        if suffix[:1].isdigit() or suffix in {'latest', 'chat-latest'}:
            return True
    return False


def _uses_max_completion_tokens(provider_name, model):
    if provider_name != 'openai':
        return False
    base = _normalize_model_id(model)
    return base.startswith(('gpt-5', 'gpt-6', 'o1', 'o3', 'o4'))


def _usage_from_response(response):
    usage = response.get('usage')
    if not isinstance(usage, dict):
        return {}
    out = {}
    for key in ('prompt_tokens', 'completion_tokens', 'input_tokens', 'output_tokens', 'total_tokens'):
        value = usage.get(key)
        if type(value) is int and value >= 0:
            out[key] = value
    for detail_key in ('completion_tokens_details', 'output_tokens_details'):
        details = usage.get(detail_key)
        if isinstance(details, dict):
            reasoning = details.get('reasoning_tokens')
            if type(reasoning) is int and reasoning >= 0:
                out['reasoning_tokens'] = reasoning
                break
    for detail_key in ('prompt_tokens_details', 'input_tokens_details'):
        details = usage.get(detail_key)
        if isinstance(details, dict):
            cached = details.get('cached_tokens')
            if type(cached) is int and cached >= 0:
                out['cached_tokens'] = cached
                break
    return out


def _assistant_text(message):
    if not isinstance(message, dict):
        return None
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') in {None, 'text', 'output_text'}:
                text = item.get('text')
                if isinstance(text, str):
                    parts.append(text)
        return ''.join(parts) if parts else None
    return None


def _header_receipt(headers):
    if headers is None:
        return {}
    out = {}
    retry_after = headers.get('Retry-After')
    if retry_after is not None and str(retry_after).strip():
        out['retry_after'] = str(retry_after).strip()
    request_id = headers.get('x-request-id') or headers.get('request-id')
    if request_id is not None and str(request_id).strip():
        out['request_id'] = str(request_id).strip()
    remaining_req = headers.get('x-ratelimit-remaining-requests')
    if remaining_req is not None and str(remaining_req).strip():
        out['ratelimit_remaining_requests'] = str(remaining_req).strip()
    remaining_tok = headers.get('x-ratelimit-remaining-tokens')
    if remaining_tok is not None and str(remaining_tok).strip():
        out['ratelimit_remaining_tokens'] = str(remaining_tok).strip()
    return out


class OpenAICompatibleProvider:
    """Send one JSON-response chat request per call over an OpenAI-compatible endpoint."""

    def __init__(self, image_directory, *, provider='openai', model=None, api_key=None, endpoint=None,
                 api_key_envs=None, extra_payload=None, image_detail=None, reasoning_effort=None,
                 timeout=90, max_tokens=8192, opener=None):
        if provider not in PROVIDER_PRESETS and endpoint is None:
            raise ValueError(f'unknown live provider preset: {provider}')
        preset = PROVIDER_PRESETS.get(provider, {})
        self.name = str(provider)
        env_names = tuple(api_key_envs) if api_key_envs is not None else tuple(preset.get('api_key_envs') or ('OPENAI_API_KEY',))
        key = api_key
        if key is None:
            for env_name in env_names:
                candidate = os.environ.get(env_name)
                if candidate:
                    key = candidate
                    break
        if not isinstance(key, str) or not key.strip() or any(not 33 <= ord(c) <= 126 for c in key.strip()):
            joined = ' or '.join(env_names)
            raise ValueError(f'set a valid {joined} for live {self.name} runs')
        resolved_model = preset.get('default_model') if model is None else model
        if not isinstance(resolved_model, str) or not resolved_model.strip() or resolved_model != resolved_model.strip() or key.strip() in resolved_model:
            raise ValueError(f'live {self.name} runs require a model name')
        resolved_endpoint = endpoint if endpoint is not None else preset.get('endpoint')
        if not isinstance(resolved_endpoint, str) or not resolved_endpoint.startswith(('https://', 'http://')):
            raise ValueError(f'live {self.name} runs require a valid HTTP(S) endpoint')
        resolved_detail = preset.get('default_image_detail') if image_detail is None else image_detail
        if resolved_detail is not None and resolved_detail not in IMAGE_DETAIL_VALUES:
            raise ValueError(f'invalid image_detail: {resolved_detail}')
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError(f'live {self.name} runs require a positive token limit')
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f'live {self.name} runs require a finite positive timeout')
        if reasoning_effort is not None and (not isinstance(reasoning_effort, str) or not reasoning_effort.strip()):
            raise ValueError('reasoning_effort must be a non-empty string when provided')
        self._token = key.strip()
        self.image_directory = Path(image_directory).resolve()
        self.model = resolved_model
        self.endpoint = resolved_endpoint
        self.image_detail = resolved_detail
        self.reasoning_effort = reasoning_effort.strip() if reasoning_effort else None
        self.extra_payload = dict(preset.get('extra_payload') or {})
        if extra_payload:
            self.extra_payload.update(extra_payload)
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._open = opener if opener is not None else build_opener(_NoRedirect()).open

    def _payload(self, request):
        stage = request['stage']
        tool_loop = request.get('agent_architecture') == ARCHITECTURE
        native = tool_loop and stage == 'review' and request.get('tool_transport') == 'native'
        shape = (
            '' if tool_loop else OPENING_REPLY_LITE
            if (stage == 'opening' and request.get('lightweight_opening'))
            else OPENING_REPLY_COMPACT
            if (stage == 'opening' and request.get('compact_opening_boxes'))
            else {'opening': OPENING_REPLY, 'review': REVIEW_REPLY}[stage]
        )
        prompt = request['prompt']
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(request['images'], list) or not request['images']:
            raise ValueError('invalid live prompt or image records')
        context = json.dumps({key: value for key, value in request.items() if key != 'prompt'},
                             ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        if self._token in prompt or self._token in context:
            raise ValueError('live prompt contains the API credential')
        content = [{'type': 'text', 'text': f'{prompt}\n\nCurrent run context (JSON)\n{context}'}]
        images = {}
        for record in request['images']:
            original = record['image']
            is_marked = 'marked_image' in record
            filename = record['marked_image'] if is_marked else original
            if not isinstance(filename, str) or not filename or '/' in filename or '\\' in filename:
                raise ValueError('each live image must be a local filename')
            path = self.image_directory / filename
            mime = IMAGE_TYPES.get(path.suffix.lower())
            if mime is None or path.is_symlink() or path.resolve().parent != self.image_directory:
                raise ValueError('invalid live image file')
            expected = record['marked_sha256'] if is_marked else record.get('sha256')
            if is_marked and not expected:
                raise ValueError('marked images require their own checksum')
            if filename in images:
                if expected is not None and expected != images[filename]['sha256']:
                    raise ValueError('conflicting live image checksums')
                continue
            data = path.read_bytes()
            digest = hash_bytes(data).hexdigest()
            if expected is not None and digest != expected:
                raise ValueError('live image checksum mismatch')
            frame = record.get('frame') or {}
            observation = frame.get('observation') or record.get('observation')
            label = f'Image file {filename}.'
            if is_marked:
                label += f' This is the annotated presentation of {original}, with the same display frame.'
            if observation:
                label += f' Cite observation ID {observation} for this image.'
            content.append({'type': 'text', 'text': label})
            image_url = {'url': f'data:{mime};base64,{b64encode(data).decode("ascii")}'}
            if self.image_detail is not None:
                image_url['detail'] = self.image_detail
            content.append({'type': 'image_url', 'image_url': image_url})
            images[filename] = {'image': filename, 'original_image': original, 'observation': observation,
                                'sha256': digest, 'bytes': len(data)}
        som = tool_loop and (request.get('som_grounding') or request.get('review_interface') == 'som')
        hole_review = tool_loop and stage == 'review' and request.get('assume_board_inserted')
        system = ('Return a single plain JSON object, without Markdown or other text. '
                  'Only the delivered images and stated observations can support contacts. '
                  'The run context contains hypotheses and prior outcomes, not reference answers. '
                  + ('Treat board-side leads as inserted and identify their corresponding holes. ' if hole_review else
                     'An annotation names or locates a proposed target. It does not prove an insertion. ')
                  + ('Use printed surface IDs and wire IDs from the entry panels. ' if request.get('instance_opening_task') in ('witness', 'witness_repair') else
                     'Follow the picture-content coordinate format in the task. ' if request.get('instance_opening_task') else
                     'Use delivered image IDs and marker labels for visual references. ' if som else
                     'For image measurements use that delivered image’s full displayed coordinates, including margins. ')
                  + shape)
        if native:
            system = ('Choose exactly one of the provided functions. Only the delivered images and stated '
                      'observations can support contacts. An annotation names a hypothesis. '
                      + ('Treat board-side leads as inserted and identify their corresponding holes. ' if hole_review else '')
                      + ('Use delivered image IDs and marker labels for visual references.' if som else
                         'Use full displayed coordinates for image measurements, including margins.'))
        payload = {
            'model': self.model,
            'stream': False,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
        }
        if _uses_max_completion_tokens(self.name, self.model):
            payload['max_completion_tokens'] = self.max_tokens
            if self.reasoning_effort is not None:
                payload['reasoning_effort'] = self.reasoning_effort
        else:
            payload['max_tokens'] = self.max_tokens
        for key, value in self.extra_payload.items():
            payload[key] = value
        if native:
            payload.update(tools=native_tools(request['available_tools'],
                                              review_interface=request.get('review_interface', 'pixel'),
                                              grouped_hole_inspection=request.get('grouped_hole_inspection', False),
                                              direct_hole_commits=request.get('direct_hole_commits', False)),
                           tool_choice='required')
        return payload, list(images.values())

    def complete(self, request):
        prefix = self.name
        receipt = {'provider': self.name, 'endpoint': self.endpoint, 'requested_model': self.model,
                   'automatic_retries': 0, 'http_dispatched': False}
        try:
            payload, images = self._payload(request)
            data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except (OSError, TypeError, ValueError, KeyError, AttributeError):
            return Reply(error=f'{prefix}_invalid_request', receipt=receipt)
        receipt.update(images=images, images_sent=len(images), request_sha256=hash_bytes(data).hexdigest())
        outgoing = Request(self.endpoint, data=data, method='POST', headers={
            'Authorization': f'Bearer {self._token}', 'Content-Type': 'application/json', 'Accept': 'application/json'})
        started = monotonic()
        receipt['http_dispatched'] = True
        try:
            with self._open(outgoing, timeout=self.timeout) as response:
                receipt['http_status'] = response.getcode()
                receipt.update(_header_receipt(getattr(response, 'headers', None)))
                raw_response = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as error:
            receipt['http_status'] = error.code
            receipt.update(_header_receipt(getattr(error, 'headers', None)))
            try:
                body = error.read(2048) if hasattr(error, 'read') else b''
            except OSError:
                body = b''
            if body:
                text = body.decode('utf-8', errors='replace').replace(self._token, '[REDACTED]').strip()
                if text:
                    receipt['http_error_body'] = text[:512]
            return Reply(dispatched=True, error=f'{prefix}_http_error', receipt=receipt, network_request=True)
        except (OSError, HTTPException, ValueError):
            return Reply(dispatched=True, error=f'{prefix}_transport_error', receipt=receipt, network_request=True)
        finally:
            receipt['seconds'] = monotonic() - started

        if receipt['http_status'] != 200:
            return Reply(dispatched=True, error=f'{prefix}_http_error', receipt=receipt, network_request=True)
        if len(raw_response) > MAX_RESPONSE_BYTES:
            return Reply(dispatched=True, error=f'{prefix}_response_too_large', receipt=receipt, network_request=True)
        receipt['response_sha256'] = hash_bytes(raw_response).hexdigest()
        try:
            response = json.loads(raw_response)
            reported = response.get('model')
            if isinstance(reported, str) and reported.strip():
                receipt['model'] = reported
            usage = _usage_from_response(response)
            if usage:
                receipt['usage'] = usage
            if not isinstance(reported, str) or not _match_reported_model(self.model, reported):
                return Reply(dispatched=True, error=f'{prefix}_model_mismatch', receipt=receipt, network_request=True)
            choice, = response['choices']
            finish = choice.get('finish_reason')
            tool_turn = request.get('agent_architecture') == ARCHITECTURE and request['stage'] == 'review'
            supported_finishes = {'stop', 'length', 'content_filter'} | ({'tool_calls'} if tool_turn else set())
            if finish not in supported_finishes:
                raise ValueError('unexpected completion reason')
            receipt['finish'] = finish
            message = choice['message']
            calls = message.get('tool_calls') if tool_turn else None
            if finish == 'tool_calls' or calls:
                # Preserve all returned calls so the dispatcher can reject a multi-action response.
                assistant = json.dumps({'tool_calls': calls}, ensure_ascii=False, allow_nan=False)
            else:
                assistant = _assistant_text(message)
            if not isinstance(assistant, str) or not assistant.strip() or self._token in assistant:
                raise ValueError('no usable assistant content')
            raw = assistant.encode('utf-8')
        except (TypeError, ValueError, KeyError, AttributeError):
            return Reply(dispatched=True, error=f'{prefix}_invalid_response', receipt=receipt, network_request=True)

        delivered = request['stage'] == 'review'
        if finish not in {'stop', 'tool_calls'}:
            receipt['partial_assistant_content'] = assistant
            return Reply(dispatched=True, delivered=delivered, error=f'{prefix}_incomplete_response',
                         receipt=receipt, network_request=True)
        receipt['content_sha256'] = hash_bytes(raw).hexdigest()
        return Reply(raw, dispatched=True, delivered=delivered, receipt=receipt, network_request=True)


class ModelScopeProvider(OpenAICompatibleProvider):
    """Backward-compatible ModelScope transport."""

    name = 'modelscope'

    def __init__(self, image_directory, *, model=QWEN_MODEL, api_key=None, timeout=90, max_tokens=8192,
                 opener=None, image_detail=None, endpoint=None, extra_payload=None):
        super().__init__(
            image_directory,
            provider='modelscope',
            model=model,
            api_key=api_key,
            endpoint=endpoint,
            extra_payload=extra_payload,
            image_detail=image_detail,
            timeout=timeout,
            max_tokens=max_tokens,
            opener=opener,
        )
