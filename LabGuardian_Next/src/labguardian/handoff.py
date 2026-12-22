"""Run the Agent around a local, separately operated visual reader."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from .cli import ROOT, public_input
from .executor import execute
from .files import read_json, save, sha256
from .provider import MAX_RESPONSE_BYTES, OPENING_REPLY, REVIEW_REPLY, Reply
from .reader_encoding import normalize_reader_encoding
from .tool_loop_protocol import ARCHITECTURE


SPLIT = ROOT / 'data/long_probe_main_20261206.json'
MANIFEST = ROOT / 'data/manifest.json'
FORMAL_MANIFEST = ROOT / 'data/formal_long_to92_20261209/manifest.json'
RIG_MANIFEST = ROOT / 'data/formal_rig_20261213/manifest.json'
PROMPTS = {'opening': ROOT / 'prompts/direct.txt', 'review': ROOT / 'prompts/review.txt'}
STOP = {'not_dispatched', 'delivery_failed', 'incomplete_reply'}


def verify(path, expected):
    if sha256(path) != expected:
        raise ValueError(f'checksum mismatch: {path}')


def local_name(value):
    if not isinstance(value, str) or not value or value in {'.', '..'} or '/' in value or '\\' in value:
        raise ValueError('a packet image must be a local filename')
    return value


def dataset_manifest(partition):
    if partition == 'holdout' and FORMAL_MANIFEST.is_file():
        return FORMAL_MANIFEST
    return MANIFEST


def runtime(manifest=MANIFEST):
    paths = {*Path(__file__).parent.glob('*.py'), *PROMPTS.values(), SPLIT, MANIFEST, manifest}
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(paths)}


def job_manifest(info):
    name = info.get('manifest_path', MANIFEST.relative_to(ROOT).as_posix())
    path = ROOT / name
    if path not in {MANIFEST, FORMAL_MANIFEST, RIG_MANIFEST}:
        raise ValueError('job manifest is outside the registered dataset versions')
    verify(path, info['runtime'][name])
    return path


def load_job(job):
    path = job / 'JOB.json'
    verify(path, read_json(job / 'JOB_SEAL.json')['job_sha256'])
    return read_json(path)


def initialize(job, case, config, model, partition='development', *, rig=False):
    split = read_json(SPLIT)['partitions'][partition]
    if case not in split['case_ids']:
        raise ValueError('case is outside the selected frozen partition')
    if rig and partition != 'holdout':
        raise ValueError('calibrated rig release is holdout only')
    manifest_path = RIG_MANIFEST if rig else dataset_manifest(partition)
    manifest = read_json(manifest_path)
    public_input(manifest, case)
    if not model.strip() or config.get('model_config') or config.get('case'):
        raise ValueError('declare the reader separately from the executor configuration')
    config = {**config, 'model_config': {'model': model}}
    if job.exists():
        raise ValueError('job directory already exists')
    with TemporaryDirectory(prefix='.job-', dir=job.parent) as temp:
        prepared = Path(temp) / 'job'
        prepared.mkdir()
        (prepared / 'packets').mkdir()
        (prepared / 'replies').mkdir()
        save(prepared / 'JOB.json', {'case': case, 'partition': partition, 'model': model,
                                     'config': config, 'runtime': runtime(manifest_path),
                                     'layout': manifest['cases'][case]['layout'], 'dataset': SPLIT.stem,
                                     'manifest_path': manifest_path.relative_to(ROOT).as_posix()})
        save(prepared / 'JOB_SEAL.json', {'job_sha256': sha256(prepared / 'JOB.json')})
        prepared.rename(job)


def image_files(request):
    files = {}
    for record in request['images']:
        if 'marked_image' in record:
            name, digest = record['marked_image'], record['marked_sha256']
        else:
            name, digest = record['image'], record['sha256']
        if files.setdefault(local_name(name), digest) != digest:
            raise ValueError('one packet filename refers to different image bytes')
    return files


def reader_instructions(request):
    if request.get('agent_architecture') == ARCHITECTURE:
        return (f'{request["prompt"]}\n\nUse a single JSON reply. Inspect the images listed in REQUEST.json, '
                'which also gives the observation IDs and current run context.\n')
    schema = {'opening': OPENING_REPLY, 'review': REVIEW_REPLY}[request['stage']]
    encoding = {
        'opening': ('Use JSON null for any absent hole or absent external name. '
                    'For board_contact, use a hole name and external null. For external, '
                    'use the given external name and hole null. For open or unknown, use null for both.'),
        'review': ('Write position as {"type":"pixel","image_id":"obs_04","xy":[x,y]} '
                   'with the actual image ID and measured entry, or as {"type":"hole","hole_id":"a20"} '
                   'with the actual hole. A contact edit still requires its own supported entry observation.'),
    }[request['stage']]
    return ('Return a single plain JSON object without Markdown. Inspect only the attached images and '
            'use their full displayed coordinates, including margins. When a marked image is supplied, '
            'it has the same coordinate frame as its original. A mark identifies a hypothesis, and '
            'the lead and its actual entry still need visible support.\n\n'
            f'{schema}\n{encoding}\n\n{request["prompt"]}\n\n'
            'The attached REQUEST.json gives the observation IDs and run state. Open the listed delivered '
            'images from this packet in order.\n')


def seal_packet(path, request, images):
    files = image_files(request)
    for name, expected in files.items():
        verify(images / name, expected)
    if not path.exists():
        with TemporaryDirectory(prefix='.packet-', dir=path.parent) as temp:
            prepared = Path(temp) / 'packet'
            prepared.mkdir()
            save(prepared / 'REQUEST.json', request)
            (prepared / 'QUESTION.txt').write_text(reader_instructions(request), encoding='utf-8')
            for name in files:
                copyfile(images / name, prepared / name)
            save(prepared / 'INPUT_SEAL.json', {'files': {**files, **{
                name: sha256(prepared / name) for name in ('QUESTION.txt', 'REQUEST.json')}}})
            prepared.rename(path)
    seal = read_json(path / 'INPUT_SEAL.json')
    verify_packet(path, seal)
    if ((path / 'REQUEST.json').read_text() != json.dumps(request, ensure_ascii=False, indent=2) + '\n'
            or (path / 'QUESTION.txt').read_text() != reader_instructions(request)):
        raise ValueError('the generated request differs from the sealed packet')
    return sha256(path / 'INPUT_SEAL.json')


def verify_packet(path, seal):
    images = image_files(read_json(path / 'REQUEST.json'))
    expected = {'REQUEST.json', 'QUESTION.txt', *images}
    if set(seal['files']) != expected or {p.name for p in path.iterdir()} != expected | {'INPUT_SEAL.json'}:
        raise ValueError('unexpected reader packet contents')
    if any(seal['files'][name] != digest for name, digest in images.items()):
        raise ValueError('image checksum differs from the request')
    for name, digest in seal['files'].items():
        verify(path / name, digest)


def record(job, slot, input_hash, model, *, source=None, failure=None, usage=None):
    path = job / 'packets' / local_name(slot)
    verify(path / 'INPUT_SEAL.json', input_hash)
    verify_packet(path, read_json(path / 'INPUT_SEAL.json'))
    info = load_job(job)
    if (job / 'prediction').exists():
        raise ValueError('prediction is sealed already')
    if (model != info['model'] or (source is None and failure is None)
            or (failure is not None and failure not in STOP)
            or (source is not None and failure not in {None, 'incomplete_reply'})):
        raise ValueError('record one outcome from the declared reader')
    if usage is not None and (not isinstance(usage, dict) or any(
        key not in {'input_tokens', 'output_tokens', 'total_tokens', 'reasoning_tokens'}
        or type(value) is not int or value < 0 for key, value in usage.items()
    )):
        raise ValueError('usage must contain reported nonnegative token counts')
    raw = None
    if source is not None:
        with source.open('rb') as stream:
            raw = stream.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ValueError('reader response is too large to import')
    destination = job / 'replies' / path.name
    if destination.exists():
        raise ValueError(f'a reader outcome is already sealed: {slot}')
    with TemporaryDirectory(prefix='.reply-', dir=destination.parent) as temp:
        prepared = Path(temp) / 'reply'
        prepared.mkdir()
        if raw is not None:
            (prepared / 'raw.txt').write_bytes(raw)
        save(prepared / 'RECEIPT.json', {'input_sha256': input_hash, 'model': model, 'failure': failure,
             'raw_sha256': hashlib.sha256(raw).hexdigest() if raw is not None else None, 'usage': usage})
        prepared.rename(destination)


class LocalReader:
    name = 'local_reader'

    def __init__(self, job, images, model, transport=None):
        self.job = job
        self.images = images
        self.model = model
        self.transport = transport
        if transport is not None:
            self.name = transport.name
        self.seals = []
        self.pending = None

    def complete(self, request):
        slot = f'{request["index"]:03d}'
        packet = self.job / 'packets' / slot
        expected = seal_packet(packet, request, self.images)
        reply = self.job / 'replies' / slot
        if self.transport is not None and not reply.is_dir():
            result = self.transport.complete(request)
            failure = (None if result.raw is not None else
                       'incomplete_reply' if result.dispatched else 'not_dispatched')
            usage = (result.receipt or {}).get('usage') or {}
            usage = {name: usage[source] for name, source in (
                ('input_tokens', 'input_tokens' if 'input_tokens' in usage else 'prompt_tokens'),
                ('output_tokens', 'output_tokens' if 'output_tokens' in usage else 'completion_tokens'),
                ('total_tokens', 'total_tokens'), ('reasoning_tokens', 'reasoning_tokens')) if source in usage}
            with TemporaryDirectory(prefix='.transport-', dir=self.job) as temp:
                source = None
                if result.raw is not None:
                    source = Path(temp) / 'raw.txt'
                    source.write_bytes(result.raw)
                record(self.job, slot, expected, self.model, source=source, failure=failure, usage=usage or None)
            self.seals.append({'slot': slot, 'input_sha256': expected, 'receipt_sha256': sha256(reply / 'RECEIPT.json')})
            return result
        if not reply.is_dir():
            self.pending = {'slot': slot, 'input_sha256': expected, 'stage': request['stage']}
            return Reply(error='awaiting_local_reader')
        receipt = read_json(reply / 'RECEIPT.json')
        if receipt['input_sha256'] != expected or receipt['model'] != self.model:
            raise ValueError('reader receipt belongs to a different packet or model')
        raw = None
        if receipt['raw_sha256'] is not None:
            raw = (reply / 'raw.txt').read_bytes()
            if hashlib.sha256(raw).hexdigest() != receipt['raw_sha256']:
                raise ValueError('reader reply bytes differ from the receipt')
        self.seals.append({'slot': slot, 'input_sha256': expected, 'receipt_sha256': sha256(reply / 'RECEIPT.json')})
        failure = receipt['failure']
        return Reply(raw=raw if failure is None else None, error=failure, receipt=receipt,
                     dispatched=failure != 'not_dispatched',
                     delivered=request['stage'] == 'review' and failure not in {'delivery_failed', 'not_dispatched'})


def advance(job, *, provider_factory=None):
    """Advance a local reader job, or bind a transport to a fresh Route B job."""
    info = load_job(job)
    if (job / 'prediction').exists():
        raise ValueError('prediction is sealed already')
    manifest_path = job_manifest(info)
    if info['runtime'] != runtime(manifest_path):
        raise ValueError('runtime or dataset changed since initialization')
    if provider_factory is not None and (info['config'].get('agent_architecture') != ARCHITECTURE
                                         or any((job / 'packets').iterdir())):
        raise ValueError('a bound provider requires a fresh tool_loop_v1 job')
    partition = info.get('partition', 'development')
    if info['case'] not in read_json(SPLIT)['partitions'][partition]['case_ids']:
        raise ValueError('case is outside the selected frozen partition')
    public = public_input(read_json(manifest_path), info['case'])
    prompts = {name: path.read_text() for name, path in PROMPTS.items()}
    with TemporaryDirectory(prefix='.advance-', dir=job) as temp:
        output = Path(temp) / 'run'
        images = output / 'images'
        transport = None if provider_factory is None else provider_factory(images)
        provider = LocalReader(job, images, info['model'], transport=transport)
        result = execute(public, output, provider, info['config'], prompts, normalize_reply=normalize_reader_encoding)
        if provider.pending is not None:
            return {'state': 'awaiting_reader', **provider.pending}
        files = {str(path.relative_to(output)): sha256(path)
                 for path in sorted(output.rglob('*')) if path.is_file()}
        save(output / 'PREDICTION_SEAL.json', {'job_sha256': sha256(job / 'JOB.json'),
             'inputs_and_replies': provider.seals, 'files': files})
        output.rename(job / 'prediction')
    return {'state': 'prediction_sealed', 'status': result['status'],
            'reader_attempts': result['recorded_dispatches'], 'review_crops': result['delivered_crops']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    init = commands.add_parser('init')
    init.add_argument('job', type=Path)
    init.add_argument('case')
    init.add_argument('--config', required=True, type=Path)
    init.add_argument('--model', required=True)
    init.add_argument('--partition', choices=('development', 'holdout'), default='development')
    run = commands.add_parser('advance')
    run.add_argument('job', type=Path)
    reply = commands.add_parser('record')
    reply.add_argument('job', type=Path)
    reply.add_argument('slot')
    reply.add_argument('input_sha256')
    reply.add_argument('--model', required=True)
    reply.add_argument('--raw', type=Path, help='Original reply bytes, including partial bytes on incomplete_reply.')
    reply.add_argument('--failure', choices=sorted(STOP))
    reply.add_argument('--usage', type=Path)
    args = parser.parse_args()
    try:
        if args.stage == 'init':
            initialize(args.job, args.case, read_json(args.config), args.model, args.partition)
        elif args.stage == 'advance':
            print(json.dumps(advance(args.job), ensure_ascii=False))
        else:
            record(args.job, args.slot, args.input_sha256, args.model, source=args.raw, failure=args.failure,
                   usage=read_json(args.usage) if args.usage is not None else None)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
