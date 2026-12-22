"""Run an offline replay or an explicitly requested live VLM session."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import unittest

from evaluation.score import grade, signatures

from . import electrical
from .executor import execute
from .files import read_json, save, sha256
from .provider import PROVIDER_PRESETS, ModelScopeProvider, OpenAICompatibleProvider, ReplayProvider
from .tool_loop_protocol import ARCHITECTURE, ToolPolicy


ROOT = Path(__file__).resolve().parents[2]


def timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def public_input(manifest, case, release_root=None):
    info = manifest['cases'][case]
    location = ROOT if info['storage'] == 'project' else Path(release_root or ROOT / manifest['frozen_release_path'])
    path = location / info['path']
    for name, expected in info['files'].items():
        if sha256(path / name) != expected:
            raise ValueError(f'public input checksum mismatch: {case}/{name}')
    return path


def replay_provider(config):
    directory = ROOT / 'experiments/replay' / config['case']
    provenance = read_json(directory / 'provenance.json')
    opening = {'response': directory / 'opening.json', 'sha256': provenance['opening.json']['sha256']}
    if (directory / 'receipt.json').is_file():
        opening['receipt'] = directory / 'receipt.json'
    following = []
    if config['mode'] in {'fixed', 'adaptive'} or (config['mode'] == 'component_aware' and 'recorded_review' in config):
        entry = {'observation': config['recorded_review'], 'response': directory / 'review.json',
                 'sha256': provenance['review.json']['sha256']}
        evidence = read_json(directory / 'review_input.json')
        entry['frame'] = evidence['frame']
        entry['content_rgb_sha256'] = evidence['source_pixels_rgb_sha256']
        entry['receipt'] = directory / 'review_receipt.json'
        following.append(entry)
    return ReplayProvider(opening, following)


def score_run(public, result, truth_path, output):
    truth = read_json(truth_path)
    known = read_json(public / 'known_external.json')
    groups = read_json(public / 'postprocess_board.json')['static_conductive_groups']
    board = {hole: node for node, holes in groups.items() for hole in holes}
    actual, _ = electrical.normalize(truth, known, board)
    target = signatures(o for o in actual if any(p.get('hole') for p in o['pins']))
    score = {name: grade(result[field], truth, known, board, target)
             for name, field in (('before_trimmer', 'raw'), ('after_trimmer', 'processed'))}
    opening = output / 'states/S0.json'
    if opening.is_file() and result['version'] > 0:
        score['opening'] = grade(read_json(opening), truth, known, board, target)
    score_path = output / f'score-{timestamp()}.json'
    save(score_path, {'answer_sha256': sha256(truth_path), 'result_sha256': sha256(output / 'RESULT.json'), **score})
    return score


def assert_replay(config, result, score, board_output):
    expected = read_json(ROOT / 'experiments/replay' / config['case'] / 'expected.json')
    assert result['network_requests'] == 0
    stored = read_json(board_output / 'RESULT.json')
    assert (stored['electrical'] or {}).get('graph') == expected['graph'], 'electrical graph differs from the archive'
    if config['mode'] == 'direct':
        for field in ('status', 'raw', 'processed', 'trimmer'):
            assert result[field] == expected[field], f'{config["case"]}: {field} differs from the archive'
        assert score == expected['grades'], f'{config["case"]}: grades changed: {score}'
    else:
        assert result['status'] == 'finished', (result['status'], result['reason'])
        assert read_json(board_output / 'states/S0.json') == expected['opening'], 'S0 differs from the archive'
        assert result['raw'] == expected['final'], 'grouped final scene differs from the archive'
        assert result['delivered_crops'] == 1
        assert score['opening']['f1'] == expected['opening_f1']
        assert score['after_trimmer']['f1'] == expected['final_f1']
        rows = read_json(board_output / 'timeline.json')
        rejected = [group for group in rows[-1]['revisions'] if group['status'] == 'rejected']
        assert len(rejected) == 1 and 'J4.1' in rejected[0]['errors'][0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Replay configuration. Default is configs/direct.json.')
    parser.add_argument('--provider', choices=('replay', *PROVIDER_PRESETS), default='replay',
                        help='Use a live provider only when explicitly requested.')
    parser.add_argument('--model', help='Live model ID override for the selected provider.')
    parser.add_argument('--endpoint', help='Optional OpenAI-compatible endpoint URL override for live runs.')
    parser.add_argument('--detail', choices=('low', 'high', 'auto'),
                        help='Optional image detail setting (low/high/auto) for live runs.')
    parser.add_argument('--check', action='store_true', help='Replay all three modes and run offline regression checks.')
    parser.add_argument('--rescore', type=Path, help='Write a new score for one existing case run directory.')
    parser.add_argument('--answer', type=Path, help='Optional answer path for --rescore; scoring reads it after prediction.')
    options = parser.parse_args()
    live = options.provider != 'replay'
    if ((options.rescore and (options.config or options.check or live or options.model or options.endpoint or options.detail))
            or (options.answer and not options.rescore)):
        parser.error('--rescore can only be combined with --answer')
    if options.check and options.config:
        parser.error('--check runs the complete suite; use --config for one configuration')
    if live and (options.check or not options.config):
        parser.error('Live provider runs require an explicit --config without --check')
    if (options.model or options.endpoint or options.detail) and not live:
        parser.error('--model, --endpoint, and --detail require a live --provider')
    if options.check:
        tests = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
        if not unittest.TextTestRunner().run(tests).wasSuccessful():
            raise SystemExit(1)
    manifest = read_json(ROOT / 'data/manifest.json')
    if options.rescore:
        output = options.rescore.resolve()
        metadata = read_json(output / 'INPUT.json')
        case = metadata['case']
        truth = options.answer or ROOT / 'evaluation/fixtures' / f'{case}.json'
        release_root = metadata['config'].get('frozen_release_root')
        print(score_run(public_input(manifest, case, release_root), read_json(output / 'RESULT.json'), truth, output))
        return
    configs = [ROOT / 'configs' / f'{mode}.json' for mode in ('direct', 'fixed', 'adaptive')] if options.check else [
        options.config or ROOT / 'configs/direct.json']
    runs = [config for path in configs for config in read_json(path)['runs']]
    tool_runs = [config for config in runs if config.get('agent_architecture') == ARCHITECTURE]
    if tool_runs and not live:
        parser.error('tool_loop_v1 uses sealed handoff jobs for offline replies, see docs/tool_loop_v1.md')
    for config in tool_runs:
        ToolPolicy.from_config(config)
    if live and any(config.get('agent_architecture') != ARCHITECTURE and (
            config['mode'] != 'component_aware' or not config.get('retain_object_context')) for config in runs):
        parser.error('Live runs require component_aware with retain_object_context enabled')
    prompts = {'opening': (ROOT / 'prompts/direct.txt').read_text(),
               'review': (ROOT / 'prompts/review.txt').read_text()}
    root = ROOT / 'runs' / timestamp()
    root.mkdir(parents=True)
    run_index = []
    seen = Counter()
    for config in runs:
        case, mode = config['case'], config['mode']
        seen[case, mode] += 1
        output = root / f'{mode}-{case}-{seen[case, mode]:02d}'
        public = public_input(manifest, case, config.get('frozen_release_root'))
        if live:
            mc = dict(config.get('model_config') or {})
            preset = PROVIDER_PRESETS[options.provider]
            model = options.model or mc.get('model') or preset['default_model']
            max_tokens = mc.get('max_output_tokens') or mc.get('max_tokens') or 8192
            image_detail = options.detail or mc.get('image_detail')
            reasoning_effort = mc.get('reasoning_effort')
            timeout = mc.get('timeout', 90)
            endpoint = options.endpoint or mc.get('endpoint')

            def provider_factory(image_directory):
                if options.provider == 'modelscope':
                    return ModelScopeProvider(image_directory, model=model, endpoint=endpoint,
                                              image_detail=image_detail, timeout=timeout, max_tokens=max_tokens)
                return OpenAICompatibleProvider(image_directory, provider=options.provider, model=model,
                                                endpoint=endpoint, image_detail=image_detail,
                                                reasoning_effort=reasoning_effort, timeout=timeout,
                                                max_tokens=max_tokens)

            if config.get('agent_architecture') == ARCHITECTURE:
                from .handoff import advance, initialize
                handoff_config = {key: value for key, value in config.items() if key not in {'case', 'model_config'}}
                initialize(output, case, handoff_config, model)
                advance(output, provider_factory=provider_factory)
                result = read_json(output / 'prediction' / 'RESULT.json')
                run_index.append({'case': case, 'mode': mode, 'path': output.name,
                                  'status': result['status'], 'network_requests': result['network_requests']})
                print(f'{mode:8} {case} {result["status"]}: requests={result["network_requests"]}')
                continue
            config = {**config, 'model_config': {**mc, 'provider': options.provider, 'model': model}}
            provider = provider_factory(output / 'images')
        else:
            provider = replay_provider(config)
        result = execute(public, output, provider, config, prompts)
        save(output / 'INPUT.json', {'case': case, 'layout': manifest['cases'][case]['layout'],
                                    'files': manifest['cases'][case]['files'], 'config': config})
        index_entry = {'case': case, 'mode': mode, 'path': output.name, 'status': result['status']}
        if live:
            index_entry['network_requests'] = result['network_requests']
            print(f'{mode:8} {case} {result["status"]}: requests={result["network_requests"]}')
        else:
            truth = ROOT / 'evaluation/fixtures' / f'{case}.json'
            score = score_run(public, result, truth, output)
            if mode != 'component_aware':
                assert_replay(config, result, score, output)
            final = score['after_trimmer']
            index_entry['score'] = final
            print(f'{mode:8} {case} {result["status"]}: valid={final["valid"]}, '
                  f'electrical={final["electrical"]}, physical={final["physical"]}, F1={final["f1"]}')
        run_index.append(index_entry)
    save(root / 'INDEX.json', run_index)
    print(f'{options.provider if live else "Offline replay"} directory: {root}')


if __name__ == '__main__':
    main()
