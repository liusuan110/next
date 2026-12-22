"""Prepare the two physical inputs and exercise the real tool loop without a model."""
import argparse
import json
from pathlib import Path

from labguardian.cli import ROOT, public_input
from labguardian.executor import execute
from labguardian.files import read_json, save, sha256
from labguardian.physical import prepare
from labguardian.provider import Reply

HERE = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs/physical_single.json'


def predict(folder, sample, output, provider):
    """Same entry for offline testing and a later, explicitly configured reader."""
    manifest = read_json(folder / 'manifest.json')
    if sha256(CONFIG) != manifest['profile_sha256']:
        raise ValueError('single-photo configuration changed since input preparation')
    public = public_input(manifest, sample)
    return execute(public, output, provider, read_json(CONFIG), {})


class SmokeReader:
    """Protocol fixture only. No input labels, API client, key or transport."""
    name = 'offline_protocol_fixture'

    def __init__(self):
        self.steps = iter([
            ('discover', {'objects': [{'id':'R1','category':'resistor','image_id':'obs_01',
                                       'box':[440,430,520,470]}]}),
            ('initial_contacts', {'contacts':{'R1':{'p1':'unknown','p2':'open'}}}),
            ('review', {'action':'inspect_region','arguments':{
                'view_id':'v01','target_ids':['R1'],'paired':False,'rect_native':[1720,1220,2240,1680]}}),
            ('review', {'action':'show_pin_candidates','arguments':{
                'view_id':'v01','object_id':'R1','focus_points':[1950,1420],'rect_native':[1720,1220,2240,1680]}}),
            ('review', {'action':'commit_contacts','arguments':{'edits':[
                {'object_id':'R1','pin':'p1','choice_id':'A','image_id':'tool_002_1'}], 'observations':[]}}),
            ('review', {'action':'finish','arguments':{}}),
        ])

    def complete(self, request):
        expected, response = next(self.steps)
        if request.get('instance_opening_task', request['stage']) != expected:
            raise RuntimeError(str(request.get('contact_errors', request['prompt'])))
        if (request.get('previous_action_result') or {}).get('status') == 'rejected':
            raise RuntimeError(str(request['previous_action_result']))
        return Reply(json.dumps(response).encode(), dispatched=True, delivered=True)


def build(source, out):
    out.mkdir(parents=True)
    specs = read_json(HERE / 'anchors.json')
    photos = {sha256(p):p for p in source.iterdir() if p.suffix.lower() in ('.jpg','.jpeg')}
    manifest = {'cases':{}, 'profile_sha256':sha256(CONFIG), 'anchors_sha256':sha256(HERE / 'anchors.json')}
    for sample, spec in specs.items():
        photo = photos[spec['sha256']]
        folder = out / sample
        folder.mkdir()
        public = folder / 'public'
        audit = prepare(photo, spec, public)
        save(folder / 'calibration.json', dict(method='RGB with 24 numbered empty-socket anchors',
                                              source_sha256=spec['sha256'], rows=audit))
        manifest['cases'][sample] = dict(storage='project', path=str(public.resolve().relative_to(ROOT) if public.resolve().is_relative_to(ROOT) else public.resolve()),
                                          files={p.name:sha256(p) for p in sorted(public.iterdir())})
    save(out / 'manifest.json', manifest)
    for sample in specs:
        folder = out / sample
        mock = folder / 'mock_only'
        result = predict(out, sample, mock, SmokeReader())
        if (result['status'] != 'finished' or result['network_requests'] or result['version'] != 1
                or result['raw']['instances'][0]['pins'][1]['connection_state'] != 'open'
                or result['electrical'] is None):
            raise RuntimeError(str(read_json(mock / 'timeline.json'))[:1100])
        print(sample, 'registered, discovery, contact read, region, candidates and compiler OK (offline fixture)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos',type=Path,default=ROOT.parent.parent / 'image-2')
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    build(args.photos, args.out)
