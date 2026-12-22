"""Offline post-run scoring. Never import reference records into model inputs."""
from collections import Counter
from itertools import combinations
from argparse import ArgumentParser
from .calibrate import OUT,ROOT,BASE,read_json,save,sha256
from .jumpers import score as pair_score
from labguardian.electrical import compile_nets,score_graphs,CATALOG
from labguardian.physical import node_map
from labguardian.cli import public_input

# Photo-based draft, in positional ruler coordinates, independent of ink colors.
# None means visible open. Aliases R1 etc below denote photo positions, not schematic roles.
dip='f24 f25 f26 f27 e27 e26 e25 e24'
integrator=dict(U=dip,R1='d22 d26',R2='i26 bot-21',C1='c22 c26',
                W1='e22 h25',W2='bot+24 g27',W3='top+20 b25')
amp=dict(U=dip,R1='h22 h25',R2='i25 i29',R3='j26 bot+21',
         W1='top-20 c25',W2='f29 d26',W3='j27 bot-23')
rc=dict(R1='a13 a17',R2='c17 c21',C1='d17 f17',C2='e21 g21',W1='h17 bot+13',W2='h21 bot+16')
def without(r,k):return {a:b for a,b in r.items() if a!=k}
draft={
 'B01':dict(integrator,C1='open c22'),'B03':integrator,
 'B05':dict(integrator,R1='d18 d22'),'B06':dict(integrator,R1='d21 d24'),
 'B07':amp,'B08':without(amp,'W1'),'B09':dict(without(amp,'W1'),W2='f29 c29'),
 'B11':dict(amp,W2='g29 c33'),'B12':without(rc,'W2'),
 'B13':dict(rc,R2='b19 c23'),'B14':rc}

def components(s):
    out=[]
    for ident,holes in draft[s].items():
        cat=dict(U='ic',R='resistor',W='wire',C='capacitor')[ident[0]]
        pins=[dict(label=k,hole=None if h=='open' else h,external=None,
                   connection_state='open' if h=='open' else 'board_contact')
              for k,h in zip(CATALOG[cat],holes.split(),strict=True)]
        obj=dict(id=ident,category=cat,pins=pins)
        if cat=='ic':obj['package']='DIP8'
        out.append(obj)
    return out

def board(s):
    folder=public_input(read_json(OUT/'manifest.json'),s)
    return {h:n for n,hs in read_json(folder/'postprocess_board.json')['static_conductive_groups'].items() for h in hs}

def signatures(objects):
    # Whole-component location, exchange symmetric ends but never permute DIP pins.
    def signature(o):
        pins=sorted(o['pins'],key=lambda p:p['label'])
        ends=[p.get('hole') or p['connection_state'] for p in pins]
        if o['category'] in ('wire','capacitor','resistor'): ends.sort()
        return o['category'],tuple(ends)
    return Counter(map(signature,objects))

def evaluate(s,pred,finished=True):
    b=board(s);true=components(s)
    actual=compile_nets(true,b,set())
    g=compile_nets(pred,b,set())
    result=score_graphs(g,actual,valid_final=finished)
    hits=signatures(pred) & signatures(true) if result['valid_final'] else Counter()
    return dict(topology_exact=result['topology_exact'],connection_f1=result['connection_f1'],
        tp=result['connection_tp'],fp=result['connection_fp'],fn=result['connection_fn'],
        valid=result['valid_final'],unresolved=result['unresolved'],full_component_hits=sum(hits.values()),
        expected_components=len(true),predicted_components=len(pred),
        strict_board=bool(result['valid_final'] and signatures(pred)==signatures(true)))

def evaluate_pairs(batch):
    ref=read_json(OUT/'review_pairs.json');scale=read_json(OUT/'jumpers.json')
    if set(batch)-set(ref):raise ValueError('unexpected case')
    rows={s:pair_score(batch.get(s,[]),a,scale[s]['pitch_px']) for s,a in ref.items()}
    tp,fp,fn=[sum(r[f] for r in rows.values()) for f in ('tp','fp','fn')]
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),
                missing=sorted(set(ref)-set(batch)),cases=rows)
if __name__=='__main__':
    import json
    ap=ArgumentParser();ap.add_argument('case',choices=list(draft)+['pairs']);ap.add_argument('prediction')
    args=ap.parse_args()
    with open(args.prediction) as stream:data=json.load(stream)
    if args.case=='pairs':result=evaluate_pairs(data)
    else:result=evaluate(args.case,(data.get('processed') or {}).get('instances',[]),data['status']=='finished')
    print(json.dumps(result,indent=2))
