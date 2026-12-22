"""Offline scoring over a saved prediction and a separately loaded answer."""
from collections import Counter
from copy import deepcopy
from itertools import product

from labguardian import electrical
from labguardian.electrical import score_graphs
from labguardian.compiler import (DEFERRED, SCOPE, adapt_for_compiler,
                                 compile_unoriented_scene, prepare_unoriented_scene)


def score_exported(graph, actual, issues, valid_final=True):
    result = score_graphs(graph, actual, valid_final=valid_final)
    if issues:
        result['topology_exact'] = False
    unknown_objects = sum(x['issue'] == 'category_unknown' for x in issues)
    if unknown_objects and result['valid_final']:
        result['inventory_matches'] = False
        for prefix in ['inventory','discovery']:
            result[prefix+'_fp'] += unknown_objects
            tp,fp,fn = (result[prefix+'_'+key] for key in ['tp','fp','fn'])
            result[prefix+'_precision'] = tp/(tp+fp) if tp+fp else 1.
            result[prefix+'_recall'] = tp/(tp+fn) if tp+fn else 1.
            result[prefix+'_f1'] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
    result['recognition_issues'] = issues
    return result


def score_unoriented_graph(graph, actual, issues=(), *, valid_final=True):
    """Exact within-category exchange search using the unchanged legacy scorer."""
    graph = deepcopy(graph)
    if graph is not None:
        graph['edges'] = {tuple(e) for e in graph['edges']}
    actual = deepcopy(actual);actual['edges'] = {tuple(e) for e in actual['edges']}
    targets = [i for i, c in enumerate((graph or {}).get('components', [])) if c['category'] in DEFERRED]
    if len(targets) > 16:
        raise ValueError('explicit exact-exchange evaluation limit exceeded; do not approximate silently')
    best = None;witness = [];evaluated = 0
    for bits in product((False, True), repeat=len(targets)):
        candidate = deepcopy(graph);swaps = []
        if candidate is not None:
            for terminal in candidate['terminals']:
                terminal['source_pin'] = terminal['pin']
        for index, flip in zip(targets, bits):
            if not flip:continue
            component = candidate['components'][index]
            (la, ia), (lb, ib) = component['pins']
            component['pins'] = [(la, ib), (lb, ia)]
            candidate['terminals'][ia]['pin'] = lb
            candidate['terminals'][ib]['pin'] = la
            swaps.append(component['id'])
        result = score_exported(candidate, actual, list(issues), valid_final=valid_final)
        evaluated += 1
        rank = (result['connection_tp'], result['topology_exact'])
        if best is None or rank > (best['connection_tp'], best['topology_exact']):
            best, witness = result, swaps
    best.update(evaluation_scope=SCOPE, metric_version=SCOPE,
        metric_name='Actual contact topology; LED and capacitor polarity deferred',
        ignored_terminal_identity_categories=sorted(DEFERRED),
        polarity_assignment_claimed=False, within_object_exchange_candidates=evaluated,
        evaluation_exchange_witness=witness,
        terminal_label_warning='Polar labels in alignment are evaluation slots, not inferred polarity. IC and given external port identities remain fixed.')
    return best


def signatures(instances):
    rows=[]
    for obj in instances:
        kind=obj['category']
        symmetric=kind in electrical.SYMMETRIC|DEFERRED|{'wire'}
        pins=sorted(('' if symmetric else p['label'],p.get('connection_state','unknown'),p.get('hole') or '',p.get('external') or '') for p in obj['pins'])
        rows.append((kind,obj.get('package') or '',obj['id'] if kind in electrical.INSTRUMENTS else '',tuple(pins)))
    return Counter(rows)
def score(prediction,truth,known,board):
    actuals,diag=electrical.normalize(truth,known,board)
    if diag['structural_errors']:raise ValueError('Invalid release truth: '+str(diag))
    graph=electrical.compile_nets(actuals,board,{t['external'] for t in known['terminals']})
    if graph['structural_errors'] or graph['unresolved']:raise ValueError('Incomplete release truth')
    try:
        prepared,_=prepare_unoriented_scene(prediction,board)
        physical,_=adapt_for_compiler(prepared)
        rows=physical['instances']
        occupied=[p['hole'] for obj in rows for p in obj['pins'] if p.get('hole') is not None]
        if len(occupied)!=len(set(occupied)):raise ValueError('Multiple pins assigned to the same physical hole')
        compiled=compile_unoriented_scene(prediction,known,board)
    except (TypeError,ValueError,KeyError,AttributeError,IndexError) as e:
        return dict(valid_final=False,electrical_exact=False,physical_exact=False,reason=str(e))
    report=score_unoriented_graph(compiled['graph'],graph,compiled.get('issues',[]))
    target,guess=signatures(actuals),signatures(rows)
    hits=sum((guess&target).values())
    return dict(valid_final=bool(report['valid_final']),electrical_exact=bool(report['topology_exact']),
        connection_f1=report['connection_f1'],physical_exact=(target==guess and report['valid_final']),
        physically_matched_objects=hits,actual_objects=sum(target.values()),submitted_objects=sum(guess.values()))


def grade(scene, truth, known, board, target):
    if scene is None:
        return dict(submitted=False, valid=False, groups=0, electrical=False, physical=False, f1=None)
    result = score(scene, truth, known, board)
    try:
        prepared, _ = prepare_unoriented_scene(scene, board)
        physical, _ = adapt_for_compiler(prepared)
        observed = signatures(o for o in physical['instances'] if any(p.get('hole') for p in o['pins']))
    except (ValueError, TypeError, IndexError, KeyError):
        observed = Counter()
    return dict(submitted=True, valid=result['valid_final'], groups=sum((observed & target).values()),
                electrical=result['electrical_exact'], physical=result['physical_exact'],
                f1=result.get('connection_f1') if result['valid_final'] else None, reason=result.get('reason'))
