#!/usr/bin/env python3
"""Observed-map bundle capacity audit; never opens truth geometry or sensor frames.

Exhaustively tests unions of up to three views. The union of ALL candidates is
an optimistic pruning bound, not a claim about a physically executable mission.
"""
import argparse
import hashlib
import itertools
import json
import math
import pickle
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from covor.explore.completion_opportunity import CompletionOpportunity
from covor.explore.candidate_views import refine_body_views
from covor.explore.depth_observation import camera_for
from covor.explore.entry_objective import TaskContext
from covor.explore.execution_state import array_hashes, atomic_json
from covor.explore.human import Human
from covor.explore.motion import FlightMap, reserve
from covor.explore.policy import candidates
from covor.explore.route_tasks import build_route_tasks
from covor.explore.sensing import camera_pose


class CachedGraph:
    """Read-only memoization of unchanged geometry; utility remains identical."""
    def __init__(self, graph):
        self.graph = graph
        self.cache = {}

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def _raw_neighbors(self, node):
        if node not in self.cache:
            self.cache[node] = list(self.graph._raw_neighbors(node))
        return self.cache[node]


def audit_unions(model, predictions, max_size=3):
    """Exact score union, with monotonic all-view pruning and duplicate caching."""
    n, cells = predictions.shape
    upper = model.target_values(predictions.max(axis=0) if n else np.zeros(cells))
    ideal = model.target_values(np.ones(cells))
    counts = {str(k): dict(total=math.comb(n, k), positive=0, complementary=0)
              for k in range(1, min(max_size, n) + 1)}
    rows = []
    cache = {}
    single = {}
    # If even the all-view union has no route, no subset can have one.
    if upper:
        for k in range(1, min(max_size, n) + 1):
            for combo in itertools.combinations(range(n), k):
                probability = predictions[list(combo)].max(axis=0)
                key = probability.tobytes()
                if key not in cache:
                    cache[key] = model.target_values(probability)
                values = cache[key]
                if k == 1:
                    single[combo[0]] = values
                if not values:
                    continue
                complement = {g: v for g, v in values.items()
                              if not any(single.get(c, {}).get(g, 0) > 0 for c in combo)}
                counts[str(k)]['positive'] += 1
                counts[str(k)]['complementary'] += bool(complement)
                rows.append(dict(indices=list(combo),targets=values,
                                 complementary_targets=complement))
    return dict(all_view_upper=upper, ideal_body_upper=ideal, counts=counts,
                positive_bundles=rows, unique_union_evaluations=len(cache),
                pruned_by_all_view_upper=not bool(upper))


class Schedule:
    """Preserve published trajectories before newly reserved actions."""
    def __init__(self, position, trajectories=()):
        self.position = np.asarray(position)
        self.trajectories = list(trajectories)
        self.end = max([t.end for t in trajectories], default=0.)

    def sample(self, t):
        previous = self.position
        for tr in self.trajectories:
            if t < tr.start:
                return previous
            previous = tr.sample(t)
            if t <= tr.end:
                return previous
        return previous


def schedule_witness(indices, pool, states, flight, cfg, start, horizon):
    """Find a sufficient reservation-safe witness, not an infeasibility proof.

    Permutes visits and drone allocations, preserves pending tasks, and uses
    the existing finite route/reservation search. Unscheduled peers keep their
    published trajectory then hover. Each visit includes the full capture dwell.
    """
    live = [s for s in states if not s['failed'] and s['active']]
    route_cache = {}
    for order in itertools.permutations(indices):
        for allocation in itertools.product(range(len(live)), repeat=len(order)):
            schedules = {s['id']: Schedule(s['p'], [s['traj']] if s['traj'] is not None else [])
                         for s in states}
            ready = {s['id']: max(start, s['task_until'], schedules[s['id']].end) for s in live}
            endpoints = {s['id']: schedules[s['id']].sample(ready[s['id']]) for s in live}
            orientations = {s['id']: (s['traj'].orientation(ready[s['id']]) if s['traj'] is not None
                                      else (s['yaw'], s['pitch'])) for s in live}
            visits = []
            for c, a in zip(order, allocation):
                s = live[a]; drone = s['id']; target = pool[c]
                position = endpoints[drone]
                key = (tuple(position), tuple(target['position']))
                if key not in route_cache:
                    route_cache[key] = flight.avoid([q['p'] for q in states if q['failed']]).route(position, target['position'])
                path = route_cache[key]
                if path is None:
                    break
                yaw, pitch = orientations[drone]
                tr = reserve(path, dict(yaw=yaw, pitch=pitch), target, ready[drone],
                             [v for i, v in schedules.items() if i != drone], cfg['motion'])
                if tr is None or tr.end + cfg['capture_dwell'] > start + horizon:
                    break
                schedules[drone] = Schedule(s['p'], schedules[drone].trajectories + [tr])
                ready[drone] = tr.end + cfg['capture_dwell']
                endpoints[drone] = np.asarray(target['position'])
                orientations[drone] = (target['yaw'], target['pitch'])
                visits.append(dict(candidate=target['id'], drone=drone, departure=tr.start,
                                   arrival=tr.end, capture_end=ready[drone], trajectory=tr.record()))
            else:
                return dict(found=True, visits=visits, finish=max(v['capture_end'] for v in visits))
    return dict(found=False, reason='no witness in bounded route/reservation search; not proof of infeasibility')


def diagnose(parent, cfg, out, horizon=32.):
    begin = perf_counter()
    if (out/'diagnosis.json').exists():
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((parent/'config.json').read_text())
    latest = json.loads((parent/'.execution/latest.json').read_text())
    checkpoint = parent/'.execution'/latest['directory']
    commit = json.loads((checkpoint/'commit.json').read_text())
    # Local trusted experiment pickle; verify committed bytes before loading.
    for name, digest in commit['files'].items():
        assert hashlib.sha256((checkpoint/name).read_bytes()).hexdigest() == digest
    with (checkpoint/'runtime.pkl').open('rb') as f:
        record = pickle.load(f)
    with np.load(parent/'maps'/f"t{record['tick']:05d}.npz") as q:
        lab = q['labels']; ijk = q['ijk']
        layer = {k:q[k] for k in q.files if k not in ('labels','ijk','res','version')}
    assert array_hashes(lab, layer) == record['map_hashes']
    start = record['tick'] * cfg['dt']
    assert start == metadata['configuration']['duration'] == 180.
    states = record['runtime']['states']
    prior = json.loads((parent/'prior.json').read_text())
    print(parent.name, 'verified checkpoint; building graph', flush=True)
    analysis = Human(prior, cfg).analyze(lab, layer, ijk, True)
    flight = FlightMap(lab, ijk, cfg['map_resolution'], cfg['motion'])
    sd = camera_for(cfg)
    pool = candidates(lab, ijk, cfg['map_resolution'], layer, flight, states, cfg,
                      round(start/cfg['assignment_period']), metadata['run_seed'], prior)
    pool = refine_body_views(pool, analysis, lab, layer, ijk, cfg['map_resolution'], sd,
                             cfg, prior, flight=flight, states=states)
    model = CompletionOpportunity(analysis, lab, layer, ijk, cfg['map_resolution'], cfg, prior)
    model.g = CachedGraph(model.g)
    predictions = []
    for c in pool:
        views = [camera_pose(np.asarray(c['position']), c['yaw'], p, cfg['sensor']['baseline'])
                 for p in cfg['candidates']['pitches']]
        predictions.append(model.visibility.point_probabilities(model.points, views, sd)
                           if len(model.points) else np.empty(0))
    predictions = np.asarray(predictions).reshape(len(pool), len(model.points))
    print(parent.name, 'pool', len(pool), 'body cells', len(model.points), flush=True)
    unions = audit_unions(model, predictions)
    print(parent.name, 'union audit', unions['counts'], flush=True)
    # Test inclusion-minimal positive sets. Dominated supersets cannot be the
    # cheapest way to obtain the same target proof under this fixed map.
    minimal = []
    for row in unions['positive_bundles']:
        needed = [g for g in row['targets'] if not any(
            set(old['indices']).issubset(row['indices']) and g in old['targets']
            for old in minimal)]
        if needed:
            row['schedule'] = schedule_witness(row['indices'], pool, states, flight, cfg, start, horizon)
            minimal.append(row)
        else:
            row['schedule'] = dict(found=False, tested=False, reason='dominated by smaller positive proof set')
    context = TaskContext.__new__(TaskContext)
    context.opt = cfg['utility']['task_progress']; context.prior = prior
    context.decisions = {d['goal']:d for d in analysis['decisions']}
    context.query = lambda *args: None
    build_route_tasks(context, analysis)
    g = analysis['graph']; goal_rows = []
    for goal, decision in zip(prior['goals'], analysis['decisions']):
        path = context.value_paths.get(goal['id'], [])
        uncertain = [n for n in path if not g.node_known[n]]
        eligible = [n for n in uncertain if n in model.indices]
        unsupported = [n for n in uncertain if not g.support_layer['support'][tuple(g.xyz[n])]]
        contact_failed = []
        for n in uncertain:
            q = tuple(g.xyz[n]); support = g.support_layer
            if not support['support'][q]:
                continue
            contact = support.get('contact_hit_z_max', support['hit_z_max'])[q]
            bound = np.maximum(support['height'][q] + 3*support['height_std'][q] + .005,
                               -np.inf if g.lab[q] == 1 else contact + .005)
            if not np.isfinite(bound) or bound > g.node_height[n] + 1e-9:
                contact_failed.append(n)
        queried = np.unique(np.concatenate([model.indices[n] for n in eligible])) if eligible else np.empty(0, int)
        union = predictions.max(axis=0) if len(pool) else np.zeros(len(model.points))
        goal_rows.append(dict(goal=goal['id'], floor_z_bounds=goal['floor_z_bounds'],
            verdict=decision['verdict'], potential_path_nodes=len(path),
            unknown_path_nodes=len(uncertain), missing_support_nodes=len(unsupported),
            failed_contact_nodes=len(contact_failed), queried_repairable_body_nodes=len(eligible),
            excluded_or_budget_limited_nodes=len(uncertain)-len(eligible),
            missing_body_cells=len(queried), unseen_by_entire_pool=int(np.sum(union[queried] == 0)),
            singleton_cover=any(r['targets'].get(goal['id'],0)>0 for r in unions['positive_bundles'] if len(r['indices'])==1),
            pair_cover=any(r['targets'].get(goal['id'],0)>0 for r in unions['positive_bundles'] if len(r['indices'])==2),
            triple_cover=any(r['targets'].get(goal['id'],0)>0 for r in unions['positive_bundles'] if len(r['indices'])==3),
            ideal_body_cover=unions['ideal_body_upper'].get(goal['id'],0),
            all_views_cover=unions['all_view_upper'].get(goal['id'],0)))
    result = dict(parent=str(parent), checkpoint_commit=commit, start_time=start, horizon=horizon,
                  map_hashes=record['map_hashes'], candidate_pool=pool,
                  pool_hash=hashlib.sha256(json.dumps(pool,sort_keys=True).encode()).hexdigest(),
                  model_stats=model.stats, goals=goal_rows, **unions, wall_seconds=perf_counter()-begin,
                  interpretation='observed-map planning capacity only; no sensor observations or GT read; no new mission executed; ideal bound limited to existing support and queried body nodes')
    atomic_json(out/'diagnosis.json', result)
    np.savez_compressed(out/'predictions.npz', points=model.points, predictions=predictions)
    print(parent.name, 'DONE', unions['counts'], 'all-view', unions['all_view_upper'], flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/entry_optimization_20261109/round03/precision_v4'))
    p.add_argument('--config', type=Path, default=Path('results/method_search_20261110/opportunity32/config.json'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=[f'scene{s}_seed0_{c}_entry' for s in (0,1,4,8) for c in ('clean','strong')])
    a=p.parse_args(); cfg=json.loads(a.config.read_text()); a.out.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(__file__), *[Path('covor/explore')/name for name in
        ('completion_opportunity.py','entry_objective.py','policy.py','candidate_views.py',
         'route_tasks.py','human.py','motion.py')]]
    source_hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    if any(a.out.glob('*/diagnosis.json')):
        for name, expected in [('config.json',cfg), ('sources.json',source_hashes)]:
            path = a.out/name
            if not path.exists() or json.loads(path.read_text()) != expected:
                raise ValueError(f'existing audit {name} differs; use its frozen sources or a new output path')
    atomic_json(a.out/'config.json',cfg)
    atomic_json(a.out/'sources.json',source_hashes)
    for case in a.cases:
        dest=a.out/case
        if (dest/'diagnosis.json').exists():
            print(case, 'already complete', flush=True); continue
        diagnose(a.root/case, cfg, dest)


if __name__ == '__main__':
    main()
