"""Train-only service statistics, separate LSTM, validation choice, then test."""
from __future__ import annotations

import copy
import gzip
import json
import logging
import math
import platform
import random
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import torch

from subway_crowding.evaluation.baselines import fingerprint, read_samples
from subway_crowding.recommendation.journey import TravelTimes, car_scores, choose_cars
from subway_crowding.service.core import (PILOT, ServiceLSTM, Request, encode, historical_predict,
                                         neural_predict, request_from_sample, segment_seconds, support_key, select_car)
from subway_crowding.training.lstm import configure

LOGGER = logging.getLogger(__name__)
MODELS = ('historical_average', 'lstm')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def derive_cases(samples):
    """Deduplicate M2 observations within each split/run, then move boarding origin.

    Boarding timestamps are proxy USER requested times for that new origin.
    Only adjacent complete observed station snapshots become labels; no imputation.
    """
    runs = defaultdict(dict)
    meta = {}
    for s in samples:
        run = s['run_id']; meta[run] = (s['split'], s['service_date'])
        for item in s['inputs'] + s['targets']:
            t = item['time_seconds']
            if t in runs[run] and runs[run][t] != item:
                raise ValueError('conflicting M2 snapshot')
            runs[run][t] = item
    result=[]
    for run, observations in sorted(runs.items()):
        ordered=sorted(observations.values(),key=lambda x:x['time_seconds'])
        for i,current in enumerate(ordered[:-1]):
            future=[]; previous=current
            for following in ordered[i+1:i+6]:
                if previous['next_station'] != following['current_station'] or not 0 < following['time_seconds']-previous['time_seconds'] <= 1200:
                    break
                future.append(following);previous=following
            if future:
                split,day=meta[run]
                result.append({'sample_id':f"{run}:service:{current['time_seconds']}", 'run_id':run,
                               'split':split,'service_date':day,'origin_station':current['current_station'],
                               'prediction_time_seconds':current['time_seconds'],'inputs':[current],'targets':future})
    return result


def fit_statistics(samples, min_samples=5, min_dates=2):
    samples=list(samples)
    times = TravelTimes()
    for sample in samples:
        times.observe_train(sample)
    times.finalize()
    totals, counts = {}, defaultdict(int)
    coverage = defaultdict(lambda: {'samples': 0, 'dates': set(), 'runs': set()})
    value_count, value_sum, value_sq = 0, 0.0, 0.0
    for sample in derive_cases(samples):
        if sample['split'] != 'train':
            raise ValueError('service statistics require train only')
        origin = sample['origin_station']; following = sample['inputs'][-1]['next_station']
        weekday = date.fromisoformat(sample['service_date']).weekday()
        hour = sample['prediction_time_seconds'] // 3600
        exact = f'{origin}|{following}|{weekday}|{hour}'
        cov = coverage[exact]; cov['samples'] += 1
        cov['dates'].add(sample['service_date']); cov['runs'].add(sample['run_id'])
        actual = np.array([item['cars_percent'] for item in sample['targets']], dtype=np.float64)
        h=len(actual)
        value_count += actual.size; value_sum += actual.sum(); value_sq += np.square(actual).sum()
        for key in (exact, f'{origin}|{following}|{weekday}', f'{origin}|{following}', '*'):
            if key not in totals:
                totals[key] = np.zeros((5, 10), dtype=np.float64)
            totals[key][:h] += actual
            if key not in counts: counts[key]=np.zeros(5,dtype=np.int64)
            counts[key][:h] += 1
    report = times.report()
    mean = float(value_sum / value_count)
    return {'task': 'service_schedule_only_v1', 'fit_split': 'train',
            'station_order': report['station_order'],
            'stations': {s: i+1 for i, s in enumerate(report['station_order'])},
            'edge_seconds': {f"{e['origin']}|{e['destination']}": e['mean_seconds'] for e in report['edges']},
            'travel_times': report, 'mean': mean,
            'scale': max(math.sqrt(float(value_sq / value_count) - mean ** 2), 1e-6),
            'historical': {k: (v / np.maximum(counts[k][:,None],1)).tolist() for k, v in totals.items()},
            'historical_counts': {k:v.tolist() for k,v in counts.items()},
            'coverage': {k: {'samples': v['samples'], 'dates': len(v['dates']), 'runs': len(v['runs'])} for k,v in coverage.items()},
            'support_limits': {'samples': min_samples, 'dates': min_dates},
            'scaler': 'scalar mean/std of train targets only, valid supervised label scaling'}


def data_tensors(samples, stats):
    requests = [request_from_sample(s, stats,len(s['targets'])) for s in samples]
    numeric, categorical = encode(requests, stats,pad_to=5)
    actual=torch.zeros((len(samples),5,10),dtype=torch.float32)
    mask=torch.zeros((len(samples),5,10),dtype=torch.bool)
    for i,s in enumerate(samples):
        h=len(s['targets']);actual[i,:h]=torch.tensor([t['cars_percent'] for t in s['targets']]);mask[i,:h]=True
    return requests, numeric, categorical, actual, mask


def train(data_dir, out, config):
    configure(config['seed'], config['threads'])
    manifest = json.loads((data_dir / 'manifest.json').read_text(encoding='utf-8'))
    samples = list(read_samples(data_dir / 'train.jsonl.gz', 'train'))
    validation = list(read_samples(data_dir / 'val.jsonl.gz', 'val'))
    if len(samples) != manifest['sample_counts']['train'] or len(validation) != manifest['sample_counts']['val']:
        raise ValueError('M2 sample counts changed')
    stats = fit_statistics(samples, config['min_support_samples'], config['min_support_dates'])
    write(out / 'statistics.json', stats)
    training_cases=derive_cases(samples); validation_cases=derive_cases(validation)
    _, numeric, categorical, actual, mask = data_tensors(training_cases, stats)
    _, vn, vc, vy, vm = data_tensors(validation_cases, stats)
    del samples, validation
    model = ServiceLSTM(len(stats['stations']), config['hidden_size'], config['embedding_size'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    generator = torch.Generator().manual_seed(config['seed'])
    best, stale, history, state, best_epoch = math.inf, 0, [], None, 0
    started = time.perf_counter()
    for epoch in range(1, config['max_epochs']+1):
        model.train(); loss_sum = 0.0
        for idx in torch.randperm(len(actual), generator=generator).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            errors=(model(numeric[idx], categorical[idx])-(actual[idx]-stats['mean'])/stats['scale']).abs()
            loss = errors[mask[idx]].mean()
            if not torch.isfinite(loss):
                raise ValueError('non-finite service training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step(); loss_sum += loss.item() * mask[idx].sum().item()
        model.eval(); error = 0.0
        with torch.inference_mode():
            for start in range(0, len(vy), config['batch_size']):
                prediction = (model(vn[start:start+config['batch_size']], vc[start:start+config['batch_size']])*stats['scale']+stats['mean']).clamp_min(0)
                error += (prediction.double()-vy[start:start+config['batch_size']].double()).abs()[vm[start:start+config['batch_size']]].sum().item()
        val_mae = error / vm.sum().item()
        history.append({'epoch': epoch, 'train_unclipped_mae': loss_sum / mask.sum().item() * stats['scale'], 'val_mae': val_mae})
        LOGGER.info('Service epoch %02d train %.4f val %.4f', epoch, history[-1]['train_unclipped_mae'], val_mae)
        if val_mae < best:
            best, best_epoch, stale, state = val_mae, epoch, 0, copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if stale >= config['patience']:
            break
    checkpoint = {'model_type': 'service_schedule_lstm', 'config': config, 'state_dict': state,
                  'best_epoch': best_epoch, 'best_val_mae': best, 'history': history,
                  'training_seconds': time.perf_counter()-started, 'parameter_count': sum(p.numel() for p in model.parameters()),
                  'training_input_sha256': {p: fingerprint(data_dir / p) for p in ('train.jsonl.gz','val.jsonl.gz','manifest.json')},
                  'statistics_sha256': fingerprint(out / 'statistics.json'),
                  'source_sha256': {p: fingerprint(Path(__file__).parent / p) for p in ('core.py','pipeline.py')},
                  'environment': {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__, 'device': 'cpu'},
                  'features': 'origin/known planned future station embeddings; origin clock sin/cos; weekday onehot; horizon/5',
                  'selection': 'epoch: masked all derived validation label MAE, never test', 'manifest': manifest,
                  'service_view': {'train_origins':len(training_cases),'val_origins':len(validation_cases),
                                   'train_label_cells':int(mask.sum()),'val_label_cells':int(vm.sum()),
                                   'deduplication':'run + boarding observation timestamp; up to 5 observed future stations'}}
    torch.save(checkpoint, out / 'service_lstm.pt')
    write(out / 'training.json', {k:v for k,v in checkpoint.items() if k != 'state_dict'})
    return checkpoint, stats


def metric(actual, predicted, weights):
    means, peaks = car_scores(predicted, weights)
    chosen = choose_cars(means, peaks)-1
    actual_means, _ = car_scores(actual, weights)
    exposure = actual_means[np.arange(len(actual)), chosen]
    regret = exposure - actual_means.min(axis=1)
    error = predicted - actual
    return {'samples': len(actual), 'cells': actual.size, 'mae': float(np.abs(error).mean()),
            'rmse': float(np.sqrt(np.square(error).mean())), 'mean_regret': float(regret.mean()),
            'top1': float((regret <= 1e-9).mean()), 'mean_actual_exposure': float(exposure.mean()),
            'oracle_exposure': float(actual_means.min(axis=1).mean())}, (chosen+1, regret)


def pool(parts):
    n = sum(p['samples'] for p in parts); cells = sum(p['cells'] for p in parts)
    if not n:
        raise ValueError('no supported service evaluation journeys')
    return {'samples': n, 'cells': cells,
            'mae': sum(p['mae']*p['cells'] for p in parts)/cells,
            'rmse': math.sqrt(sum(p['rmse']**2*p['cells'] for p in parts)/cells),
            **{k: sum(p[k]*p['samples'] for p in parts)/n for k in
               ('mean_regret','top1','mean_actual_exposure','oracle_exposure')}}


def evaluate_split(data_dir, split, model, stats, config, out, extra_models=None):
    forecasters={'lstm':model, **(extra_models or {})}
    names=('historical_average',*forecasters)
    samples = list(read_samples(data_dir / f'{split}.jsonl.gz', split))
    requests = [request_from_sample(s, stats) for s in samples]
    actual = np.asarray([[t['cars_percent'] for t in s['targets']] for s in samples], dtype=np.float64)
    predictions = {'historical_average': np.stack([historical_predict(r, stats) for r in requests])}
    for name,network in forecasters.items():
        predictions[name]=np.concatenate([neural_predict(network,requests[i:i+config['batch_size']],stats)
                                          for i in range(0,len(requests),config['batch_size'])])
    weights = np.stack([segment_seconds(r, stats) for r in requests])
    result = {'original_windows': len(samples), 'all': {
        str(h):{m:metric(actual[:,:h],p[:,:h],weights[:,:h])[0] for m,p in predictions.items()} for h in range(1,6)},
        'demo': {}, 'demo_groups': {}, 'demo_support': {}}
    original=(samples,actual,predictions)
    # The public service also permits boarding inside the pilot, not only its first station.
    service_cases=derive_cases(samples)
    result['derived_origins']=len(service_cases)
    samples=[s for s in service_cases if s['origin_station'] in PILOT[:-1]
             and s['inputs'][-1]['next_station']==PILOT[PILOT.index(s['origin_station'])+1]]
    requests,numeric,categorical,targets,_=data_tensors(samples,stats)
    actual=targets.numpy().astype(np.float64)
    neural={}
    with torch.inference_mode():
        for name,network in forecasters.items():
            network.eval()
            neural[name]=np.concatenate([((network(numeric[i:i+config['batch_size']],categorical[i:i+config['batch_size']])*stats['scale']+stats['mean']).clamp_min(0)).numpy()
                                         for i in range(0,len(samples),config['batch_size'])]).astype(np.float64)
    historical=np.zeros_like(actual);weights=np.ones((len(samples),5),dtype=np.float64)
    for i,r in enumerate(requests):
        h=len(r.path)-1;historical[i,:h]=historical_predict(r,stats);weights[i,:h]=segment_seconds(r,stats)
    predictions={'historical_average':historical,**neural}
    max_length, supported = [], []
    for r in requests:
        if r.path[0] in PILOT[:-1] and r.path[1] == PILOT[PILOT.index(r.path[0])+1]:
            max_length.append(min(len(r.path)-1,5-PILOT.index(r.path[0])))
        else:
            max_length.append(0)
        cov = stats['coverage'].get(support_key(r), {'samples':0,'dates':0})
        supported.append(cov['samples'] >= config['min_support_samples'] and cov['dates'] >= config['min_support_dates'])
    max_length, supported = np.asarray(max_length), np.asarray(supported)
    cases = []
    for h in range(1,6):
        eligible = max_length >= h; mask = eligible & supported
        result['demo_support'][str(h)] = {'eligible': int(eligible.sum()), 'supported': int(mask.sum()), 'rejected': int((eligible & ~supported).sum())}
        result['demo'][str(h)] = {m: metric(actual[mask,:h], p[mask,:h], weights[mask,:h])[0] for m,p in predictions.items()}
        scored = {m: metric(actual[mask,:h], p[mask,:h], weights[mask,:h])[1] for m,p in predictions.items()}
        indices = np.flatnonzero(mask)
        actual_scores,_=car_scores(actual[mask,:h],weights[mask,:h])
        predicted_scores={m:car_scores(p[mask,:h],weights[mask,:h])[0] for m,p in predictions.items()}
        for local, idx in enumerate(indices):
            r = requests[idx]
            cases.append({'sample_id': samples[idx]['sample_id'], 'date': samples[idx]['service_date'], 'horizon': h,
                          'path': list(r.path[:h+1]), 'weekday':r.weekday, 'seconds':r.seconds,
                          'models': {m:{'car':int(v[0][local]),'regret':float(v[1][local])} for m,v in scored.items()}})
            if extra_models is not None:
                cases[-1]['actual_car_scores']=actual_scores[local].tolist()
                cases[-1]['actual_first_segment']=actual[idx,0].tolist()
                for m,p in predictions.items():
                    value=cases[-1]['models'][m]
                    value['predicted_car_scores']=predicted_scores[m][local].tolist()
                    value['predicted_first_segment']=p[idx,0].tolist()
                    value['early_car']=select_car(p[idx,:h],weights[idx,:h],'early_space')
        # Marginal diagnostics on supported deployed requests, pooled below across lengths.
        keys = defaultdict(list)
        for idx in indices:
            r = requests[idx]
            keys[f'origin:{r.path[0]}'].append(idx)
            keys[f'hour:{r.seconds//3600:02d}'].append(idx)
            keys[f'weekday:{r.weekday}'].append(idx)
            keys[f'journey:{r.path[0]}→{r.path[h]}'].append(idx)
        for name, ids in keys.items():
            result['demo_groups'].setdefault(name, {m:[] for m in names})
            for m,p in predictions.items():
                result['demo_groups'][name][m].append(metric(actual[ids,:h],p[ids,:h],weights[ids,:h])[0])
    result['demo_pooled'] = {m:pool([v[m] for v in result['demo'].values()]) for m in names}
    result['demo_groups'] = {k:{m:pool(parts) for m,parts in v.items()} for k,v in result['demo_groups'].items()}
    samples,actual,predictions=original
    result['all_5_by_target_station'] = {}
    station_ids = defaultdict(list)
    for i,s in enumerate(samples):
        for h,t in enumerate(s['targets']): station_ids[t['current_station']].append((i,h))
    # Prediction-only station, actual-level and horizon diagnostics use observed labels only for scoring.
    error_groups = defaultdict(list)
    for station, ids in station_ids.items():
        ii, hh = zip(*ids)
        result['all_5_by_target_station'][station] = {m:{'cells':len(ids)*10,
            'mae':float(np.abs(p[ii,hh]-actual[ii,hh]).mean()),
            'rmse':float(np.sqrt(np.square(p[ii,hh]-actual[ii,hh]).mean()))} for m,p in predictions.items()}
    result['actual_crowding_bands'] = {}
    for a,b in ((0,30),(30,60),(60,100),(100,math.inf)):
        mask = (actual >= a) & (actual < b)
        if mask.any():
            result['actual_crowding_bands'][f'{a}-{b}'] = {m:{'cells':int(mask.sum()),'mae':float(np.abs(p[mask]-actual[mask]).mean()),
                'rmse':float(np.sqrt(np.square(p[mask]-actual[mask]).mean()))} for m,p in predictions.items()}
    # Cluster uncertainty for the deployed request mixture; repeated horizons stay within date.
    daily = defaultdict(lambda:{m:[] for m in names})
    for c in cases:
        for m in names: daily[c['date']][m].append(c['models'][m]['regret'])
    rng = random.Random(config['seed']); values=list(daily.values()); differences=[]
    for _ in range(2000):
        draw=rng.choices(values,k=len(values)); total=sum(len(d['lstm']) for d in draw)
        differences.append(sum(sum(d['lstm'])-sum(d['historical_average']) for d in draw)/total)
    differences.sort()
    result['demo_lstm_minus_ha_regret_95ci']=[differences[49],differences[1949]]
    if extra_models is not None:
        intervals={}
        for left,right in [('transformer','historical_average'),('transformer','lstm')]:
            rng=random.Random(config['seed']);estimates=[]
            for _ in range(2000):
                draw=rng.choices(values,k=len(values));total=sum(len(d[left]) for d in draw)
                estimates.append(sum(sum(d[left])-sum(d[right]) for d in draw)/total)
            estimates.sort();intervals[f'{left}_minus_{right}']=[estimates[49],estimates[1949]]
        result['paired_regret_95ci']=intervals
    result['evaluation_dates'] = len(daily)
    with gzip.open(out / f'{split}_journeys.jsonl.gz','wt',encoding='utf-8') as f:
        for case in cases: f.write(json.dumps(case,ensure_ascii=False)+'\n')
    return result


def run(data_dir, out, config, checkpoint_only=False):
    out.mkdir(parents=True,exist_ok=True)
    if checkpoint_only:
        state=torch.load(out/'service_lstm.pt',map_location='cpu',weights_only=True)
        config=state['config']; stats=json.loads((out/'statistics.json').read_text(encoding='utf-8'))
        configure(config['seed'],config['threads'])
        for name,digest in state['training_input_sha256'].items():
            if fingerprint(data_dir/name)!=digest: raise ValueError('training input changed')
        if fingerprint(out/'statistics.json')!=state['statistics_sha256']: raise ValueError('statistics changed')
    else:
        state,stats=train(data_dir,out,config)
    model=ServiceLSTM(len(stats['stations']),config['hidden_size'],config['embedding_size'])
    model.load_state_dict(state['state_dict']); model.eval()
    validation=evaluate_split(data_dir,'val',model,stats,config,out)
    selected=min(MODELS,key=lambda m:validation['demo_pooled'][m]['mean_regret'])
    selection={'task':'service_schedule_only_v1','selected_model':selected,
               'rule':'minimum validation supported demo pooled Regret; tie prefers HA; epoch by all val MAE',
               'scope':'all supported 1..5 station subjourneys within pilot direction; equal weight per request',
               'thresholds_fixed_before_test': {'samples':config['min_support_samples'],'dates':config['min_support_dates']},
               'validation':validation['demo_pooled'], 'test_used':False}
    # Freeze this choice to disk before loading test. Replay must produce the same choice.
    if checkpoint_only and (out/'selection.json').exists():
        if json.loads((out/'selection.json').read_text(encoding='utf-8')) != selection: raise ValueError('selection changed on replay')
    write(out/'selection.json',selection)
    LOGGER.info('Frozen validation choice: %s; now evaluating test',selected)
    test=evaluate_split(data_dir,'test',model,stats,config,out)
    evaluation={'task':'service_schedule_only_v1','unit':'percentage_points','selection':selection,
                'splits':{'val':validation,'test':test},
                'input_sha256':{p:fingerprint(data_dir/p) for p in ('manifest.json','train.jsonl.gz','val.jsonl.gz','test.jsonl.gz')},
                'checkpoint_sha256':fingerprint(out/'service_lstm.pt'),
                'zero_policy':'retain zero observations; no missing values imputed',
                'limitations':['not a real-time train forecast','same M2 complete-window selection bias',
                               'test period already explored in M3-M7; no fresh independent holdout',
                               'right-end crowding mapping and train mean time are exposure proxies',
                               'one seed; no weather/demand inputs; public future dates reuse weekday patterns']}
    write(out/'evaluation.json',evaluation)
    files=('statistics.json','service_lstm.pt')
    write(out/'bundle.json',{'task':'service_schedule_only_v1','version':'m8-v1-'+fingerprint(out/'service_lstm.pt')[:10],
                            'selected_model':selected,'files':{p:fingerprint(out/p) for p in files},
                            'data_period':'2026-06-01 ~ 2026-07-31','pilot':list(PILOT),
                            'test_demo':test['demo_pooled'][selected], 'selection_rule':selection['rule']})
    return evaluation
