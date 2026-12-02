"""34% comfort operational definition: threshold policies and empirical probability.

No seat claims. Never modifies trained M8 models or the serving app.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.recommendation.journey import car_scores,choose_cars
from subway_crowding.service.core import historical_predict,model_from_config
from subway_crowding.service.decision_learning import cohort,predict
from subway_crowding.service.pipeline import write
from subway_crowding.training.lstm import configure


def threshold_cars(prediction,seconds,threshold=34.):
    means,peaks=car_scores(prediction,seconds)
    excess,_=car_scores(np.maximum(prediction-threshold,0),seconds)
    candidates=np.abs(excess-excess.min(axis=1)[:,None])<=1e-9
    best_peak=np.where(candidates,peaks,np.inf).min(axis=1)
    candidates&=np.abs(peaks-best_peak[:,None])<=1e-9
    best_mean=np.where(candidates,means,np.inf).min(axis=1)
    candidates&=np.abs(means-best_mean[:,None])<=1e-9
    return candidates.argmax(axis=1)+1


class HistoricalComfort:
    """Train-only event probability with hierarchical shrinkage, no real-time inputs."""
    def __init__(self,config):
        self.config=config;self.groups={}

    @staticmethod
    def keys(request,h):
        a,b=request.path[:2];day=request.weekday;hour=request.seconds//3600
        return [f'*|{h}',f'{a}|{b}|{h}',f'{a}|{b}|{day}|{h}',f'{a}|{b}|{day}|{hour}|{h}']

    def fit(self,data,split='train'):
        if split!='train':raise ValueError('comfort probability requires train only')
        if not data['dates'] or any(not '2026-06-01'<=day<='2026-07-12' for day in data['dates']):
            raise ValueError('comfort probability contains dates outside train')
        y=data['actual'].numpy();valid=data['mask'][:,:,0].numpy()
        for i,request in enumerate(data['requests']):
            for h in range(1,6):
                if not valid[i,h-1]:continue
                success=(y[i,:h].max(axis=0)<=self.config['threshold_percent']).astype(np.int64)
                for key in self.keys(request,h):
                    bucket=self.groups.setdefault(key,{'samples':0,'success':np.zeros(10,dtype=np.int64),'dates':set()})
                    bucket['samples']+=1;bucket['success']+=success;bucket['dates'].add(data['dates'][i])
        return self

    def probabilities(self,request,h):
        keys=self.keys(request,h);base=self.groups[keys[0]]
        p=(base['success']+1)/(base['samples']+2)
        for key in keys[1:]:
            value=self.groups.get(key)
            if value is None or value['samples']<self.config['probability_min_samples'] or len(value['dates'])<self.config['probability_min_dates']:continue
            strength=self.config['probability_prior_strength']
            p=(value['success']+strength*p)/(value['samples']+strength)
        return p

    def report(self):
        return {'fit_split':'train','config':self.config,
                'groups':{k:{'samples':v['samples'],'success':v['success'].tolist(),'dates':len(v['dates'])} for k,v in self.groups.items()}}


def forecast_all(data,stats,base):
    values={'historical_average':np.zeros_like(data['actual'].numpy(),dtype=np.float64)}
    for i,request in enumerate(data['requests']):values['historical_average'][i,:len(request.path)-1]=historical_predict(request,stats)
    for architecture in ('lstm','transformer'):
        state=torch.load(base/f'service_{architecture}.pt',map_location='cpu',weights_only=True)
        if fingerprint(base/'statistics.json')!=state['statistics_sha256']:raise ValueError('incompatible statistics')
        model=model_from_config(architecture,stats,state['config']);model.load_state_dict(state['state_dict'])
        values[architecture]=predict(model,data,stats,512)
    return values


def expand(data,predictions,probability,threshold):
    parts=defaultdict(list)
    for h in range(1,6):
        keep=data['mask'][:,h-1,0].numpy();ids=np.flatnonzero(keep)
        y=data['actual'].numpy()[keep,:h].astype(np.float64);w=data['weights'][keep,:h]
        means,peaks=car_scores(y,w);excess,_=car_scores(np.maximum(y-threshold,0),w)
        probabilities=np.stack([probability.probabilities(data['requests'][i],h) for i in ids])
        ha_means=None
        for model,p in predictions.items():
            chosen_prediction=p[keep,:h];pred_means,pred_peaks=car_scores(chosen_prediction,w)
            if model=='historical_average':ha_means=pred_means
            for policy in ('mean','threshold'):
                name=f'{model}_{policy}'
                car=choose_cars(pred_means,pred_peaks) if policy=='mean' else threshold_cars(chosen_prediction,w,threshold)
                chosen=car-1
                parts[name+'_car'].append(car)
                parts[name+'_declared'].append(pred_peaks[np.arange(len(car)),chosen]<=threshold)
        # Probability ties prefer lower HA mean and then lower car, never random.
        candidates=np.abs(probabilities-probabilities.max(axis=1)[:,None])<=1e-12
        lowest=np.where(candidates,ha_means,np.inf).min(axis=1)
        candidates&=np.abs(ha_means-lowest[:,None])<=1e-9
        car=candidates.argmax(axis=1)+1
        parts['historical_probability_car'].append(car)
        parts['historical_probability_declared'].append(probabilities[np.arange(len(car)),car-1]>=.8)
        parts['probabilities'].append(probabilities)
        for key,value in [('actual_mean',means),('actual_peak',peaks),('actual_excess',excess),
                          ('actual_first',y[:,0]),('any_zero',(y==0).any(axis=(1,2)))]:parts[key].append(value)
        parts['horizon'].append(np.full(len(ids),h))
        parts['dates'].append(np.array(data['dates'])[keep])
        parts['ids'].append(np.array(data['ids'])[keep])
        parts['weekday'].append(np.array([data['requests'][i].weekday for i in ids]))
        parts['hour'].append(np.array([data['requests'][i].seconds//3600 for i in ids]))
        parts['origin'].append(np.array([data['requests'][i].path[0] for i in ids]))
    return {k:np.concatenate(v) for k,v in parts.items()}


def choices(expanded):
    result={'fixed_8':np.full(len(expanded['horizon']),8)}
    result.update({k[:-4]:v for k,v in expanded.items() if k.endswith('_car')})
    return result


def metrics(data,car,threshold,mask=None,declared=None):
    mask=np.ones(len(car),dtype=bool) if mask is None else mask
    if not mask.any():return None
    selected=car[mask]-1;row=np.arange(len(selected))
    peaks=data['actual_peak'][mask];means=data['actual_mean'][mask];excess=data['actual_excess'][mask]
    feasible=peaks<=threshold;any_feasible=feasible.any(axis=1);all_feasible=feasible.all(axis=1)
    success=feasible[row,selected];loss=excess[row,selected]
    result={'requests':len(selected),'all_segment_success':float(success.mean()),
            'weighted_mean_success':float((means[row,selected]<=threshold).mean()),
            'first_segment_success':float((data['actual_first'][mask][row,selected]<=threshold).mean()),
            'any_feasible_fraction':float(any_feasible.mean()),'all_cars_feasible_fraction':float(all_feasible.mean()),
            'success_when_feasible':float(success[any_feasible].mean()) if any_feasible.any() else None,
            'missed_feasible_fraction':float((any_feasible&~success).mean()),
            'threshold_excess':float(loss.mean()),'threshold_regret':float((loss-excess.min(axis=1)).mean()),
            'original_mean_regret':float((means[row,selected]-means.min(axis=1)).mean()),
            'chosen_peak_mean':float(peaks[row,selected].mean()),'car8_fraction':float((selected==7).mean()),
            'car_counts':{str(k+1):int(v) for k,v in sorted(Counter(selected).items())},
            'declared_coverage':None,'declared_precision':None,'declared_success_per_all_requests':None}
    if declared is not None:
        claimed=declared[mask]
        result.update(declared_coverage=float(claimed.mean()),declared_precision=float(success[claimed].mean()) if claimed.any() else None,
                      declared_success_per_all_requests=float((claimed&success).mean()))
    return result


def compare(data,car,reference,threshold,config):
    row=np.arange(len(car));outcomes=data['actual_peak']<=threshold
    left=outcomes[row,car-1];right=outcomes[row,reference-1]
    excess=data['actual_excess'];loss=excess[row,car-1]-excess[row,reference-1]
    daily=[]
    for day in sorted(set(data['dates'])):
        mask=data['dates']==day;daily.append((int(mask.sum()),float((left.astype(float)-right)[mask].sum()),float(loss[mask].sum())))
    rng=random.Random(config['bootstrap_seed']);success_delta=[];loss_delta=[]
    for _ in range(config['bootstrap_replicates']):
        draw=rng.choices(daily,k=len(daily));n=sum(x[0] for x in draw)
        success_delta.append(sum(x[1] for x in draw)/n);loss_delta.append(sum(x[2] for x in draw)/n)
    return {'success_difference':float(left.mean()-right.mean()),
            'success_difference_95ci':np.quantile(success_delta,[.025,.975]).tolist(),
            'threshold_excess_difference':float(loss.mean()),'threshold_excess_difference_95ci':np.quantile(loss_delta,[.025,.975]).tolist(),
            'rescued':int((left&~right).sum()),'harmed':int((~left&right).sum()),'changed_cars':int((car!=reference).sum())}


def run(data_dir,base,out,config):
    out.mkdir(parents=True,exist_ok=True);configure(42,4)
    stats=json.loads((base/'statistics.json').read_text(encoding='utf-8'));threshold=config['threshold_percent']
    training=cohort(data_dir,'train',stats);validation=cohort(data_dir,'val',stats)
    model=HistoricalComfort(config).fit(training)
    write(out/'historical_comfort.json',model.report())
    val=expand(validation,forecast_all(validation,stats,base),model,threshold)
    val_choices=choices(val)
    val_metrics={name:metrics(val,car,threshold,declared=val.get(name+'_declared')) for name,car in val_choices.items()}
    selected=min(val_metrics,key=lambda n:(-val_metrics[n]['all_segment_success'],val_metrics[n]['threshold_excess']))
    selection={'selected':selected,'test_used':False,'rule':config['validation_selection'],'validation':val_metrics}
    write(out/'selection.json',selection)
    # Freeze choice before reading test; do not tune threshold/policies after these scores.
    testing=cohort(data_dir,'test',stats)
    test=expand(testing,forecast_all(testing,stats,base),model,threshold)
    cohorts={'val':val,'test':test};results={}
    for split,data in cohorts.items():
        policy=choices(data);feasible=data['actual_peak']<=threshold;weekday=data['weekday']<5
        am,pm=config['rush_am'],config['rush_pm']
        groups={'all':np.ones(len(data['horizon']),dtype=bool),'no_zero':~data['any_zero'],
                'weekday_am':weekday&(data['hour']>=am[0])&(data['hour']<am[1]),
                'weekday_pm':weekday&(data['hour']>=pm[0])&(data['hour']<pm[1]),
                'weekend':~weekday,'discriminating_feasible':feasible.any(axis=1)&~feasible.all(axis=1),
                'fixed8_fails_other_feasible':~feasible[:,7]&feasible.any(axis=1),
                'no_feasible_car':~feasible.any(axis=1)}
        for h in range(1,6):groups[f'horizon:{h}']=data['horizon']==h
        for hour in sorted(set(data['hour'])):groups[f'hour:{hour:02d}']=data['hour']==hour
        for origin in sorted(set(data['origin'])):groups['origin:'+origin]=data['origin']==origin
        results[split]={'policies':{name:metrics(data,car,threshold,declared=data.get(name+'_declared')) for name,car in policy.items()},
                        'groups':{group:{name:metrics(data,car,threshold,mask,data.get(name+'_declared')) for name,car in policy.items()} for group,mask in groups.items()},
                        'comparisons':{name:{ref:compare(data,car,policy[ref],threshold,config) for ref in ('fixed_8','lstm_mean') if ref!=name}
                                       for name,car in policy.items() if name!='fixed_8'},
                        'oracle':{'requests':len(data['horizon']),'any_feasible_fraction':float(feasible.any(axis=1).mean()),
                                  'all_cars_feasible_fraction':float(feasible.all(axis=1).mean()),
                                  'mean_feasible_car_count':float(feasible.sum(axis=1).mean())},
                        'probability_brier_all_cars':float(np.square(data['probabilities']-feasible).mean())}
        np.savez_compressed(out/f'{split}_comfort_cases.npz',**data)
    result={'config':config,'selection':selection,'splits':results,'train_origins':len(training['actual']),
            'protocol_sha256':fingerprint(out/'protocol.json'), 'source_sha256':fingerprint(Path(__file__)),
            'limitations':['34 is an operational comfort criterion, not seat availability','July test previously explored',
                           'right-end observations and train mean travel times are proxies','no serving app changes',
                           'all policies evaluated on identical requests; declarations evaluated separately from full-coverage choices']}
    write(out/'evaluation.json',result)
    return result
