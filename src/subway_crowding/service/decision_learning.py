"""Pilot-scope ranking/decision-loss experiment; never changes the serving bundle."""
from __future__ import annotations

from collections import Counter
import copy
import csv
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from subway_crowding.evaluation.baselines import fingerprint, read_samples
from subway_crowding.recommendation.journey import car_scores, choose_cars
from subway_crowding.service.core import (PILOT, historical_predict, model_from_config,
                                         request_from_sample, segment_seconds, validate_support)
from subway_crowding.service.pipeline import data_tensors, derive_cases, write
from subway_crowding.training.lstm import configure

LOGGER=logging.getLogger(__name__)


def prefix_scores(values,weights):
    return (values*weights[:,:,None]).cumsum(dim=1)/weights.cumsum(dim=1)[:,:,None]


def objective_loss(raw,actual,mask,weights,mean,scale,objective,temperature_pp=3.,anchor=.1):
    """Each valid prefix is a journey. All loss terms use normalized crowding units.

    Rank: true-gap-weighted pairwise logistic loss on the 45 unordered car pairs.
    Regret: soft choice probabilities times true excess crowding above the oracle.
    Anchor prevents arbitrary distortion of displayed absolute crowding predictions.
    """
    if temperature_pp<=0 or scale<=0 or anchor<0:raise ValueError('invalid loss scale')
    l1=(raw-(actual-mean)/scale).abs()[mask].mean()
    if objective=='l1':return l1
    predicted=(raw*scale+mean).clamp_min(0)
    estimates=prefix_scores(predicted,weights)
    truth=prefix_scores(actual,weights)
    valid=mask[:,:,0]
    if objective=='rank':
        left,right=torch.triu_indices(10,10,1,device=raw.device)
        gap=truth[:,:,left]-truth[:,:,right]
        proposed=estimates[:,:,left]-estimates[:,:,right]
        informative=gap.abs()>1e-6
        pair=(gap.abs()/scale)*F.softplus(-gap.sign()*proposed/temperature_pp)
        per_journey=(pair*informative).sum(dim=-1)/informative.sum(dim=-1).clamp_min(1)
    elif objective=='regret':
        probabilities=torch.softmax(-estimates/temperature_pp,dim=-1)
        excess=(truth-truth.min(dim=-1,keepdim=True).values)/scale
        per_journey=(probabilities*excess).sum(dim=-1)
    else:raise ValueError('unknown recommendation objective')
    return per_journey[valid].mean()+anchor*l1


def cohort(data_dir,split,stats):
    original=list(read_samples(data_dir/f'{split}.jsonl.gz',split))
    cases=[]
    for sample in derive_cases(original):
        origin=sample['origin_station']
        if origin not in PILOT[:-1]:continue
        index=PILOT.index(origin)
        if sample['inputs'][-1]['next_station']!=PILOT[index+1]:continue
        item=copy.copy(sample)
        item['targets']=sample['targets'][:5-index]
        request=request_from_sample(item,stats,len(item['targets']))
        try:validate_support(request,stats)
        except ValueError:continue
        cases.append(item)
    requests,numeric,categorical,actual,mask=data_tensors(cases,stats)
    weights=np.ones((len(cases),5),dtype=np.float64)
    for i,request in enumerate(requests):weights[i,:len(request.path)-1]=segment_seconds(request,stats)
    return {'requests':requests,'numeric':numeric,'categorical':categorical,'actual':actual,'mask':mask,
            'weights':weights,'dates':[s['service_date'] for s in cases], 'ids':[s['sample_id'] for s in cases]}


@torch.inference_mode()
def predict(model,data,stats,batch_size):
    model.eval();parts=[]
    for start in range(0,len(data['actual']),batch_size):
        values=model(data['numeric'][start:start+batch_size],data['categorical'][start:start+batch_size])
        parts.append((values*stats['scale']+stats['mean']).clamp_min(0).numpy())
    return np.concatenate(parts).astype(np.float64)


def score(prediction,data,fixed_car=None):
    """Same deployment tie rules and exact request mixture as M8; plus pair accuracy."""
    y=data['actual'].numpy().astype(np.float64);valid=data['mask'].numpy();w=data['weights']
    absolute_total=0.;squared_total=0.;cell_count=0
    regrets=[];choices=[];dates=[];scores=[];first=[];pair_correct=0;pair_count=0
    weighted_correct=0.;weighted_total=0.;center_error=0.;request_count=0
    left,right=np.triu_indices(10,1)
    for h in range(1,6):
        keep=valid[:,h-1,0]
        error=prediction[keep,:h]-y[keep,:h]
        absolute_total+=float(np.abs(error).sum());squared_total+=float(np.square(error).sum());cell_count+=error.size
        actual,_=car_scores(y[keep,:h],w[keep,:h])
        proposed,peak=car_scores(prediction[keep,:h],w[keep,:h])
        chosen=choose_cars(proposed,peak) if fixed_car is None else np.full(len(actual),fixed_car)
        excess=actual[np.arange(len(actual)),chosen-1]-actual.min(axis=1)
        regrets.extend(excess);choices.extend(chosen);scores.extend(actual)
        dates.extend(np.array(data['dates'])[keep]);first.extend(y[keep,0])
        a=actual[:,left]-actual[:,right];b=proposed[:,left]-proposed[:,right]
        informative=np.abs(a)>1e-6
        correct=np.where(np.abs(b)<=1e-9,.5,(a*b>0).astype(float))
        pair_correct+=float(correct[informative].sum());pair_count+=int(informative.sum())
        weighted_correct+=float((correct*np.abs(a))[informative].sum());weighted_total+=float(np.abs(a)[informative].sum())
        center_error+=float(np.abs((proposed-proposed.mean(axis=1)[:,None])-(actual-actual.mean(axis=1)[:,None])).sum())
        request_count+=len(actual)
    regrets=np.array(regrets);choices=np.array(choices);scores=np.array(scores)
    metrics={'samples':len(regrets),'cells':cell_count,'mae':absolute_total/cell_count,
             'rmse':float(np.sqrt(squared_total/cell_count)), 'mean_regret':float(regrets.mean()),
             'top1':float((regrets<=1e-9).mean()),'within_1pp':float((regrets<=1+1e-9).mean()),
             'within_3pp':float((regrets<=3+1e-9).mean()),'pair_accuracy':pair_correct/pair_count,
             'gap_weighted_pair_accuracy':weighted_correct/weighted_total,
             'centered_score_mae':center_error/(10*request_count),
             'car8_fraction':float((choices==8).mean()),'car_counts':{str(int(k)):int(v) for k,v in sorted(Counter(choices).items())},
             'mean_actual_exposure':float((regrets+scores.min(axis=1)).mean())}
    if fixed_car is not None:
        # A fixed choice has no standalone forecast/ranking model.
        for name in ('mae','rmse','pair_accuracy','gap_weighted_pair_accuracy','centered_score_mae'):metrics[name]=None
    return metrics,{'regret':regrets,'choices':choices,'dates':dates}


def train_candidate(architecture,objective,seed,training,validation,stats,config,out):
    configure(seed,config['threads'])
    model=model_from_config(architecture,stats,config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(seed)
    weights=torch.tensor(training['weights'],dtype=torch.float32)
    best=float('inf');best_state=None;best_epoch=0;stale=0;history=[]
    started=time.perf_counter()
    for epoch in range(1,config['max_epochs']+1):
        model.train();total=0.
        for indices in torch.randperm(len(training['actual']),generator=generator).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            raw=model(training['numeric'][indices],training['categorical'][indices])
            loss=objective_loss(raw,training['actual'][indices],training['mask'][indices],weights[indices],
                                stats['mean'],stats['scale'],objective,config['temperature_pp'],config['prediction_anchor'])
            if not torch.isfinite(loss):raise ValueError('nonfinite decision loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();total+=loss.item()*len(indices)
        metrics,_=score(predict(model,validation,stats,config['batch_size']),validation)
        history.append({'epoch':epoch,'train_loss_case_weighted_log':total/len(training['actual']),
                        'val_regret':metrics['mean_regret'],'val_mae':metrics['mae'],'val_top1':metrics['top1']})
        if metrics['mean_regret']<best-1e-9:
            best=metrics['mean_regret'];best_epoch=epoch;stale=0;best_state=copy.deepcopy(model.state_dict())
        else:stale+=1
        if epoch==1 or epoch%5==0:LOGGER.info('%s/%s/s%d epoch %d val Regret %.4f MAE %.4f',architecture,objective,seed,epoch,metrics['mean_regret'],metrics['mae'])
        if stale>=config['patience']:break
    model.load_state_dict(best_state);model.eval()
    state={'model_type':'service_schedule_'+architecture,'objective':objective,'seed':seed,'config':config,
           'state_dict':best_state,'best_epoch':best_epoch,'best_val_regret':best,'history':history,
           'training_seconds':time.perf_counter()-started,'parameter_count':sum(p.numel() for p in model.parameters()),
           'selection':'minimum validation deployment-mixture hard Regret for all losses',
           'train_origins':len(training['actual']),'train_journeys':int(training['mask'][:,:,0].sum()),
           'val_origins':len(validation['actual']),'val_journeys':int(validation['mask'][:,:,0].sum()),
           'test_read_during_training':False}
    out.mkdir(parents=True,exist_ok=True)
    torch.save(state,out/'best.pt');write(out/'training.json',{k:v for k,v in state.items() if k!='state_dict'})
    LOGGER.info('Finished %s/%s/s%d best epoch %d val Regret %.4f (%.1fs)',architecture,objective,seed,best_epoch,best,state['training_seconds'])
    return model,state


def bootstrap_difference(left,right,dates,config):
    days=sorted(set(dates));daily=[]
    for day in days:
        mask=np.array(dates)==day;daily.append((int(mask.sum()),float((left-right)[mask].sum())))
    rng=random.Random(config['bootstrap_seed']);values=[]
    for _ in range(config['bootstrap_replicates']):
        draw=rng.choices(daily,k=len(daily));values.append(sum(d[1] for d in draw)/sum(d[0] for d in draw))
    return [float(x) for x in np.quantile(values,[.025,.975])]


def baselines(data,stats,base,config):
    values={}
    historical=np.zeros_like(data['actual'].numpy(),dtype=np.float64)
    for i,request in enumerate(data['requests']):historical[i,:len(request.path)-1]=historical_predict(request,stats)
    values['historical_average']=historical
    for architecture in config['architectures']:
        state=torch.load(base/f'service_{architecture}.pt',map_location='cpu',weights_only=True)
        model=model_from_config(architecture,stats,state['config']);model.load_state_dict(state['state_dict'])
        values['existing_'+architecture+'_l1']=predict(model,data,stats,config['batch_size'])
    return values


def run(data_dir,base,out,config,replay=False):
    out.mkdir(parents=True,exist_ok=True)
    configure(config['seeds'][0],config['threads'])
    stats=json.loads((base/'statistics.json').read_text(encoding='utf-8'))
    protocol={'config':config,'source_sha256':{n:fingerprint(Path(__file__).parent/n) for n in
              ('core.py','pipeline.py','decision_learning.py')},
              'training_input_sha256':{n:fingerprint(data_dir/n) for n in ('manifest.json','train.jsonl.gz','val.jsonl.gz')},
              'statistics_sha256':fingerprint(base/'statistics.json'),
              'base_checkpoints':{n:fingerprint(base/f'service_{n}.pt') for n in config['architectures']},
              'test_loaded':False,'demo_modified':False}
    if replay:
        if json.loads((out/'protocol.json').read_text(encoding='utf-8'))!=protocol:raise ValueError('replay source/data/protocol changed')
    else:write(out/'protocol.json',protocol)
    LOGGER.info('Loading train/validation only; pilot scope for all new loss controls')
    training=cohort(data_dir,'train',stats);validation=cohort(data_dir,'val',stats)
    # Fit the best fixed car by actual train Regret, independently of July test.
    y=training['actual'].numpy();w=training['weights'];sums=np.zeros(10);count=0
    for h in range(1,6):
        mask=training['mask'][:,h-1,0].numpy();means,_=car_scores(y[mask,:h],w[mask,:h])
        sums+=(means-means.min(axis=1)[:,None]).sum(axis=0);count+=len(means)
    train_fixed=int(sums.argmin())+1
    models={};histories={};validation_predictions={}
    for architecture in config['architectures']:
        for objective in config['objectives']:
            for seed in config['seeds']:
                label=f'{architecture}_{objective}_s{seed}';folder=out/'runs'/label
                if replay:
                    state=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
                    model=model_from_config(architecture,stats,config);model.load_state_dict(state['state_dict'])
                else:model,state=train_candidate(architecture,objective,seed,training,validation,stats,config,folder)
                models[label]=model;histories[label]={k:v for k,v in state.items() if k!='state_dict'}
                validation_predictions[label]=predict(model,validation,stats,config['batch_size'])
    def candidates(predictions):
        result={}
        for architecture in config['architectures']:
            for objective in config['objectives']:
                label=f'{architecture}_{objective}'
                result[label]=np.mean([predictions[f'{label}_s{seed}'] for seed in config['seeds']],axis=0)
        return result
    validation_candidates={**candidates(validation_predictions),**baselines(validation,stats,base,config)}
    val_metrics={label:score(p,validation)[0] for label,p in validation_candidates.items()}
    val_metrics['fixed_8']=score(next(iter(validation_candidates.values())),validation,8)[0]
    # Four baselines = HA, broad-scope L1 LSTM/Transformer, fixed 8; six new ensembles.
    selected=min(val_metrics,key=lambda k:val_metrics[k]['mean_regret'])
    selection={'selected':selected,'rule':config['selection'],'validation':val_metrics,
               'test_used':False,'train_min_regret_constant_car':train_fixed,
               'train_constant_regret_by_car':(sums/count).tolist(),
               'train_origins':len(training['actual']),'train_journeys':count,
               'val_origins':len(validation['actual']),'val_journeys':int(validation['mask'][:,:,0].sum())}
    if replay and json.loads((out/'selection.json').read_text(encoding='utf-8'))!=selection:raise ValueError('replay selection changed')
    write(out/'selection.json',selection)
    LOGGER.info('FROZEN validation selection: %s. Only now loading test.',selected)
    test=cohort(data_dir,'test',stats)
    test_predictions={label:predict(model,test,stats,config['batch_size']) for label,model in models.items()}
    test_candidates={**candidates(test_predictions),**baselines(test,stats,base,config)}
    test_metrics={};details={}
    for label,p in test_candidates.items():test_metrics[label],details[label]=score(p,test)
    test_metrics['fixed_8'],details['fixed_8']=score(next(iter(test_candidates.values())),test,8)
    seed_metrics={label:score(p,test)[0] for label,p in test_predictions.items()}
    family_summary={}
    for architecture in config['architectures']:
        for objective in config['objectives']:
            label=f'{architecture}_{objective}';values=[seed_metrics[f'{label}_s{s}'] for s in config['seeds']]
            family_summary[label]={field:{'mean':float(np.mean([v[field] for v in values])),
                                          'std':float(np.std([v[field] for v in values],ddof=1))}
                                   for field in ('mean_regret','top1','mae','pair_accuracy','car8_fraction')}
    comparisons={}
    for label,value in details.items():
        if label=='fixed_8':continue
        comparisons[label]={'difference_vs_fixed8':test_metrics[label]['mean_regret']-test_metrics['fixed_8']['mean_regret'],
                            'paired_date_95ci':bootstrap_difference(value['regret'],details['fixed_8']['regret'],value['dates'],config)}
        if label in candidates(test_predictions):
            architecture=label.split('_')[0];control=architecture+'_l1'
            comparisons[label]['difference_vs_pilot_l1']=test_metrics[label]['mean_regret']-test_metrics[control]['mean_regret']
            comparisons[label]['paired_date_95ci_vs_pilot_l1']=bootstrap_difference(value['regret'],details[control]['regret'],value['dates'],config)
    result={'task':'service_recommendation_loss_experiment','selection':selection,'validation':val_metrics,'test':test_metrics,
            'test_seed_metrics':seed_metrics,'test_seed_mean_std':family_summary,'comparisons':comparisons,
            'test_origins':len(test['actual']),'test_journeys':int(test['mask'][:,:,0].sum()),
            'training':histories,'protocol_sha256':fingerprint(out/'protocol.json'),
            'test_input_sha256':fingerprint(data_dir/'test.jsonl.gz'),
            'limitations':['July test already explored; not an untouched confirmation period','no observed same-train crowding',
                           'three training seeds only','paired date bootstrap conditional on fitted models; no multiplicity adjustment',
                           'pilot training scope differs from broad-scope M8 v2; matched pilot L1 controls included',
                           'soft loss is a surrogate; actual inference is deterministic argmin','no seat availability labels'],
            'serving_bundle_modified':False}
    write(out/'evaluation.json',result)
    rows=[]
    for split,metrics in [('val',val_metrics),('test',test_metrics),('test_seed',seed_metrics)]:
        for label,value in metrics.items():rows.append({'split':split,'model':label,**{k:v for k,v in value.items() if k!='car_counts'}})
    with (out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    # Compressed predictions preserve exact per-origin replay without raw ZIP access.
    for label,data,predictions in [('val',validation,validation_predictions),('test',test,test_predictions)]:
        np.savez_compressed(out/f'{label}_predictions.npz',**predictions,actual=data['actual'].numpy(),
                            mask=data['mask'].numpy(),weights=data['weights'],dates=np.array(data['dates']),ids=np.array(data['ids']))
    return result
