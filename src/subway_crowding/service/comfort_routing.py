"""Validation first34 priority; conditional Regret fallback without test labels."""
from collections import Counter,defaultdict
from pathlib import Path
import json

import numpy as np

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.service.expanded import CORE_GROUPS,group_masks,metrics
from subway_crowding.service.pipeline import write
from subway_crowding.service.routing import LEVELS,keys,load_cases,choices,apply as regret_apply


def candidate_availability(data):
    return {name:data[('lstm' if name=='fixed8_guarded' else name)+'_available']
            for name in ('lstm','historical_average','transformer','fixed8_guarded')}


def fit(data,station_order,config):
    if config['threshold_percent']!=34:raise ValueError('requires fixed 34% criterion')
    candidates=config['candidates'];cars=choices(data);availability=candidate_availability(data)
    row=np.arange(len(data['dates']));truth=data['true_mean'];first=data['true_first']
    loss=np.stack([truth[row,cars[n]-1]-truth.min(axis=1) for n in candidates],axis=1)
    success=np.stack([first[row,cars[n]-1]<=34 for n in candidates],axis=1)
    none=~np.logical_or.reduce([availability[n] for n in candidates])
    groups=[defaultdict(list) for _ in LEVELS]
    for i,(a,b,w,h) in enumerate(zip(data['origin'],data['destination'],data['weekday'],data['hour'])):
        for j,key in enumerate(keys(str(a),str(b),int(w),int(h),station_order)):groups[j][key].append(i)
    tables={};fallback={}
    for level,values in zip(LEVELS,groups):
        table={};other={}
        for key,indices in sorted(values.items()):
            ids=np.array(indices);dates=len(set(data['dates'][ids]))
            if level=='global' or (len(ids)>=config['min_requests'] and dates>=config['min_dates']):
                rates=success[ids].mean(axis=0);means=loss[ids].mean(axis=0)
                order=sorted(range(len(candidates)),key=lambda j:(-rates[j],means[j],j))
                table[key]={'ranking':[candidates[j] for j in order],'requests':len(ids),'dates':dates,
                            'success':dict(zip(candidates,rates.tolist())),'regret':dict(zip(candidates,means.tolist()))}
            subset=ids[none[ids]];dates=len(set(data['dates'][subset]))
            if len(subset)>=config['min_requests'] and dates>=config['min_dates']:
                means=loss[subset].mean(axis=0);winner=int(means.argmin())
                other[key]={'action':candidates[winner],'requests':len(subset),'dates':dates,
                            'regret':dict(zip(candidates,means.tolist()))}
        tables[level]=table;fallback[level]=other
    global_means=loss.mean(axis=0)
    return {'config':config,'tables':tables,'fallback_tables':fallback,'station_order':station_order,
            'emergency_action':candidates[int(global_means.argmin())],
            'fit_dates':sorted(set(data['dates'].tolist())),'fit_requests':len(row),'fit_predicted_none_requests':int(none.sum()),
            'test_used':False}


def decision(router,origin,destination,weekday,hour,availability):
    query=keys(origin,destination,weekday,hour,router['station_order'])
    if any(availability[n] for n in router['config']['candidates']):
        for level,key in zip(LEVELS,query):
            value=router['tables'][level].get(key)
            if value is not None:
                winner=next(n for n in value['ranking'] if availability[n])
                return {'action':winner,'branch':'comfort','level':level,'key':key,'requests':value['requests'],
                        'dates':value['dates'],'success':value['success'][winner],'regret':value['regret'][winner]}
    else:
        for level,key in zip(LEVELS,query):
            value=router['fallback_tables'][level].get(key)
            if value is not None:return {'branch':'regret_fallback','level':level,'key':key,**value}
        return {'action':router['emergency_action'],'branch':'regret_fallback','level':'unconditional_global',
                'key':'*','requests':router['fit_requests'],'dates':len(router['fit_dates'])}
    raise ValueError('missing global comfort selection cell')


def apply(router,data):
    availability=candidate_availability(data);cars=choices(data);names=[];branches=[];levels=[]
    for i,(a,b,w,h) in enumerate(zip(data['origin'],data['destination'],data['weekday'],data['hour'])):
        choice=decision(router,str(a),str(b),int(w),int(h),{n:bool(v[i]) for n,v in availability.items()})
        names.append(choice['action']);branches.append(choice['branch']);levels.append(choice['level'])
    names=np.array(names);branches=np.array(branches);chosen=np.zeros(len(names),int);available=np.zeros(len(names),bool)
    for name in router['config']['candidates']:
        mask=names==name;chosen[mask]=cars[name][mask];available[mask]=availability[name][mask]
    return chosen,available,names,branches,np.array(levels)


def masks_for(data):
    masks=group_masks(data);first_possible=(data['true_first']<=34).any(axis=1)
    available=candidate_availability(data);predicted_any=np.logical_or.reduce(list(available.values()))
    masks.update(actual_first_possible=first_possible,actual_first_impossible=~first_possible,
                 predicted_any=predicted_any,predicted_none=~predicted_any)
    return masks


def evaluate(router,old_router,data):
    cars,availability,names,branches,levels=apply(router,data)
    old_cars,old_available,_,_,_=regret_apply(old_router,data)
    choices_all=choices(data);choices_all.update(regret_router=old_cars,comfort_router=cars)
    result={}
    for group,mask in masks_for(data).items():
        result[group]={name:metrics(data,car,mask,34,availability if name=='comfort_router' else old_available if name=='regret_router' else
                                   data[('lstm' if name=='fixed8_guarded' else name)+'_available'] if name!='fixed8_always' else None)
                       for name,car in choices_all.items()}
        result[group]['routing']={'actions':dict(Counter(names[mask])),'branches':dict(Counter(branches[mask])),
                                  'levels':dict(Counter(levels[mask]))}
    macro={name:{field:float(np.mean([result[g][name][field] for g in CORE_GROUPS]))
                 for field in ('mean_regret','first_success','top1')} for name in choices_all}
    return {'groups':result,'macro_core':macro}


def paired_intervals(router,old_router,data):
    new=apply(router,data)[0];old=regret_apply(old_router,data)[0];row=np.arange(len(new));first=data['true_first'];mean=data['true_mean']
    dr=mean[row,new-1]-mean[row,old-1]
    ds=(first[row,new-1]<=34).astype(float)-(first[row,old-1]<=34).astype(float)
    masks=masks_for(data);mask_names=['all',*CORE_GROUPS,'actual_first_possible','actual_first_impossible','predicted_none']
    dates=sorted(set(data['dates']))
    counts=np.array([[np.count_nonzero(masks[g]&(data['dates']==d)) for g in mask_names] for d in dates])
    sums=[np.array([[value[masks[g]&(data['dates']==d)].sum() for g in mask_names] for d in dates]) for value in (dr,ds)]
    rng=np.random.default_rng(router['config']['bootstrap_seed']);samples=[]
    for _ in range(router['config']['bootstrap_replicates']):
        draw=rng.integers(len(dates),size=len(dates));n=counts[draw].sum(axis=0)
        if not n.all():continue
        value=np.stack([s[draw].sum(axis=0)/n for s in sums])
        samples.append(np.column_stack((value,value[:,1:4].mean(axis=1))))
    samples=np.array(samples);output={}
    for j,name in enumerate([*mask_names,'macro_core']):
        output[name]={'regret_difference_95ci':np.quantile(samples[:,0,j],[.025,.975]).tolist(),
                      'first_success_difference_95ci':np.quantile(samples[:,1,j],[.025,.975]).tolist()}
    return output


def run(source,old,out,config):
    out.mkdir(parents=True,exist_ok=True)
    stats=json.loads((source/'statistics.json').read_text(encoding='utf-8'))
    old_router=json.loads((old/'router.json').read_text(encoding='utf-8'))
    val=load_cases(source/'val_cases.npz');router=fit(val,stats['station_order'],config)
    router.update(validation_sha256=fingerprint(source/'val_cases.npz'),prior_router_sha256=fingerprint(old/'router.json'),
                  source_sha256=fingerprint(Path(__file__)))
    write(out/'router.json',router)
    val_report=evaluate(router,old_router,val);write(out/'validation.json',val_report)
    # All thresholds, rankings and conditional fallback tables exist before test load.
    test=load_cases(source/'test_cases.npz');test_report=evaluate(router,old_router,test)
    test_report['paired_intervals_vs_regret_router']=paired_intervals(router,old_router,test)
    new_cars,available,names,branches,levels=apply(router,test)
    np.savez_compressed(out/'test_decisions.npz',ids=test['ids'],horizon=test['horizon'],cars=new_cars,
                        available=available,actions=names,branches=branches,levels=levels)
    result={'config':config,'validation':val_report,'test':test_report,'router_sha256':fingerprint(out/'router.json'),
            'test_sha256':fingerprint(source/'test_cases.npz'),'demo_changed':False,
            'limitations':['previously explored July test','validation reused for base epochs and selector fit',
                           'first34 is not seat availability','predicted-none is not actual-none; both cohorts reported']}
    write(out/'evaluation.json',result)
    return result
