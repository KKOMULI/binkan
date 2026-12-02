"""Validation-fitted choice of recommendation rule, with sparse-cell fallback."""
from collections import Counter,defaultdict
from datetime import datetime
import json
from pathlib import Path
import random

import numpy as np
import torch

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.service.core import model_from_config
from subway_crowding.service.expanded import ExpandedService,CORE_GROUPS,group_masks,metrics,public_request
from subway_crowding.service.pipeline import write

LEVELS=('od_weekday_hour','od_daytype_hour','od_daytype_period','od_period','od','direction_daytype_period','direction_period','global')


def period(hour):
    if hour<7:return 'before07'
    if hour<9:return '07to09'
    if hour<17:return '09to17'
    if hour<20:return '17to20'
    return 'after20'


def keys(origin,destination,weekday,hour,station_order):
    direction='forward' if station_order.index(origin)<station_order.index(destination) else 'reverse'
    daytype='weekday' if weekday<5 else 'weekend';p=period(hour)
    return [f'{origin}|{destination}|{weekday}|{hour}',f'{origin}|{destination}|{daytype}|{hour}',
            f'{origin}|{destination}|{daytype}|{p}',f'{origin}|{destination}|{p}',f'{origin}|{destination}',
            f'{direction}|{daytype}|{p}',f'{direction}|{p}','*']


def choices(data):
    result={n:data[n+'_hybrid_car'] for n in ('lstm','historical_average','transformer')}
    first=data['lstm_pred_first'];eligible=first<=34
    blocked=eligible.any(axis=1)&~eligible[:,7]
    result['fixed8_guarded']=np.where(blocked,result['lstm'],8)
    result['fixed8_always']=np.full(len(first),8)
    return result


def fit(data,station_order,config):
    if tuple(config['levels'])!=LEVELS:raise ValueError('unsupported hierarchy')
    if config['threshold_percent']!=34:raise ValueError('routing threshold must match forecasts')
    cars=choices(data);row=np.arange(len(data['dates']));true=data['true_mean']
    loss=np.stack([true[row,cars[n]-1]-true.min(axis=1) for n in config['candidates']],axis=1)
    groups=[defaultdict(list) for _ in LEVELS]
    for i,(a,b,d,h) in enumerate(zip(data['origin'],data['destination'],data['weekday'],data['hour'])):
        for j,key in enumerate(keys(str(a),str(b),int(d),int(h),station_order)):groups[j][key].append(i)
    tables={}
    for level,values in zip(LEVELS,groups):
        table={}
        for key,indices in sorted(values.items()):
            dates=len(set(data['dates'][indices]))
            if level!='global' and (len(indices)<config['min_requests'] or dates<config['min_dates']):continue
            means=loss[indices].mean(axis=0);winner=int(means.argmin())
            table[key]={'action':config['candidates'][winner],'requests':len(indices),'dates':dates,
                        'regret':dict(zip(config['candidates'],means.tolist()))}
        tables[level]=table
    return {'config':config,'tables':tables,'fit_dates':sorted(set(data['dates'].tolist())),
            'fit_requests':len(data['dates']),'station_order':station_order,'test_used':False}


def select(router,origin,destination,weekday,hour):
    for level,key in zip(LEVELS,keys(origin,destination,weekday,hour,router['station_order'])):
        value=router['tables'][level].get(key)
        if value is not None:return {'level':level,'key':key,**value}
    raise ValueError('missing global routing fallback')


def apply(router,data):
    names=[];levels=[]
    for a,b,d,h in zip(data['origin'],data['destination'],data['weekday'],data['hour']):
        value=select(router,str(a),str(b),int(d),int(h));names.append(value['action']);levels.append(value['level'])
    names=np.array(names);cars=choices(data);chosen=np.empty(len(names),dtype=np.int64)
    available=np.zeros(len(names),bool);guarded=np.zeros(len(names),bool)
    for name in router['config']['candidates']:
        mask=names==name;chosen[mask]=cars[name][mask]
        predictor='lstm' if name=='fixed8_guarded' else name
        available[mask]=data[predictor+'_available'][mask]
        if name=='fixed8_guarded':guarded[mask]=cars[name][mask]!=8
    return chosen,available,names,np.array(levels),guarded


def evaluate(router,data):
    routed,available,names,levels,guarded=apply(router,data);cars=choices(data);cars['router']=routed
    result={}
    for group,mask in group_masks(data).items():
        result[group]={name:metrics(data,car,mask,34,available if name=='router' else
                              data[('lstm' if name=='fixed8_guarded' else name)+'_available'] if name not in ('fixed8_always',) else None)
                       for name,car in cars.items()}
        result[group]['routing']={'actions':dict(Counter(names[mask])),'levels':dict(Counter(levels[mask])),
                                  'fixed8_guard_overrides':int(guarded[mask].sum())}
    macro={name:{field:float(np.mean([result[g][name][field] for g in CORE_GROUPS]))
                 for field in ('mean_regret','first_success','top1')} for name in cars}
    return {'groups':result,'macro_core':macro}


def intervals(router,data):
    routed,_,_,_,_=apply(router,data);cars=choices(data);row=np.arange(len(routed));true=data['true_mean'];first=data['true_first']
    masks=group_masks(data);masks={'all':masks['all'],**{g:masks[g] for g in CORE_GROUPS}}
    dates=sorted(set(data['dates']));output={}
    for reference in ('lstm','fixed8_always'):
        dr=true[row,routed-1]-true[row,cars[reference]-1]
        ds=(first[row,routed-1]<=34).astype(float)-(first[row,cars[reference]-1]<=34).astype(float)
        # Cluster sums preserve all overlapping requests from the same date.
        counts=np.array([[np.count_nonzero(mask&(data['dates']==d)) for mask in masks.values()] for d in dates])
        rsum=np.array([[dr[mask&(data['dates']==d)].sum() for mask in masks.values()] for d in dates])
        ssum=np.array([[ds[mask&(data['dates']==d)].sum() for mask in masks.values()] for d in dates])
        rng=np.random.default_rng(router['config']['bootstrap_seed']);rs=[];ss=[]
        for _ in range(router['config']['bootstrap_replicates']):
            draw=rng.integers(len(dates),size=len(dates));n=counts[draw].sum(axis=0)
            if not n.all():continue
            r=rsum[draw].sum(axis=0)/n;s=ssum[draw].sum(axis=0)/n
            rs.append([r[0],r[1:].mean()]);ss.append([s[0],s[1:].mean()])
        output[reference]={label:{'regret_difference_95ci':np.quantile(np.array(rs)[:,i],[.025,.975]).tolist(),
                                  'first_success_difference_95ci':np.quantile(np.array(ss)[:,i],[.025,.975]).tolist()}
                           for i,label in enumerate(('all','macro_core'))}
    return output


def load_cases(path):
    with np.load(path) as values:return {k:values[k] for k in values.files}


def run(source,out,config):
    out.mkdir(parents=True,exist_ok=True)
    stats=json.loads((source/'statistics.json').read_text(encoding='utf-8'))
    validation=load_cases(source/'val_cases.npz')
    router=fit(validation,stats['station_order'],config)
    router['validation_sha256']=fingerprint(source/'val_cases.npz')
    router['source_sha256']=fingerprint(Path(__file__))
    write(out/'router.json',router)
    val_report=evaluate(router,validation)
    write(out/'validation.json',val_report)
    # No test input is opened before routing cells and all constants are frozen.
    testing=load_cases(source/'test_cases.npz');test_report=evaluate(router,testing)
    test_report['paired_intervals']=intervals(router,testing)
    deploy=(test_report['groups']['all']['router']['mean_regret']<test_report['groups']['all']['lstm']['mean_regret']
            and test_report['macro_core']['router']['mean_regret']<test_report['macro_core']['lstm']['mean_regret'])
    result={'config':config,'validation':val_report,'test':test_report,'deploy':bool(deploy),
            'source_test_sha256':fingerprint(source/'test_cases.npz'),'router_sha256':fingerprint(out/'router.json'),
            'test_status':'Previously explored July test; test used only for requested adoption gate, not cell fitting. Validation reused for base checkpoint selection and routing, no independent meta holdout.'}
    write(out/'evaluation.json',result)
    # Bundle is self-contained: all three forecasters plus the frozen selection table.
    import shutil
    files={'router.json':fingerprint(out/'router.json')}
    names=['statistics.json']+[f'runs/{name}_s{seed}/best.pt' for name in ('lstm','transformer') for seed in (42,43,44)]
    for name in names:
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source/name,target);files[name]=fingerprint(target)
    parent=json.loads((source/'bundle.json').read_text(encoding='utf-8'))
    write(out/'bundle.json',{'task':'service_routed_v1','version':'routed-v1-'+files['router.json'][:12],
                            'selected_model':'conditional_router','seeds':parent['seeds'],'config':parent['config'],'files':files,
                            'data_period':parent['data_period'],'test_all':test_report['groups']['all']['router'],
                            'test_macro':test_report['macro_core']['router'],'deploy_approved_by_comparison':bool(deploy),
                            'selection_rule':config['selection']})
    return result


class RoutedService(ExpandedService):
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir);self.manifest=json.loads((self.bundle_dir/'bundle.json').read_text(encoding='utf-8'))
        if self.manifest['task']!='service_routed_v1':raise ValueError('조건별 선택 서비스 모델이 아닙니다.')
        for name,digest in self.manifest['files'].items():
            if fingerprint(self.bundle_dir/name)!=digest:raise ValueError('조건별 선택 모델 파일이 일치하지 않습니다.')
        self.stats=json.loads((self.bundle_dir/'statistics.json').read_text(encoding='utf-8'))
        self.router=json.loads((self.bundle_dir/'router.json').read_text(encoding='utf-8'));self.predictors={}
        torch.set_num_threads(self.manifest['config']['threads'])
        for name in ('lstm','transformer','historical_average'):
            predictor=object.__new__(ExpandedService);predictor.stats=self.stats;predictor.bundle_dir=self.bundle_dir
            predictor.manifest={**self.manifest,'selected_model':name};predictor.models=[]
            if name!='historical_average':
                for seed in self.manifest['seeds']:
                    state=torch.load(self.bundle_dir/'runs'/f'{name}_s{seed}'/'best.pt',map_location='cpu',weights_only=True)
                    if state['statistics_sha256']!=self.manifest['files']['statistics.json']:raise ValueError('학습 통계가 일치하지 않습니다.')
                    model=model_from_config(name,self.stats,state['config']);model.load_state_dict(state['state_dict']);model.eval();predictor.models.append(model)
            self.predictors[name]=predictor

    def recommend(self,origin,destination,when,policy='hybrid_first'):
        request,_=public_request(origin,destination,when,self.stats)
        route=select(self.router,origin,destination,request.weekday,request.seconds//3600)
        action=route['action'] if policy=='hybrid_first' else 'lstm'
        predictor='lstm' if action=='fixed8_guarded' else action
        result=self.predictors[predictor].recommend(origin,destination,when,policy)
        guard=False
        if action=='fixed8_guarded':
            guard=result['comfort_available'] and 8 not in result['comfort_candidates']
            if not guard:
                car=8;trajectory=np.array(result['trajectory']);worst=int(trajectory[:,car-1].argmax())
                result.update(recommended_car=car,mean_percent=result['car_means'][car-1],
                              first_segment_percent=result['first_segment_cars'][car-1],peak_percent=float(trajectory[:,car-1].max()),
                              worst_segment=f'{request.path[worst]}→{request.path[worst+1]}')
        result.update(model='conditional_router',prediction_model=predictor,routing_action=action,routing_level=route['level'],
                      routing_validation_requests=route['requests'],routing_validation_dates=route['dates'],
                      routing_validation_regret=route['regret'][action],fixed8_guard_override=bool(guard),
                      recommendation_rule='conditional_validation' if policy=='hybrid_first' else 'lstm_mean_comparison')
        return result
