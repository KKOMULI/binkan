"""Whole-observed-network service, first-segment comfort preference and mean fallback."""
from collections import Counter,defaultdict
from datetime import datetime
import copy
import hashlib
import json
import logging
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from subway_crowding.evaluation.baselines import fingerprint,read_samples
from subway_crowding.recommendation.journey import car_scores,choose_cars
from subway_crowding.service.core import Request,historical_predict,model_from_config,neural_predict,request_from_sample,segment_seconds
from subway_crowding.service.pipeline import data_tensors,derive_cases,fit_statistics,write
from subway_crowding.training.lstm import configure

LOGGER=logging.getLogger(__name__)
CORRIDORS={
    'original':{'label':'기존 남행 구간','stations':['숙대입구','삼각지','신용산','이촌','동작','총신대입구']},
    'morning':{'label':'도심 진입 방향 · 아침 중점','stations':['길음','성신여대입구','한성대입구','혜화','동대문','동대문역사문화공원']},
    'evening':{'label':'도심 출발 방향 · 저녁 중점','stations':['동대문역사문화공원','동대문','혜화','한성대입구','성신여대입구','길음']}}
CORE_GROUPS=('original_all','morning_peak','evening_peak')


def hybrid_cars(prediction,weights,threshold=34.):
    """First segment defines comfort. Never replace mean fallback by excess loss."""
    mean,peak=car_scores(prediction,weights)
    eligible=prediction[:,0,:]<=threshold
    available=eligible.any(axis=1)
    candidates=np.where(available[:,None],eligible,True)
    best=np.where(candidates,mean,np.inf).min(axis=1)
    candidates&=np.abs(mean-best[:,None])<=1e-9
    best_peak=np.where(candidates,peak,np.inf).min(axis=1)
    candidates&=np.abs(peak-best_peak[:,None])<=1e-9
    return candidates.argmax(axis=1)+1,available,eligible


def coverage_key(request,h):
    return '|'.join((request.path[0],request.path[1],str(request.weekday),str(request.seconds//3600),str(h)))


def add_public_coverage(stats,cases,config):
    coverage=defaultdict(lambda:{'samples':0,'dates':set()});pairs=defaultdict(lambda:{'samples':0,'dates':set()})
    for sample in cases:
        request=request_from_sample(sample,stats,len(sample['targets']))
        for h in range(1,len(request.path)):
            key=coverage_key(request,h);value=coverage[key];value['samples']+=1;value['dates'].add(sample['service_date'])
            key=f'{request.path[0]}|{request.path[h]}';value=pairs[key];value['samples']+=1;value['dates'].add(sample['service_date'])
    stats['journey_coverage']={k:{'samples':v['samples'],'dates':len(v['dates'])} for k,v in coverage.items()}
    stats['public_pairs']={k:{'samples':v['samples'],'dates':len(v['dates'])} for k,v in pairs.items()
                           if v['samples']>=config['min_support_samples'] and len(v['dates'])>=config['min_support_dates']}
    stats['expanded_corridors']=CORRIDORS
    return stats


def public_request(origin,destination,when,stats):
    if when.tzinfo is not None:
        from zoneinfo import ZoneInfo
        when=when.astimezone(ZoneInfo('Asia/Seoul'))
    order=stats['station_order']
    if origin not in order or destination not in order:raise ValueError('학습한 4호선 역을 선택해 주세요.')
    start,end=order.index(origin),order.index(destination);distance=abs(end-start)
    if not 1<=distance<=5:raise ValueError('서로 다른 역 사이의 1~5역 이동만 지원합니다.')
    if f'{origin}|{destination}' not in stats['public_pairs']:raise ValueError('이 여정은 연속 관측 학습 자료가 부족해 지원하지 않습니다.')
    step=1 if end>start else -1
    request=Request(tuple(order[start+i*step] for i in range(distance+1)),when.weekday(),when.hour*3600+when.minute*60+when.second)
    value=stats['journey_coverage'].get(coverage_key(request,distance),{'samples':0,'dates':0})
    limits=stats['support_limits']
    if value['samples']<limits['samples'] or value['dates']<limits['dates']:
        raise ValueError('이 여정의 해당 요일·시간대 학습 관측이 부족합니다. 다른 시각을 선택해 주세요.')
    segment_seconds(request,stats)
    return request,value


def prepare(samples,stats):
    cases=derive_cases(samples)
    requests,numeric,categorical,actual,mask=data_tensors(cases,stats)
    weights=np.ones((len(cases),5),dtype=np.float64);support=np.zeros((len(cases),5),dtype=bool)
    limits=stats['support_limits']
    for i,request in enumerate(requests):
        weights[i,:len(request.path)-1]=segment_seconds(request,stats)
        for h in range(1,len(request.path)):
            value=stats['journey_coverage'].get(coverage_key(request,h),{'samples':0,'dates':0})
            support[i,h-1]=value['samples']>=limits['samples'] and value['dates']>=limits['dates']
    return {'requests':requests,'numeric':numeric,'categorical':categorical,'actual':actual,'mask':mask,
            'weights':weights,'support':support,'dates':np.array([s['service_date'] for s in cases]),
            'ids':np.array([s['sample_id'] for s in cases])}


@torch.inference_mode()
def predict_all(model,data,stats,size):
    model.eval();parts=[]
    for i in range(0,len(data['actual']),size):
        raw=model(data['numeric'][i:i+size],data['categorical'][i:i+size])
        parts.append((raw*stats['scale']+stats['mean']).clamp_min(0).numpy())
    return np.concatenate(parts).astype(np.float64)


def train_model(architecture,seed,training,validation,stats,config,out):
    configure(seed,config['threads']);model=model_from_config(architecture,stats,config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(seed)
    best=math.inf;best_epoch=0;best_state=None;stale=0;history=[];started=time.perf_counter()
    for epoch in range(1,config['max_epochs']+1):
        model.train();total=0.
        for ids in torch.randperm(len(training['actual']),generator=generator).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss=(model(training['numeric'][ids],training['categorical'][ids])-(training['actual'][ids]-stats['mean'])/stats['scale']).abs()[training['mask'][ids]].mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite expanded training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();total+=loss.item()*training['mask'][ids].sum().item()
        prediction=predict_all(model,validation,stats,config['batch_size']);valid=validation['mask'].numpy()
        mae=float(np.abs(prediction-validation['actual'].numpy())[valid].mean())
        history.append({'epoch':epoch,'train_mae':total/training['mask'].sum().item()*stats['scale'],'val_mae':mae})
        LOGGER.info('%s s%d epoch %02d train %.4f val %.4f',architecture,seed,epoch,history[-1]['train_mae'],mae)
        if mae<best:best,best_epoch,stale,best_state=mae,epoch,0,copy.deepcopy(model.state_dict())
        else:stale+=1
        if stale>=config['patience']:break
    state={'model_type':'service_schedule_'+architecture,'seed':seed,'config':config,'state_dict':best_state,
           'best_epoch':best_epoch,'best_val_mae':best,'history':history,'training_seconds':time.perf_counter()-started,
           'parameter_count':sum(p.numel() for p in model.parameters()),'test_used':False,
           'statistics_sha256':fingerprint(out/'statistics.json'),
           'training_scope':'all M2-derived observed origins/directions/hours; same-time train-only features',
           'train_origins':len(training['actual']),'val_origins':len(validation['actual'])}
    folder=out/'runs'/f'{architecture}_s{seed}';folder.mkdir(parents=True,exist_ok=True)
    torch.save(state,folder/'best.pt');write(folder/'training.json',{k:v for k,v in state.items() if k!='state_dict'})
    model.load_state_dict(best_state);model.eval()
    return model,state


def forecast(models,data,stats,config):
    ha=np.zeros_like(data['actual'].numpy(),dtype=np.float64)
    for i,request in enumerate(data['requests']):ha[i,:len(request.path)-1]=historical_predict(request,stats)
    result={'historical_average':ha}
    for architecture,networks in models.items():
        estimate=None
        for network in networks:
            value=predict_all(network,data,stats,config['batch_size'])
            estimate=value if estimate is None else estimate+value
        result[architecture]=estimate/len(networks)
    return result


def expand(data,predictions,threshold):
    parts=defaultdict(list);cell_errors={name:[0.,0.,0] for name in predictions}
    for h in range(1,6):
        keep=data['support'][:,h-1]&data['mask'][:,h-1,0].numpy();indices=np.flatnonzero(keep)
        if not len(indices):continue
        y=data['actual'].numpy()[keep,:h].astype(np.float64);w=data['weights'][keep,:h]
        means,peaks=car_scores(y,w)
        parts['true_mean'].append(means);parts['true_first'].append(y[:,0]);parts['true_peak'].append(peaks)
        parts['any_zero'].append((y==0).any(axis=(1,2)))
        for name,prediction in predictions.items():
            p=prediction[keep,:h];average,peak=car_scores(p,w)
            car,available,_=hybrid_cars(p,w,threshold)
            parts[name+'_hybrid_car'].append(car);parts[name+'_mean_car'].append(choose_cars(average,peak))
            parts[name+'_available'].append(available);parts[name+'_pred_first'].append(p[:,0])
            parts[name+'_pred_mean'].append(average);parts[name+'_pred_peak'].append(peak)
            error=p-y;cell_errors[name][0]+=float(np.abs(error).sum());cell_errors[name][1]+=float(np.square(error).sum());cell_errors[name][2]+=error.size
        parts['horizon'].append(np.full(len(indices),h));parts['dates'].append(data['dates'][keep]);parts['ids'].append(data['ids'][keep])
        parts['weekday'].append(np.array([data['requests'][i].weekday for i in indices]));parts['hour'].append(np.array([data['requests'][i].seconds//3600 for i in indices]))
        parts['origin'].append(np.array([data['requests'][i].path[0] for i in indices]));parts['destination'].append(np.array([data['requests'][i].path[h] for i in indices]))
    result={key:np.concatenate(value) for key,value in parts.items()}
    errors={name:{'cells':n,'mae':a/n,'rmse':math.sqrt(b/n)} for name,(a,b,n) in cell_errors.items()}
    return result,errors


def group_masks(data):
    n=len(data['horizon']);weekday=data['weekday']<5
    def within(profile):
        stations=CORRIDORS[profile]['stations'];rank={s:i for i,s in enumerate(stations)}
        return np.array([a in rank and b in rank and rank[a]<rank[b] for a,b in zip(data['origin'],data['destination'])])
    morning=weekday&(data['hour']>=7)&(data['hour']<9)
    evening=weekday&(data['hour']>=17)&(data['hour']<20)
    result={'all':np.ones(n,dtype=bool),'original_all':within('original'),
            'morning_peak':within('morning')&morning,'evening_peak':within('evening')&evening,
            'hansung_hyehwa_am':(data['origin']=='한성대입구')&(data['destination']=='혜화')&morning,
            'dongdaemun_hyehwa_pm':(data['origin']=='동대문')&(data['destination']=='혜화')&evening,
            'no_zero':~data['any_zero']}
    for h in range(1,6):result[f'horizon_{h}']=data['horizon']==h
    return result


def metrics(data,cars,mask,threshold,available=None):
    if not mask.any():return None
    selected=cars[mask]-1;row=np.arange(len(selected));mean=data['true_mean'][mask];first=data['true_first'][mask]
    any_first=(first<=threshold).any(axis=1);success=first[row,selected]<=threshold
    regret=mean[row,selected]-mean.min(axis=1)
    result={'requests':len(selected),'mean_regret':float(regret.mean()),'top1':float((regret<=1e-9).mean()),
            'first_success':float(success.mean()),'whole_journey_success':float((data['true_peak'][mask][row,selected]<=threshold).mean()),
            'actual_any_first_fraction':float(any_first.mean()),'missed_feasible_first_fraction':float((any_first&~success).mean()),
            'fallback_regret_when_actual_none':float(regret[~any_first].mean()) if (~any_first).any() else None,
            'actual_exposure':float(mean[row,selected].mean()),'car8_fraction':float((selected==7).mean()),
            'car_counts':{str(k+1):int(v) for k,v in sorted(Counter(selected).items())}}
    if available is not None:
        predicted=available[mask];none=~predicted
        result.update(predicted_available_fraction=float(predicted.mean()),availability_accuracy=float((predicted==any_first).mean()),
                      comfort_claim_precision=float(success[predicted].mean()) if predicted.any() else None,
                      none_notice_precision=float((~any_first)[none].mean()) if none.any() else None,
                      none_notice_recall=float(none[~any_first].mean()) if (~any_first).any() else None,
                      fallback_regret_when_predicted_none=float(regret[none].mean()) if none.any() else None)
    return result


def summarize(data,errors,threshold):
    masks=group_masks(data);models=['historical_average','lstm','transformer'];policies={'fixed_8':np.full(len(data['horizon']),8)}
    for name in models:
        for policy in ('mean','hybrid'):policies[name+'_'+policy]=data[name+'_'+policy+'_car']
    groups={}
    for group,mask in masks.items():
        groups[group]={name:metrics(data,car,mask,threshold,data.get(name[:-7]+'_available') if name.endswith('_hybrid') else None)
                       for name,car in policies.items()}
    macro={}
    for name in policies:
        if any(groups[g][name] is None for g in CORE_GROUPS):raise ValueError('missing core commute cohort')
        macro[name]={field:float(np.mean([groups[g][name][field] for g in CORE_GROUPS])) for field in
                     ('mean_regret','first_success','whole_journey_success','actual_any_first_fraction','missed_feasible_first_fraction')}
    return {'groups':groups,'macro_core':macro,'forecast':errors},policies


def paired_intervals(data,policies,config):
    masks=group_masks(data);dates=sorted(set(data['dates']));row=np.arange(len(data['horizon']))
    outcomes={}
    for name,car in policies.items():
        outcomes[name]=(data['true_mean'][row,car-1]-data['true_mean'].min(axis=1),
                        (data['true_first'][row,car-1]<=config['threshold_percent']).astype(float))
    comparisons={}
    for name in ('historical_average_hybrid','lstm_hybrid','transformer_hybrid'):
        comparisons[name]={}
        for reference in ('fixed_8',name[:-7]+'_mean'):
            summaries=[]
            for day in dates:
                summaries.append([(int((mask&(data['dates']==day)).sum()),
                                   float((outcomes[name][0]-outcomes[reference][0])[mask&(data['dates']==day)].sum()),
                                   float((outcomes[name][1]-outcomes[reference][1])[mask&(data['dates']==day)].sum()))
                                  for mask in (masks[g] for g in CORE_GROUPS)])
            rng=random.Random(config['bootstrap_seed']);r_values=[];s_values=[]
            for _ in range(config['bootstrap_replicates']):
                draw=rng.choices(summaries,k=len(dates));counts=[sum(d[g][0] for d in draw) for g in range(3)]
                if not all(counts):continue
                r_values.append(np.mean([sum(d[g][1] for d in draw)/counts[g] for g in range(3)]))
                s_values.append(np.mean([sum(d[g][2] for d in draw)/counts[g] for g in range(3)]))
            comparisons[name][reference]={'macro_regret_difference_95ci':np.quantile(r_values,[.025,.975]).tolist(),
                                          'macro_first_success_difference_95ci':np.quantile(s_values,[.025,.975]).tolist()}
    return comparisons


def run(data_dir,out,config,replay=False):
    out.mkdir(parents=True,exist_ok=True);configure(42,config['threads'])
    raw=list(read_samples(data_dir/'train.jsonl.gz','train'))
    if replay:stats=json.loads((out/'statistics.json').read_text(encoding='utf-8'))
    else:
        stats=fit_statistics(raw,config['min_support_samples'],config['min_support_dates'])
        stats=add_public_coverage(stats,derive_cases(raw),config);write(out/'statistics.json',stats)
    training=prepare(raw,stats);del raw
    validation=prepare(list(read_samples(data_dir/'val.jsonl.gz','val')),stats)
    protocol={'config':config,'input_sha256':{n:fingerprint(data_dir/n) for n in ('manifest.json','train.jsonl.gz','val.jsonl.gz')},
              'statistics_sha256':fingerprint(out/'statistics.json'),'source_sha256':fingerprint(Path(__file__))}
    if replay:
        if json.loads((out/'protocol.json').read_text(encoding='utf-8'))!=protocol:raise ValueError('expanded replay protocol changed')
    else:write(out/'protocol.json',protocol)
    models=defaultdict(list);training_records={}
    for architecture in config['architectures']:
        for seed in config['seeds']:
            if replay:
                state=torch.load(out/'runs'/f'{architecture}_s{seed}'/'best.pt',map_location='cpu',weights_only=True)
                model=model_from_config(architecture,stats,config);model.load_state_dict(state['state_dict'])
            else:model,state=train_model(architecture,seed,training,validation,stats,config,out)
            models[architecture].append(model);training_records[f'{architecture}_s{seed}']={k:v for k,v in state.items() if k!='state_dict'}
    val_cases,val_errors=expand(validation,forecast(models,validation,stats,config),config['threshold_percent'])
    val_report,_=summarize(val_cases,val_errors,config['threshold_percent'])
    selected=min(('historical_average','lstm','transformer'),key=lambda n:val_report['macro_core'][n+'_hybrid']['mean_regret'])
    selection={'selected_model':selected,'test_used':False,'rule':config['model_selection'],
               'validation_macro':val_report['macro_core'],'benchmark_fixed8_not_a_forecast_model':True}
    if replay and json.loads((out/'selection.json').read_text(encoding='utf-8'))!=selection:raise ValueError('expanded validation selection changed')
    write(out/'selection.json',selection);LOGGER.info('Frozen expanded validation choice: %s; now loading test',selected)
    testing=prepare(list(read_samples(data_dir/'test.jsonl.gz','test')),stats)
    test_cases,test_errors=expand(testing,forecast(models,testing,stats,config),config['threshold_percent'])
    test_report,policies=summarize(test_cases,test_errors,config['threshold_percent'])
    test_report['paired_core_intervals']=paired_intervals(test_cases,policies,config)
    for split,cases in (('val',val_cases),('test',test_cases)):np.savez_compressed(out/f'{split}_cases.npz',**cases)
    result={'task':'service_expanded_v1','selection':selection,'splits':{'val':val_report,'test':test_report},'training':training_records,
            'training_origins':len(training['actual']),'validation_origins':len(validation['actual']),'test_origins':len(testing['actual']),
            'config':config,'test_sha256':fingerprint(data_dir/'test.jsonl.gz'),
            'limitations':['previously explored July period','not live same-train or seat data','first segment is right-end crowding proxy',
                           'train coverage only, not whole Line4 availability','macro emphasis cohorts fixed before test','three seeds; conditional date bootstrap']}
    write(out/'evaluation.json',result)
    files={'statistics.json':fingerprint(out/'statistics.json')}
    if selected!='historical_average':
        for seed in config['seeds']:
            name=f'runs/{selected}_s{seed}/best.pt';files[name]=fingerprint(out/name)
    write(out/'bundle.json',{'task':'service_expanded_v1','version':'expanded-v1-'+fingerprint(out/'selection.json')[:10],
                            'selected_model':selected,'seeds':config['seeds'],'config':config,'files':files,
                            'data_period':'2026-06-01 ~ 2026-07-31','test_all':test_report['groups']['all'][selected+'_hybrid'],
                            'test_macro':test_report['macro_core'][selected+'_hybrid'],'selection_rule':config['model_selection']})
    return result


class ExpandedService:
    def __init__(self,bundle_dir):
        self.bundle_dir=Path(bundle_dir);self.manifest=json.loads((self.bundle_dir/'bundle.json').read_text(encoding='utf-8'))
        if self.manifest['task']!='service_expanded_v1':raise ValueError('확장 서비스 모델이 아닙니다.')
        for name,digest in self.manifest['files'].items():
            if fingerprint(self.bundle_dir/name)!=digest:raise ValueError('확장 모델 파일의 버전이 일치하지 않습니다.')
        self.stats=json.loads((self.bundle_dir/'statistics.json').read_text(encoding='utf-8'));self.models=[]
        name=self.manifest['selected_model'];torch.set_num_threads(self.manifest['config']['threads'])
        if name!='historical_average':
            for seed in self.manifest['seeds']:
                state=torch.load(self.bundle_dir/'runs'/f'{name}_s{seed}'/'best.pt',map_location='cpu',weights_only=True)
                if state['statistics_sha256']!=self.manifest['files']['statistics.json']:raise ValueError('확장 학습 통계가 일치하지 않습니다.')
                model=model_from_config(name,self.stats,state['config']);model.load_state_dict(state['state_dict']);model.eval();self.models.append(model)

    def origins(self):
        available={key.split('|')[0] for key in self.stats['public_pairs']}
        return [s for s in self.stats['station_order'] if s in available]

    def destinations(self,origin):
        available={key.split('|')[1] for key in self.stats['public_pairs'] if key.split('|')[0]==origin}
        return [s for s in self.stats['station_order'] if s in available]

    def recommend(self,origin,destination,when,policy='hybrid_first'):
        if policy not in ('hybrid_first','journey_mean'):raise ValueError('알 수 없는 확장 추천 기준입니다.')
        request,support=public_request(origin,destination,when,self.stats)
        if self.models:prediction=np.mean([neural_predict(m,[request],self.stats)[0] for m in self.models],axis=0)
        else:prediction=historical_predict(request,self.stats)
        weights=segment_seconds(request,self.stats);means,peaks=car_scores(prediction,weights)
        hybrid,available,eligible=hybrid_cars(prediction[None],weights[None],self.manifest['config']['threshold_percent'])
        car=int(hybrid[0]) if policy=='hybrid_first' else int(choose_cars(means[None],peaks[None])[0])
        worst=int(prediction[:,car-1].argmax());candidates=(np.flatnonzero(eligible[0])+1).tolist()
        return {'recommended_car':car,'mean_percent':float(means[car-1]),'peak_percent':float(peaks[car-1]),
                'first_segment_percent':float(prediction[0,car-1]),'comfort_candidates':candidates,
                'comfort_available':bool(available[0]),'fallback_used':policy=='hybrid_first' and not bool(available[0]),
                'policy':policy,'path':list(request.path),'worst_segment':f'{request.path[worst]}→{request.path[worst+1]}',
                'car_means':means.tolist(),'first_segment_cars':prediction[0].tolist(),'trajectory':prediction.tolist(),
                'segment_seconds':weights.tolist(),'model':self.manifest['selected_model'],'model_version':self.manifest['version'],
                'training_support':support,'near_tie':bool(np.sort(means)[1]-np.sort(means)[0]<1)}
