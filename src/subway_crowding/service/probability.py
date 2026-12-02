"""Schedule-only first34 binary prediction, time-separated calibration and policy."""
from collections import Counter
from datetime import datetime
import copy
import json
import logging
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from subway_crowding.evaluation.baselines import fingerprint,read_samples
from subway_crowding.service.core import Request,encode,request_from_sample
from subway_crowding.service.pipeline import derive_cases,write
from subway_crowding.service.expanded import CORE_GROUPS,group_masks,metrics,public_request
from subway_crowding.service.routing import RoutedService,load_cases,apply as old_apply
from subway_crowding.training.lstm import configure

LOG=logging.getLogger(__name__)


class First34Net(nn.Module):
    def __init__(self,station_count,config):
        super().__init__();e=config['embedding_size'];h=config['hidden_size']
        self.embedding=nn.Embedding(station_count+1,e,padding_idx=0)
        self.head=nn.Sequential(nn.Linear(10+2*e,h),nn.GELU(),nn.Linear(h,h//2),nn.GELU(),nn.Linear(h//2,10))

    def forward(self,numeric,categorical):
        return self.head(torch.cat((numeric,self.embedding(categorical).flatten(start_dim=1)),dim=1))


def dataset(path,split,stats):
    samples=derive_cases(list(read_samples(path,split)))
    requests=[request_from_sample(s,stats,1) for s in samples]
    numeric,categorical=encode(requests,stats)
    first=np.array([s['targets'][0]['cars_percent'] for s in samples],dtype=np.float32)
    limits=stats['support_limits'];support=[]
    for request in requests:
        key=f'{request.path[0]}|{request.path[1]}|{request.weekday}|{request.seconds//3600}|1'
        v=stats['journey_coverage'].get(key,{'samples':0,'dates':0})
        support.append(v['samples']>=limits['samples'] and v['dates']>=limits['dates'])
    return {'numeric':numeric[:,0],'categorical':categorical[:,0],'y':torch.from_numpy((first<=34).astype(np.float32)),
            'ids':np.array([s['sample_id'] for s in samples]),'dates':np.array([s['service_date'] for s in samples]),
            'support':np.array(support),'first':first}


@torch.inference_mode()
def logits(model,data,batch):
    model.eval()
    return torch.cat([model(data['numeric'][i:i+batch],data['categorical'][i:i+batch])
                      for i in range(0,len(data['numeric']),batch)]).numpy().astype(np.float64)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-50,50)))


def logit(p):
    p=np.clip(p,1e-7,1-1e-7);return np.log(p)-np.log1p(-p)


def probability_metrics(p,y,bins=10):
    p=np.asarray(p,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    p=np.clip(p,1e-7,1-1e-7);index=np.minimum((p*bins).astype(int),bins-1)
    reliability=[];ece=0.
    for b in range(bins):
        mask=index==b;n=int(mask.sum())
        confidence=float(p[mask].mean()) if n else None;frequency=float(y[mask].mean()) if n else None
        if n:ece+=n/p.size*abs(confidence-frequency)
        reliability.append({'bin':b,'count':n,'mean_probability':confidence,'observed_fraction':frequency})
    return {'cells':p.size,'brier':float(np.square(p-y).mean()),
            'log_loss':float(-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()),'ece10':ece,
            'mean_probability':float(p.mean()),'observed_fraction':float(y.mean()),'reliability':reliability}


def fit_one(train,stats,config,seed,out):
    configure(seed,config['threads']);start=time.perf_counter()
    fit_ids=torch.from_numpy(np.flatnonzero(train['dates']<=config['inner_fit_end']))
    stop_ids=np.flatnonzero(train['dates']>=config['inner_stop_start'])
    model=First34Net(len(stats['stations']),config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(seed);best=float('inf');best_epoch=0;stale=0;history=[]
    subset={k:v[stop_ids] for k,v in train.items()}
    for epoch in range(1,config['max_epochs']+1):
        model.train()
        for ids in fit_ids[torch.randperm(len(fit_ids),generator=generator)].split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(train['numeric'][ids],train['categorical'][ids]),train['y'][ids])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step()
        p=sigmoid(logits(model,subset,config['batch_size']));score=probability_metrics(p,subset['y'].numpy())
        history.append({'epoch':epoch,'stop_brier':score['brier'],'stop_log_loss':score['log_loss']})
        LOG.info('First34 s%d epoch%02d stop Brier %.5f',seed,epoch,score['brier'])
        if score['brier']<best:best=score['brier'];best_epoch=epoch;stale=0
        else:stale+=1
        if stale>=config['patience']:break
    # Reinitialize: full original train refit for the selected epoch count.
    configure(seed,config['threads']);model=First34Net(len(stats['stations']),config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(seed)
    for epoch in range(best_epoch):
        model.train()
        for ids in torch.randperm(len(train['y']),generator=generator).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(train['numeric'][ids],train['categorical'][ids]),train['y'][ids])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);optimizer.step()
    state={'state_dict':model.state_dict(),'config':config,'seed':seed,'selected_epochs':best_epoch,'inner_history':history,
           'inner_fit_origins':len(fit_ids),'inner_stop_origins':len(stop_ids),'full_refit_origins':len(train['y']),
           'seconds':time.perf_counter()-start,'parameter_count':sum(p.numel() for p in model.parameters()),
           'input':'first planned station numeric10 and origin8/next8 embeddings, no observed crowding','test_used':False}
    folder=out/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(state,folder/'best.pt')
    write(folder/'training.json',{k:v for k,v in state.items() if k!='state_dict'});model.eval()
    return model,state


def calibrate(p,calibrator):
    z=logit(p);kind=calibrator['method']
    if kind=='identity':return p.copy()
    if kind=='temperature':return sigmoid(z/calibrator['temperature'])
    if kind=='per_car_platt':return sigmoid(z*np.array(calibrator['slope'])+np.array(calibrator['intercept']))
    raise ValueError('unknown probability calibration')


def fit_calibrator(p,y,kind,regularization):
    if kind=='identity':return {'method':kind}
    z=torch.tensor(logit(p),dtype=torch.float64);target=torch.tensor(y,dtype=torch.float64)
    if kind=='temperature':
        a=torch.zeros(1,dtype=torch.float64,requires_grad=True);parameters=[a]
        def transformed():return z/a.clamp(-4,4).exp()
        def penalty():return a.square().mean()*regularization
    else:
        a=torch.zeros(10,dtype=torch.float64,requires_grad=True);b=torch.zeros(10,dtype=torch.float64,requires_grad=True);parameters=[a,b]
        def transformed():return z*a.clamp(-4,4).exp()+b
        def penalty():return (a.square().mean()+b.square().mean())*regularization
    optimizer=torch.optim.LBFGS(parameters,lr=.5,max_iter=100,line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(transformed(),target)+penalty()
        loss.backward();return loss
    optimizer.step(closure)
    if kind=='temperature':return {'method':kind,'temperature':float(a.detach().clamp(-4,4).exp()[0])}
    return {'method':kind,'slope':a.detach().clamp(-4,4).exp().tolist(),'intercept':b.detach().tolist()}


def recommend_cars(p,mean,peak,fallback,threshold=.5,always=False):
    eligible=p.max(axis=1)>=threshold
    candidate=np.abs(p-p.max(axis=1,keepdims=True))<=1e-12
    best=np.where(candidate,mean,np.inf).min(axis=1);candidate&=np.abs(mean-best[:,None])<=1e-9
    best=np.where(candidate,peak,np.inf).min(axis=1);candidate&=np.abs(peak-best[:,None])<=1e-9
    chosen=candidate.argmax(axis=1)+1
    return chosen if always else np.where(eligible,chosen,fallback),eligible


def request_probabilities(data,origins,p):
    mapping={str(s):i for i,s in enumerate(origins['ids'])}
    return p[np.array([mapping[str(s)] for s in data['ids']])]


def evaluate(cases,origin_data,raw,calibrated,router,config):
    fallback,_,_,_,_=old_apply(router,cases);rawp=request_probabilities(cases,origin_data,raw);p=request_probabilities(cases,origin_data,calibrated)
    mean=cases['lstm_pred_mean'];peak=cases['lstm_pred_peak']
    selected,available=recommend_cars(p,mean,peak,fallback,config['probability_threshold'])
    before,before_available=recommend_cars(rawp,mean,peak,fallback,config['probability_threshold'])
    always,_=recommend_cars(p,mean,peak,fallback,always=True)
    policies={'fixed8':np.full(len(fallback),8),'lstm':cases['lstm_hybrid_car'],'regret_router':fallback,
              'probability_raw':before,'probability_calibrated':selected,'probability_always_max':always}
    masks=group_masks(cases);masks['actual_first_possible']=(cases['true_first']<=34).any(axis=1)
    masks['actual_first_impossible']=~masks['actual_first_possible'];masks['probability_fallback']=~available
    groups={}
    for name,mask in masks.items():
        groups[name]={n:metrics(cases,c,mask,34) for n,c in policies.items()}
    macro={n:{f:float(np.mean([groups[g][n][f] for g in CORE_GROUPS])) for f in ('first_success','mean_regret','top1')} for n in policies}
    row=np.arange(len(selected));y=(cases['true_first']<=34).astype(float)
    selector={'raw':probability_metrics(rawp[row,before-1],y[row,before-1]),
              'calibrated':probability_metrics(p[row,selected-1],y[row,selected-1]),
              'high_probability_notice_fraction':float(available.mean()),
              'high_probability_success':float(y[row[available],selected[available]-1].mean()) if available.any() else None,
              'no_probability_notice_precision':float((~masks['actual_first_possible'])[~available].mean()) if (~available).any() else None}
    return {'groups':groups,'macro_core':macro,'selected_car_calibration':selector},policies,p


def paired_dates(cases,policies,config):
    row=np.arange(len(cases['dates']));new=policies['probability_calibrated'];mean=cases['true_mean'];first=cases['true_first']
    masks=group_masks(cases);names=['all',*CORE_GROUPS];dates=sorted(set(cases['dates']));output={}
    counts=np.array([[np.count_nonzero(masks[g]&(cases['dates']==d)) for g in names] for d in dates])
    for reference in ('regret_router','lstm','fixed8'):
        old=policies[reference];dr=mean[row,new-1]-mean[row,old-1]
        ds=(first[row,new-1]<=34).astype(float)-(first[row,old-1]<=34).astype(float)
        sums=[np.array([[v[masks[g]&(cases['dates']==d)].sum() for g in names] for d in dates]) for v in (dr,ds)]
        rng=np.random.default_rng(config['bootstrap_seed']);values=[]
        for _ in range(config['bootstrap_replicates']):
            ids=rng.integers(len(dates),size=len(dates));n=counts[ids].sum(axis=0)
            if not n.all():continue
            value=np.stack([s[ids].sum(axis=0)/n for s in sums]);values.append(np.column_stack((value,value[:,1:].mean(axis=1))))
        values=np.array(values);output[reference]={g:{'regret_difference_95ci':np.quantile(values[:,0,j],[.025,.975]).tolist(),
                                                    'first_success_difference_95ci':np.quantile(values[:,1,j],[.025,.975]).tolist()}
                                                for j,g in enumerate([*names,'macro_core'])}
    return output


def calibration_intervals(raw,cal,y,dates,config):
    p=np.clip(raw,1e-7,1-1e-7);q=np.clip(cal,1e-7,1-1e-7)
    diffs={'brier':((q-y)**2-(p-y)**2).mean(axis=1),
           'log_loss':(-(y*np.log(q)+(1-y)*np.log1p(-q))+y*np.log(p)+(1-y)*np.log1p(-p)).mean(axis=1)}
    days=sorted(set(dates));counts=np.array([(dates==d).sum() for d in days]);output={}
    for metric,values in diffs.items():
        sums=np.array([values[dates==d].sum() for d in days]);rng=np.random.default_rng(config['bootstrap_seed']);draws=[]
        for _ in range(config['bootstrap_replicates']):
            ids=rng.integers(len(days),size=len(days));draws.append(sums[ids].sum()/counts[ids].sum())
        output[metric]={'difference':float(values.mean()),'difference_95ci':np.quantile(draws,[.025,.975]).tolist()}
    return output


def run(data_dir,source,old,out,config,replay=False):
    out.mkdir(parents=True,exist_ok=True);configure(42,config['threads'])
    stats=json.loads((source/'statistics.json').read_text(encoding='utf-8'))
    protocol={'config':config,'source_sha256':fingerprint(Path(__file__)),'statistics_sha256':fingerprint(source/'statistics.json'),
              'input_sha256':{n:fingerprint(data_dir/n) for n in ('train.jsonl.gz','val.jsonl.gz','manifest.json')},
              'old_router_sha256':fingerprint(old/'router.json')}
    if replay:
        if json.loads((out/'protocol.json').read_text(encoding='utf-8'))!=protocol:raise ValueError('probability replay protocol mismatch')
    else:write(out/'protocol.json',protocol)
    train=dataset(data_dir/'train.jsonl.gz','train',stats);val=dataset(data_dir/'val.jsonl.gz','val',stats)
    models=[];training={}
    for seed in config['seeds']:
        if replay:
            state=torch.load(out/f'seed{seed}/best.pt',map_location='cpu',weights_only=True)
            model=First34Net(len(stats['stations']),config);model.load_state_dict(state['state_dict']);model.eval()
        else:model,state=fit_one(train,stats,config,seed,out)
        models.append(model);training[str(seed)]={k:v for k,v in state.items() if k!='state_dict'}
    valp=np.mean([sigmoid(logits(m,val,config['batch_size'])) for m in models],axis=0)
    cal_mask=(val['dates']<=config['calibration_end'])&val['support'];audit=(val['dates']>=config['audit_start'])&val['support']
    if set(val['dates'][cal_mask])&set(val['dates'][audit]):raise ValueError('calibration/audit overlap')
    calibrators={name:fit_calibrator(valp[cal_mask],val['y'].numpy()[cal_mask],name,config['calibration_regularization']) for name in config['calibrators']}
    audit_metrics={name:probability_metrics(calibrate(valp[audit],c),val['y'].numpy()[audit]) for name,c in calibrators.items()}
    selected=min(config['calibrators'],key=lambda n:audit_metrics[n]['brier']);calibrator=calibrators[selected]
    selection={'selected':selected,'calibrators':calibrators,'audit_metrics':audit_metrics,
               'calibration_dates':sorted(set(val['dates'][cal_mask].tolist())),'audit_dates':sorted(set(val['dates'][audit].tolist())),
               'calibration_origins':int(cal_mask.sum()),'audit_origins':int(audit.sum()),'test_used':False}
    if replay and json.loads((out/'calibration.json').read_text(encoding='utf-8'))!=selection:raise ValueError('calibration replay differs')
    write(out/'calibration.json',selection);LOG.info('Frozen calibrator %s; now reading test',selected)
    test=dataset(data_dir/'test.jsonl.gz','test',stats);raw=np.mean([sigmoid(logits(m,test,config['batch_size'])) for m in models],axis=0)
    corrected=calibrate(raw,calibrator);cases=load_cases(source/'test_cases.npz');router=json.loads((old/'router.json').read_text(encoding='utf-8'))
    evaluation,policies,p=evaluate(cases,test,raw,corrected,router,config)
    evaluation['paired_intervals']=paired_dates(cases,policies,config)
    support=test['support'];truth=test['y'].numpy()
    calibration_test={name:probability_metrics(calibrate(raw[support],c),truth[support]) for name,c in calibrators.items()}
    per_car={str(c+1):{'raw':probability_metrics(raw[support,c],truth[support,c]),
                     'calibrated':probability_metrics(corrected[support,c],truth[support,c])} for c in range(10)}
    result={'config':config,'training':training,'selection':selection,'test':evaluation,
            'probability_test':calibration_test,'per_car_calibration':per_car,
            'calibration_change_intervals':calibration_intervals(raw[support],corrected[support],truth[support],test['dates'][support],config),
            'counts':{'train_origins':len(train['ids']),'test_unique_supported_origins':int(support.sum()),'test_requests':len(cases['ids'])},
            'test_input_sha256':fingerprint(data_dir/'test.jsonl.gz'),'test_cases_sha256':fingerprint(source/'test_cases.npz'),
            'limitations':['same previously explored July test','first34 not seat probability','probability is past-pattern conditional event frequency',
                           'calibration fit/audit separated; audit method selection is not independent final test','correlated cars and overlapping journeys']}
    write(out/'evaluation.json',result)
    np.savez_compressed(out/'test_probabilities.npz',ids=test['ids'],dates=test['dates'],support=support,truth=truth,raw=raw,calibrated=corrected)
    np.savez_compressed(out/'test_decisions.npz',ids=cases['ids'],horizon=cases['horizon'],probabilities=p,**policies)
    files={'calibration.json':fingerprint(out/'calibration.json')}
    for seed in config['seeds']:files[f'seed{seed}/best.pt']=fingerprint(out/f'seed{seed}/best.pt')
    write(out/'bundle.json',{'task':'first34_probability_v1','version':'prob34-'+fingerprint(out/'calibration.json')[:12],
                            'files':files,'config':config,'statistics_sha256':protocol['statistics_sha256'],
                            'old_router_sha256':protocol['old_router_sha256'],'calibrator':calibrator})
    return result


class ProbabilityRecommender:
    """Wrap the unchanged Regret service; expose first34 probabilities and recommendation."""
    def __init__(self,path,regret_bundle):
        self.path=Path(path);self.manifest=json.loads((self.path/'bundle.json').read_text(encoding='utf-8'))
        for name,digest in self.manifest['files'].items():
            if fingerprint(self.path/name)!=digest:raise ValueError('확률 모델 파일이 일치하지 않습니다.')
        self.base=RoutedService(regret_bundle);self.stats=self.base.stats;self.models=[]
        if fingerprint(Path(regret_bundle)/'statistics.json')!=self.manifest['statistics_sha256']:raise ValueError('학습 통계 불일치')
        if fingerprint(Path(regret_bundle)/'router.json')!=self.manifest['old_router_sha256']:raise ValueError('대안 선택표 불일치')
        for seed in self.manifest['config']['seeds']:
            state=torch.load(self.path/f'seed{seed}/best.pt',map_location='cpu',weights_only=True)
            model=First34Net(len(self.stats['stations']),state['config']);model.load_state_dict(state['state_dict']);model.eval();self.models.append(model)

    def recommend(self,origin,destination,when):
        request,_=public_request(origin,destination,when,self.stats)
        numeric,categorical=encode([Request(request.path[:2],request.weekday,request.seconds)],self.stats)
        with torch.inference_mode():raw=np.mean([sigmoid(m(numeric[:,0],categorical[:,0]).numpy().astype(float)) for m in self.models],axis=0)
        p=calibrate(raw,self.manifest['calibrator']);base=self.base.recommend(origin,destination,when)
        lstm=self.base.predictors['lstm'].recommend(origin,destination,when)
        chosen,available=recommend_cars(p,np.array(lstm['car_means'])[None],np.max(lstm['trajectory'],axis=0)[None],
                                        np.array([base['recommended_car']]),self.manifest['config']['probability_threshold'])
        car=int(chosen[0]);return {'recommended_car':car,'first34_probability':float(p[0,car-1]),
                                 'car_probabilities':p[0].tolist(),'raw_car_probabilities':raw[0].tolist(),
                                 'probability_fallback':not bool(available[0]),'probability_threshold':self.manifest['config']['probability_threshold'],
                                 'fallback_recommendation':base['recommended_car'],'model_version':self.manifest['version'],
                                 'path':list(request.path),'crowding_prediction_model':'lstm',
                                 'first_segment_percent':lstm['first_segment_cars'][car-1],'mean_percent':lstm['car_means'][car-1],
                                 'note':'첫 구간34% 이하 사건의 과거 패턴 확률이며 좌석 확보 확률이 아닙니다.'}
