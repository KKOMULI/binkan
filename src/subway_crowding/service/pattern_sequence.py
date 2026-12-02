"""Causal-by-date historical profile tokens for schedule-only first34 prediction."""
from collections import defaultdict
from datetime import datetime
import copy
import gzip
import json
import logging
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.service.pipeline import write
from subway_crowding.service.probability import (dataset,logits,sigmoid,calibrate,fit_calibrator,probability_metrics,
    evaluate,paired_dates,calibration_intervals,recommend_cars,ProbabilityRecommender)
from subway_crowding.service.probability_family import FamilyProbabilityRecommender
from subway_crowding.service.routing import load_cases,RoutedService
from subway_crowding.service.core import Request,encode
from subway_crowding.service.expanded import public_request
from subway_crowding.training.lstm import configure

LOG=logging.getLogger(__name__)
PROFILE_LEVELS=('edge_weekday_slot','edge_daytype_slot','edge_slot','edge_daytype_hour','edge_hour',
                'edge_daytype','edge','network_daytype_slot','network_slot','network')


def profile_keys(origin,next_station,weekday,slot):
    daytype='wd' if weekday<5 else 'we';hour=slot//4;edge=f'{origin}>{next_station}'
    return [f'0|{edge}|{weekday}|{slot}',f'1|{edge}|{daytype}|{slot}',f'2|{edge}|{slot}',
            f'3|{edge}|{daytype}|{hour}',f'4|{edge}|{hour}',f'5|{edge}|{daytype}',f'6|{edge}',
            f'7|{daytype}|{slot}',f'8|{slot}','9|*']


class HistoricalProfiles:
    def __init__(self,config):
        self.config=config;self.records={};self.fit_dates=set();self.fit_rows=0

    def add(self,origin,next_station,day,seconds,first,split='train'):
        if split!='train':raise ValueError('profiles require train-only rows')
        weekday=datetime.fromisoformat(day).weekday();slot=seconds//900
        first=np.asarray(first,dtype=np.float64);value=np.r_[first/100.,first<=34]
        for key in profile_keys(origin,next_station,weekday,slot):
            if key not in self.records:self.records[key]={'n':0,'sum':np.zeros(20),'dates':set()}
            r=self.records[key];r['n']+=1;r['sum']+=value;r['dates'].add(day)
        self.fit_dates.add(day);self.fit_rows+=1

    def lookup(self,origin,next_station,weekday,slot):
        for level,key in enumerate(profile_keys(origin,next_station,weekday,slot)):
            r=self.records.get(key)
            if r is not None and r['n']>=self.config['profile_min_samples'] and len(r['dates'])>=self.config['profile_min_dates']:
                return r['sum']/r['n'],r['n'],len(r['dates']),level
        return np.zeros(20),0,0,len(PROFILE_LEVELS)

    def save(self,path):
        content={'config':self.config,'fit_split':'train','fit_dates':sorted(self.fit_dates),'fit_rows':self.fit_rows,
                 'records':{k:{'n':v['n'],'sum':v['sum'].tolist(),'dates':sorted(v['dates'])}for k,v in sorted(self.records.items())}}
        path.write_bytes(gzip.compress(json.dumps(content,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8'),mtime=0))

    @classmethod
    def load(cls,path):
        content=json.loads(gzip.decompress(Path(path).read_bytes()).decode('utf-8'))
        if content['fit_split']!='train':raise ValueError('invalid profile split')
        result=cls(content['config']);result.fit_dates=set(content['fit_dates']);result.fit_rows=content['fit_rows']
        result.records={k:{'n':v['n'],'sum':np.array(v['sum']), 'dates':set(v['dates'])}for k,v in content['records'].items()}
        return result


def tokens(origin,next_station,weekday,seconds,common,profile,config):
    result=[]
    for lag in config['lags_minutes']:
        shifted=seconds+lag*60;day_shift=shifted//86400;clock=shifted%86400;slot=clock//900
        token_weekday=(weekday+day_shift)%7;values,n,days,level=profile.lookup(origin,next_station,token_weekday,slot)
        phase=2*math.pi*(slot*900+450)/86400
        row=[*common,lag/75.,math.sin(phase),math.cos(phase),*values.tolist(),
             math.log1p(n)/math.log1p(10000),math.log1p(days)/math.log1p(42),float(n==0),level/10.]
        if len(row)!=config['numeric_size']:raise ValueError('profile token size mismatch')
        result.append(row)
    return np.asarray(result,dtype=np.float32)


def contexts(data,stats):
    inverse={v:k for k,v in stats['stations'].items()};category=data['categorical'].numpy()
    return [(inverse[int(c[0])],inverse[int(c[1])],datetime.fromisoformat(str(day)).weekday(),int(str(s).rsplit(':',1)[1]))
            for c,day,s in zip(category,data['dates'],data['ids'])]


def transform(data,stats,profile,config):
    ctx=contexts(data,stats);common=data['numeric'].numpy()[:,:9]
    value=np.stack([tokens(a,b,w,sec,common[i],profile,config)for i,(a,b,w,sec)in enumerate(ctx)])
    return {**data,'numeric':torch.from_numpy(value),
            'profile_cutoff':np.full(len(value),max(profile.fit_dates) if profile.fit_dates else '')}


def training_views(base,stats,config):
    dates=sorted(set(base['dates']));fit_days=[d for d in dates if d<=config['inner_fit_end']]
    ctx=contexts(base,stats);common=base['numeric'].numpy()[:,:9]
    value=np.zeros((len(ctx),len(config['lags_minutes']),config['numeric_size']),np.float32)
    cutoffs=np.full(len(ctx),'',dtype='<U10');profile=HistoricalProfiles(config);frozen=None
    for day in dates:
        indices=np.flatnonzero(base['dates']==day);cutoff=max(profile.fit_dates) if profile.fit_dates else ''
        if cutoff and cutoff>=day:raise ValueError('profile lookahead')
        for i in indices:
            a,b,w,sec=ctx[i];value[i]=tokens(a,b,w,sec,common[i],profile,config);cutoffs[i]=cutoff
        # All rows on this date are encoded before any labels on this date enter statistics.
        for i in indices:
            a,b,w,sec=ctx[i];profile.add(a,b,str(day),sec,base['first'][i])
        if day==max(fit_days):frozen=copy.deepcopy(profile)
    if frozen is None:raise ValueError('missing inner profile snapshot')
    full={**base,'numeric':torch.from_numpy(value),'profile_cutoff':cutoffs}
    fit_mask=base['dates']<=config['inner_fit_end'];stop_mask=base['dates']>=config['inner_stop_start']
    inner_fit={k:v[fit_mask]for k,v in full.items()}
    stop_base={k:v[stop_mask]for k,v in base.items()};inner_stop=transform(stop_base,stats,frozen,config)
    return full,inner_fit,inner_stop,profile


class PatternNet(nn.Module):
    def __init__(self,family,stations,config):
        super().__init__();self.family=family;e=config['embedding_size'];size=config['numeric_size']+2*e
        self.embedding=nn.Embedding(stations+1,e,padding_idx=0);length=len(config['lags_minutes'])
        if family=='mlp':
            h1,h2=config['mlp_hidden'];self.network=nn.Sequential(nn.Linear(length*size,h1),nn.GELU(),nn.Linear(h1,h2),nn.GELU(),nn.Linear(h2,10))
        elif family=='lstm':
            h=config['lstm_hidden'];self.sequence=nn.LSTM(size,h,batch_first=True)
            self.head=nn.Sequential(nn.Linear(h,config['lstm_head']),nn.GELU(),nn.Linear(config['lstm_head'],10))
        elif family=='transformer':
            d=config['transformer_dimension'];self.projection=nn.Linear(size,d)
            layer=nn.TransformerEncoderLayer(d,config['transformer_heads'],config['transformer_feedforward'],dropout=0.,
                                             activation='gelu',batch_first=True,norm_first=True)
            self.sequence=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
            position=torch.arange(length)[:,None];frequency=torch.exp(torch.arange(0,d,2)*(-math.log(10000)/d))
            encoding=torch.zeros(1,length,d);encoding[0,:,0::2]=torch.sin(position*frequency);encoding[0,:,1::2]=torch.cos(position*frequency)
            self.register_buffer('position',encoding)
            self.head=nn.Sequential(nn.Linear(d,config['transformer_head']),nn.GELU(),nn.Linear(config['transformer_head'],10))
        else:raise ValueError('unknown pattern family')

    def forward(self,numeric,categorical):
        embedding=self.embedding(categorical).flatten(start_dim=1)[:,None,:].expand(-1,numeric.shape[1],-1)
        x=torch.cat((numeric,embedding),dim=-1)
        if self.family=='mlp':return self.network(x.flatten(start_dim=1))
        if self.family=='lstm':sequence,_=self.sequence(x)
        else:sequence=self.sequence(self.projection(x)+self.position)
        return self.head(sequence[:,-1])


def fit_model(family,seed,full,inner_fit,inner_stop,stats,config,out):
    started=time.perf_counter()
    def fresh():
        configure(seed,config['threads']);net=PatternNet(family,len(stats['stations']),config)
        optimizer=torch.optim.AdamW(net.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        return net,optimizer,torch.Generator().manual_seed(seed)
    net,optimizer,generator=fresh()
    def epoch(data):
        net.train()
        for ids in torch.randperm(len(data['y']),generator=generator).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(net(data['numeric'][ids],data['categorical'][ids]),data['y'][ids])
            if not torch.isfinite(loss):raise ValueError('nonfinite pattern loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);optimizer.step()
    best=float('inf');best_epoch=0;stale=0;history=[]
    for n in range(1,config['max_epochs']+1):
        epoch(inner_fit);p=sigmoid(logits(net,inner_stop,config['batch_size']));score=probability_metrics(p,inner_stop['y'].numpy())
        history.append({'epoch':n,'stop_brier':score['brier']});LOG.info('pattern %s s%d epoch%02d Brier %.5f',family,seed,n,score['brier'])
        if score['brier']<best:best=score['brier'];best_epoch=n;stale=0
        else:stale+=1
        if stale>=config['patience']:break
    net,optimizer,generator=fresh()
    for _ in range(best_epoch):epoch(full)
    state={'family':family,'config':config,'seed':seed,'state_dict':net.state_dict(),'selected_epochs':best_epoch,
           'history':history,'parameter_count':sum(p.numel()for p in net.parameters()),'seconds':time.perf_counter()-started,
           'train_origins':len(full['y']),'inner_fit_origins':len(inner_fit['y']),'inner_stop_origins':len(inner_stop['y']),
           'profile_sha256':fingerprint(out/'profiles.json.gz'),'test_used':False}
    folder=out/family/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(state,folder/'best.pt')
    write(folder/'training.json',{k:v for k,v in state.items()if k!='state_dict'});net.eval();return net,state


def run(data_dir,source,old,baseline,out,config,replay=False):
    out.mkdir(parents=True,exist_ok=True);configure(42,config['threads'])
    stats=json.loads((source/'statistics.json').read_text(encoding='utf-8'))
    train_base=dataset(data_dir/'train.jsonl.gz','train',stats)
    full,inner_fit,inner_stop,profile=training_views(train_base,stats,config)
    if not replay:profile.save(out/'profiles.json.gz')
    else:
        check_path=out/'profiles_recomputed.json.gz';profile.save(check_path)
        if fingerprint(check_path)!=fingerprint(out/'profiles.json.gz'):raise ValueError('profile replay mismatch')
    protocol={'config':config,'source_sha256':fingerprint(Path(__file__)),'profile_sha256':fingerprint(out/'profiles.json.gz'),
              'inputs':{n:fingerprint(data_dir/n)for n in ('train.jsonl.gz','val.jsonl.gz','manifest.json')},
              'statistics_sha256':fingerprint(source/'statistics.json'),'router_sha256':fingerprint(old/'router.json'),
              'baseline_selection_sha256':fingerprint(baseline/'selection.json')}
    if replay and json.loads((out/'protocol.json').read_text(encoding='utf-8'))!=protocol:raise ValueError('pattern replay protocol mismatch')
    if not replay:write(out/'protocol.json',protocol)
    write(out/'feature_audit.json',{'fit_split':'train','train_dates':sorted(profile.fit_dates),'train_rows':profile.fit_rows,
        'profile_cells':len(profile.records),'full_refit_strict_prior_date':bool(np.all((full['profile_cutoff']=='')|(full['profile_cutoff']<full['dates']))),
        'inner_stop_profile_cutoff':sorted(set(inner_stop['profile_cutoff'].tolist())),
        'train_numeric_shape':list(full['numeric'].shape),'common_numeric':9,'historical_means':10,'historical_first34_frequencies':10,
        'other_features':'lag1,bin_clock2,log_samples1,log_dates1,missing1,fallback_level1',
        'normalization':'mean/100 and fixed log-count scales; no fitted global target normalization'})
    val_base=dataset(data_dir/'val.jsonl.gz','val',stats);val=transform(val_base,stats,profile,config)
    cases=load_cases(source/'val_cases.npz');router=json.loads((old/'router.json').read_text(encoding='utf-8'))
    cal_mask=(val['dates']<=config['calibration_end'])&val['support'];audit=(val['dates']>=config['audit_start'])&val['support']
    case_audit=cases['dates']>=config['audit_start'];audit_cases={k:v[case_audit]for k,v in cases.items()}
    models={};training={};calibrators={};validation={}
    for family in config['families']:
        models[family]=[];training[family]={}
        for seed in config['seeds']:
            if replay:
                state=torch.load(out/family/f'seed{seed}/best.pt',map_location='cpu',weights_only=True)
                net=PatternNet(family,len(stats['stations']),config);net.load_state_dict(state['state_dict']);net.eval()
            else:net,state=fit_model(family,seed,full,inner_fit,inner_stop,stats,config,out)
            models[family].append(net);training[family][str(seed)]={k:v for k,v in state.items()if k!='state_dict'}
        raw=np.mean([sigmoid(logits(m,val,config['batch_size']))for m in models[family]],axis=0)
        candidates={n:fit_calibrator(raw[cal_mask],val['y'].numpy()[cal_mask],n,config['calibration_regularization'])for n in config['calibrators']}
        scores={n:probability_metrics(calibrate(raw[audit],c),val['y'].numpy()[audit])for n,c in candidates.items()}
        selected=min(config['calibrators'],key=lambda n:scores[n]['brier']);calibrators[family]={'selected':selected,'calibrator':candidates[selected],'candidates':candidates,'audit_scores':scores}
        corrected=calibrate(raw,candidates[selected]);report,_,_=evaluate(audit_cases,val,raw,corrected,router,config);validation[family]=report
        np.savez_compressed(out/family/'validation_probabilities.npz',ids=val['ids'],dates=val['dates'],support=val['support'],raw=raw,calibrated=corrected)
        LOG.info('pattern %s calibration %s audit success %.5f Regret %.5f',family,selected,
                 report['groups']['all']['probability_calibrated']['first_success'],report['groups']['all']['probability_calibrated']['mean_regret'])
    baseline_selection=json.loads((baseline/'selection.json').read_text(encoding='utf-8'));baseline_family=baseline_selection['family']
    baseline_report=baseline_selection['validation'][baseline_family];baseline_brier=baseline_selection['calibrators'][baseline_family]['audit_scores'][baseline_selection['calibrators'][baseline_family]['selected']]['brier']
    contenders={'single_token_current':baseline_report,**validation}
    def score(n):
        m=contenders[n]['groups']['all']['probability_calibrated']
        brier=baseline_brier if n=='single_token_current' else calibrators[n]['audit_scores'][calibrators[n]['selected']]['brier']
        return (-m['first_success'],m['mean_regret'],brier,list(contenders).index(n))
    selected=min(contenders,key=score)
    selection={'candidate':selected,'validation':validation,'baseline_family':baseline_family,'baseline_validation':baseline_report,
               'calibrators':calibrators,'calibration_dates':sorted(set(val['dates'][cal_mask].tolist())),
               'audit_dates':sorted(set(val['dates'][audit].tolist())),'test_used':False,'rule':config['selection_rule']}
    if replay and json.loads((out/'selection.json').read_text(encoding='utf-8'))!=selection:raise ValueError('pattern selection changed')
    write(out/'selection.json',selection);LOG.info('Frozen pattern candidate %s; now test',selected)
    test_base=dataset(data_dir/'test.jsonl.gz','test',stats);test=transform(test_base,stats,profile,config)
    cases=load_cases(source/'test_cases.npz');baseline_cases=load_cases(baseline/baseline_family/'test_decisions.npz')
    reference=baseline_cases['selected'];reports={};probability_scores={};policies={};cis={};cal_changes={}
    for family in config['families']:
        raw=np.mean([sigmoid(logits(m,test,config['batch_size']))for m in models[family]],axis=0)
        corrected=calibrate(raw,calibrators[family]['calibrator']);report,policy,requestp=evaluate(cases,test,raw,corrected,router,config)
        reports[family]=report;policies[family]=policy['probability_calibrated'];support=test['support'];y=test['y'].numpy()
        probability_scores[family]={'raw':probability_metrics(raw[support],y[support]),'selected':probability_metrics(corrected[support],y[support])}
        cal_changes[family]=calibration_intervals(raw[support],corrected[support],y[support],test['dates'][support],config)
        cis[family]=paired_dates(cases,{'probability_calibrated':policies[family],'regret_router':reference,
                                      'lstm':policy['regret_router'],'fixed8':policy['fixed8']},config)
        np.savez_compressed(out/family/'test_probabilities.npz',ids=test['ids'],dates=test['dates'],support=support,truth=y,raw=raw,calibrated=corrected)
        np.savez_compressed(out/family/'test_decisions.npz',ids=cases['ids'],horizon=cases['horizon'],probabilities=requestp,selected=policies[family])
    baseline_result=json.loads((baseline/'evaluation.json').read_text(encoding='utf-8'))['test'][baseline_family]
    adopt=False
    if selected!='single_token_current':
        a=reports[selected]['groups']['all']['probability_calibrated'];b=baseline_result['groups']['all']['probability_calibrated']
        adopt=cis[selected]['regret_router']['all']['first_success_difference_95ci'][0]>0 and a['mean_regret']<=b['mean_regret']
    result={'config':config,'training':training,'selection':selection,'test':reports,'baseline_test':baseline_result,
            'probability_test':probability_scores,'paired_intervals':cis,'calibration_intervals':cal_changes,'adopt':bool(adopt),
            'counts':{'train':len(full['y']),'inner_fit':len(inner_fit['y']),'inner_stop':len(inner_stop['y']),
                      'val':len(val['y']),'test':len(test['y']),'test_supported':int(test['support'].sum()),'test_requests':len(cases['ids'])},
            'test_sha256':fingerprint(data_dir/'test.jsonl.gz')}
    write(out/'evaluation.json',result)
    if selected!='single_token_current':
        files={'profiles.json.gz':fingerprint(out/'profiles.json.gz'),'selection.json':fingerprint(out/'selection.json')}
        for seed in config['seeds']:
            name=f'{selected}/seed{seed}/best.pt';files[name]=fingerprint(out/name)
        current=reports[selected]['groups']['all']['probability_calibrated']
        write(out/'bundle.json',{'task':'first34_pattern_v1','selected_family':selected,'input_type':'historical_pattern_sequence',
            'adopt':bool(adopt),'version':'prob-pattern-'+fingerprint(out/'selection.json')[:12],'config':config,'files':files,
            'calibrator':calibrators[selected]['calibrator'],'statistics_sha256':protocol['statistics_sha256'],'old_router_sha256':protocol['router_sha256'],
            'deployment':{'adopt':bool(adopt),'test_all':{**reports[selected]['groups']['all'],'probability_selected':current},'test_macro':reports[selected]['macro_core']}})
    else:write(out/'bundle.json',{'task':'first34_pattern_v1','adopt':False,'selected_family':None,'reason':'validation retained current baseline'})
    return result


class PatternProbabilityRecommender(ProbabilityRecommender):
    def __init__(self,path,regret_bundle):
        self.path=Path(path);self.manifest=json.loads((self.path/'bundle.json').read_text(encoding='utf-8'))
        if self.manifest['selected_family'] is None:raise ValueError('패턴 모델은 검증에서 선택되지 않았습니다.')
        for name,digest in self.manifest['files'].items():
            if fingerprint(self.path/name)!=digest:raise ValueError('패턴 모델 파일 불일치')
        self.base=RoutedService(regret_bundle);self.stats=self.base.stats;self.profile=HistoricalProfiles.load(self.path/'profiles.json.gz');self.models=[]
        if fingerprint(Path(regret_bundle)/'statistics.json')!=self.manifest['statistics_sha256']:raise ValueError('학습 통계 불일치')
        if fingerprint(Path(regret_bundle)/'router.json')!=self.manifest['old_router_sha256']:raise ValueError('대안 표 불일치')
        family=self.manifest['selected_family']
        for seed in self.manifest['config']['seeds']:
            state=torch.load(self.path/family/f'seed{seed}/best.pt',map_location='cpu',weights_only=True)
            net=PatternNet(family,len(self.stats['stations']),self.manifest['config']);net.load_state_dict(state['state_dict']);net.eval();self.models.append(net)
        self.deployment=self.manifest['deployment'];self.selection=json.loads((self.path/'selection.json').read_text(encoding='utf-8'))

    def recommend(self,origin,destination,when):
        request,_=public_request(origin,destination,when,self.stats);numeric,category=encode([Request(request.path[:2],request.weekday,request.seconds)],self.stats)
        x=tokens(origin,request.path[1],request.weekday,request.seconds,numeric[0,0,:9].tolist(),self.profile,self.manifest['config'])
        with torch.inference_mode():raw=np.mean([sigmoid(m(torch.tensor(x[None]),category[:,0]).numpy().astype(float))for m in self.models],axis=0)
        p=calibrate(raw,self.manifest['calibrator']);base=self.base.recommend(origin,destination,when);lstm=self.base.predictors['lstm'].recommend(origin,destination,when)
        car,active=recommend_cars(p,np.array(lstm['car_means'])[None],np.max(lstm['trajectory'],axis=0)[None],np.array([base['recommended_car']]),.5)
        chosen=int(car[0]);return {'recommended_car':chosen,'first34_probability':float(p[0,chosen-1]),'car_probabilities':p[0].tolist(),
            'raw_car_probabilities':raw[0].tolist(),'probability_fallback':not bool(active[0]),'probability_threshold':.5,
            'fallback_recommendation':base['recommended_car'],'model_version':self.manifest['version'],'path':list(request.path),
            'crowding_prediction_model':'lstm','first_segment_percent':lstm['first_segment_cars'][chosen-1],'mean_percent':lstm['car_means'][chosen-1],
            'pattern_token_count':len(x),'pattern_profile_end':max(self.profile.fit_dates),'note':'과거 날짜 혼잡 패턴이며 당일 열차 관측·좌석 확률이 아닙니다.'}
