"""Matched-input first34 MLP/LSTM/Transformer probability comparison."""
import copy
import json
import logging
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.service.pipeline import write
from subway_crowding.service.routing import RoutedService,load_cases
from subway_crowding.service.probability import (First34Net,ProbabilityRecommender,dataset,logits,sigmoid,
    fit_calibrator,calibrate,probability_metrics,evaluate,paired_dates,calibration_intervals)
from subway_crowding.training.lstm import configure

LOG=logging.getLogger(__name__)
COMMON=('seeds','embedding_size','batch_size','max_epochs','patience','learning_rate','weight_decay','threads',
        'inner_fit_end','inner_stop_start','calibration_end','audit_start','probability_threshold','calibrators','calibration_regularization')


class First34LSTM(nn.Module):
    def __init__(self,station_count,config):
        super().__init__();e=config['embedding_size'];h=config['lstm_hidden']
        self.embedding=nn.Embedding(station_count+1,e,padding_idx=0)
        self.lstm=nn.LSTM(10+2*e,h,batch_first=True)
        self.head=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.Linear(h,10))

    def forward(self,numeric,categorical):
        x=torch.cat((numeric,self.embedding(categorical).flatten(start_dim=1)),dim=1)
        output,_=self.lstm(x[:,None,:]);return self.head(output[:,0])


class First34Transformer(nn.Module):
    def __init__(self,station_count,config):
        super().__init__();e=config['embedding_size'];d=config['transformer_dimension']
        self.embedding=nn.Embedding(station_count+1,e,padding_idx=0)
        self.projection=nn.Linear(10+2*e,d)
        layer=nn.TransformerEncoderLayer(d,config['transformer_heads'],config['transformer_feedforward'],dropout=0.,
                                         activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(d,128),nn.GELU(),nn.Linear(128,10))

    def forward(self,numeric,categorical):
        x=torch.cat((numeric,self.embedding(categorical).flatten(start_dim=1)),dim=1)
        output=self.encoder(self.projection(x)[:,None,:]);return self.head(output[:,0])


def model(family,stats,config):
    cls={'mlp':First34Net,'lstm':First34LSTM,'transformer':First34Transformer}[family]
    return cls(len(stats['stations']),config)


def fit(family,seed,train,stats,config,out):
    configure(seed,config['threads']);started=time.perf_counter()
    fit_ids=torch.from_numpy(np.flatnonzero(train['dates']<=config['inner_fit_end']))
    stop_ids=np.flatnonzero(train['dates']>=config['inner_stop_start']);stop={k:v[stop_ids]for k,v in train.items()}
    def fresh():
        configure(seed,config['threads']);net=model(family,stats,config)
        optimizer=torch.optim.AdamW(net.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        return net,optimizer,torch.Generator().manual_seed(seed)
    net,optimizer,generator=fresh();best=float('inf');epoch_best=0;stale=0;history=[]
    def epoch(indices):
        net.train()
        for ids in indices[torch.randperm(len(indices),generator=generator)].split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(net(train['numeric'][ids],train['categorical'][ids]),train['y'][ids])
            if not torch.isfinite(loss):raise ValueError('nonfinite probability loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);optimizer.step()
    for n in range(1,config['max_epochs']+1):
        epoch(fit_ids);p=sigmoid(logits(net,stop,config['batch_size']));score=probability_metrics(p,stop['y'].numpy())
        history.append({'epoch':n,'stop_brier':score['brier'],'stop_log_loss':score['log_loss']})
        LOG.info('%s s%d epoch%02d stop Brier %.5f',family,seed,n,score['brier'])
        if score['brier']<best:best=score['brier'];epoch_best=n;stale=0
        else:stale+=1
        if stale>=config['patience']:break
    net,optimizer,generator=fresh()
    for _ in range(epoch_best):epoch(torch.arange(len(train['y'])))
    state={'family':family,'seed':seed,'config':config,'state_dict':net.state_dict(),'selected_epochs':epoch_best,'inner_history':history,
           'inner_fit_origins':len(fit_ids),'inner_stop_origins':len(stop_ids),'full_refit_origins':len(train['y']),
           'parameter_count':sum(p.numel()for p in net.parameters()),'seconds':time.perf_counter()-started,'test_used':False}
    folder=out/family/f'seed{seed}';folder.mkdir(parents=True,exist_ok=True);torch.save(state,folder/'best.pt')
    write(folder/'training.json',{k:v for k,v in state.items()if k!='state_dict'});net.eval();return net,state


def run(data_dir,source,old,mlp,out,config,replay=False):
    out.mkdir(parents=True,exist_ok=True);configure(42,config['threads'])
    stats=json.loads((source/'statistics.json').read_text(encoding='utf-8'))
    old_config=json.loads((mlp/'bundle.json').read_text(encoding='utf-8'))['config']
    if any(config[k]!=old_config[k]for k in COMMON):raise ValueError('MLP/common settings mismatch')
    original_protocol=json.loads((mlp/'protocol.json').read_text(encoding='utf-8'))
    for name,digest in original_protocol['input_sha256'].items():
        if fingerprint(data_dir/name)!=digest:raise ValueError('MLP/data mismatch')
    protocol={'config':config,'inputs':original_protocol['input_sha256'],'mlp_bundle_sha256':fingerprint(mlp/'bundle.json'),
              'statistics_sha256':fingerprint(source/'statistics.json'),'router_sha256':fingerprint(old/'router.json'),
              'source_sha256':fingerprint(Path(__file__))}
    if replay and json.loads((out/'protocol.json').read_text(encoding='utf-8'))!=protocol:raise ValueError('family replay protocol mismatch')
    if not replay:write(out/'protocol.json',protocol)
    train=dataset(data_dir/'train.jsonl.gz','train',stats);val=dataset(data_dir/'val.jsonl.gz','val',stats)
    cases=load_cases(source/'val_cases.npz');router=json.loads((old/'router.json').read_text(encoding='utf-8'))
    cal_mask=(val['dates']<=config['calibration_end'])&val['support'];audit=(val['dates']>=config['audit_start'])&val['support']
    case_audit=cases['dates']>=config['audit_start'];models={};training={};calibrators={};validation={}
    for family in config['families']:
        models[family]=[];training[family]={}
        for seed in config['seeds']:
            path=out/family/f'seed{seed}'/'best.pt'
            if family=='mlp':
                baseline=mlp/f'seed{seed}'/'best.pt'
                if not replay:path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(baseline,path)
                if fingerprint(path)!=fingerprint(baseline):raise ValueError('MLP baseline changed')
            if replay or family=='mlp':
                state=torch.load(path,map_location='cpu',weights_only=True);net=model(family,stats,config);net.load_state_dict(state['state_dict']);net.eval()
            else:net,state=fit(family,seed,train,stats,config,out)
            models[family].append(net);training[family][str(seed)]={k:v for k,v in state.items()if k!='state_dict'}
        raw=np.mean([sigmoid(logits(net,val,config['batch_size']))for net in models[family]],axis=0)
        candidates={kind:fit_calibrator(raw[cal_mask],val['y'].numpy()[cal_mask],kind,config['calibration_regularization'])for kind in config['calibrators']}
        scores={kind:probability_metrics(calibrate(raw[audit],c),val['y'].numpy()[audit])for kind,c in candidates.items()}
        selected=min(config['calibrators'],key=lambda n:scores[n]['brier']);calibrators[family]={'selected':selected,'calibrator':candidates[selected],
                                                                                          'candidates':candidates,'audit_scores':scores}
        corrected=calibrate(raw,candidates[selected]);audit_cases={k:v[case_audit]for k,v in cases.items()}
        report,_,_=evaluate(audit_cases,val,raw,corrected,router,config);validation[family]=report
        np.savez_compressed(out/family/'validation_probabilities.npz',ids=val['ids'],raw=raw,calibrated=corrected,dates=val['dates'],support=val['support'])
        LOG.info('%s calibration %s; audit success %.5f Regret %.5f',family,selected,
                 report['groups']['all']['probability_calibrated']['first_success'],report['groups']['all']['probability_calibrated']['mean_regret'])
    selected=min(config['families'],key=lambda n:(-validation[n]['groups']['all']['probability_calibrated']['first_success'],
                  validation[n]['groups']['all']['probability_calibrated']['mean_regret'],
                  calibrators[n]['audit_scores'][calibrators[n]['selected']]['brier'],config['families'].index(n)))
    selection={'family':selected,'calibrators':calibrators,'validation':validation,'rule':config['family_selection'],'test_used':False,
               'calibration_dates':sorted(set(val['dates'][cal_mask].tolist())),'audit_dates':sorted(set(val['dates'][audit].tolist()))}
    if replay and json.loads((out/'selection.json').read_text(encoding='utf-8'))!=selection:raise ValueError('family selection changed')
    write(out/'selection.json',selection);LOG.info('Frozen family %s; now test',selected)
    test=dataset(data_dir/'test.jsonl.gz','test',stats);cases=load_cases(source/'test_cases.npz');reports={};policies={};probability_scores={};changes={}
    for family in config['families']:
        raw=np.mean([sigmoid(logits(net,test,config['batch_size']))for net in models[family]],axis=0)
        corrected=calibrate(raw,calibrators[family]['calibrator'])
        report,policy,requestp=evaluate(cases,test,raw,corrected,router,config);reports[family]=report;policies[family]=policy['probability_calibrated']
        support=test['support'];y=test['y'].numpy()
        probability_scores[family]={'raw':probability_metrics(raw[support],y[support]),'selected':probability_metrics(corrected[support],y[support]),
            'all_methods':{n:probability_metrics(calibrate(raw[support],c),y[support])for n,c in calibrators[family]['candidates'].items()}}
        changes[family]=calibration_intervals(raw[support],corrected[support],y[support],test['dates'][support],config)
        np.savez_compressed(out/family/'test_probabilities.npz',ids=test['ids'],dates=test['dates'],support=support,truth=y,raw=raw,calibrated=corrected)
        np.savez_compressed(out/family/'test_decisions.npz',ids=cases['ids'],horizon=cases['horizon'],probabilities=requestp,selected=policies[family])
    ci={family:paired_dates(cases,{'probability_calibrated':p,'regret_router':policies['mlp'],
                                 'lstm':load_cases(mlp/'test_decisions.npz')['regret_router'],
                                 'fixed8':load_cases(mlp/'test_decisions.npz')['fixed8']},config)for family,p in policies.items()}
    baseline=reports['mlp']['groups']['all']['probability_calibrated'];current=reports[selected]['groups']['all']['probability_calibrated']
    adopt=selected!='mlp' and ci[selected]['regret_router']['all']['first_success_difference_95ci'][0]>0 and current['mean_regret']<=baseline['mean_regret']
    result={'config':config,'training':training,'selection':selection,'test':reports,'probability_test':probability_scores,
            'paired_intervals':ci,'calibration_intervals':changes,'adopt':bool(adopt),'test_sha256':fingerprint(data_dir/'test.jsonl.gz'),
            'counts':{'train':len(train['ids']),'val':len(val['ids']),'test':len(test['ids']),'test_supported_origins':int(test['support'].sum()),'requests':len(cases['ids'])}}
    write(out/'evaluation.json',result)
    files={'selection.json':fingerprint(out/'selection.json')}
    for seed in config['seeds']:
        name=f'{selected}/seed{seed}/best.pt';files[name]=fingerprint(out/name)
    write(out/'bundle.json',{'task':'first34_family_v1','selected_family':selected,'adopt':bool(adopt),
                            'version':'prob-family-'+fingerprint(out/'selection.json')[:12],'files':files,'config':config,
                            'calibrator':calibrators[selected]['calibrator'],'statistics_sha256':protocol['statistics_sha256'],
                            'old_router_sha256':protocol['router_sha256'],
                            'deployment':{'adopt':bool(adopt),'test_all':{**reports[selected]['groups']['all'],
                                'probability_selected':current},'test_macro':reports[selected]['macro_core']}})
    return result


class FamilyProbabilityRecommender(ProbabilityRecommender):
    def __init__(self,path,regret_bundle):
        self.path=Path(path);self.manifest=json.loads((self.path/'bundle.json').read_text(encoding='utf-8'))
        for name,digest in self.manifest['files'].items():
            if fingerprint(self.path/name)!=digest:raise ValueError('확률 비교 모델 파일 불일치')
        self.base=RoutedService(regret_bundle);self.stats=self.base.stats;self.models=[]
        if fingerprint(Path(regret_bundle)/'statistics.json')!=self.manifest['statistics_sha256']:raise ValueError('통계 버전 불일치')
        if fingerprint(Path(regret_bundle)/'router.json')!=self.manifest['old_router_sha256']:raise ValueError('대안 버전 불일치')
        family=self.manifest['selected_family']
        for seed in self.manifest['config']['seeds']:
            state=torch.load(self.path/family/f'seed{seed}/best.pt',map_location='cpu',weights_only=True)
            net=model(family,self.stats,self.manifest['config']);net.load_state_dict(state['state_dict']);net.eval();self.models.append(net)
        self.deployment=self.manifest['deployment'];self.selection=json.loads((self.path/'selection.json').read_text(encoding='utf-8'))
