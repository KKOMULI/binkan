"""Freeze a validation-selected probability threshold before one test comparison."""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.service.pipeline import write
from subway_crowding.service.expanded import CORE_GROUPS,group_masks,metrics
from subway_crowding.service.routing import load_cases,apply as router_apply
from subway_crowding.service.probability import (First34Net,ProbabilityRecommender,calibrate,dataset,logits,
                                               sigmoid,request_probabilities,recommend_cars,paired_dates)


def threshold_cars(p,cases,fallback,t):
    return recommend_cars(p,cases['lstm_pred_mean'],cases['lstm_pred_peak'],fallback,t)


def table(p,cases,fallback,thresholds,mask):
    output=[];row=np.arange(len(p));truth=cases['true_first']<=34
    for t in thresholds:
        cars,active=threshold_cars(p,cases,fallback,t);chosen=cars-1
        regret=cases['true_mean'][row,chosen]-cases['true_mean'].min(axis=1)
        success=truth[row,chosen]
        output.append({'threshold':t,'requests':int(mask.sum()),'successes':int(success[mask].sum()),
                       'first_success':float(success[mask].mean()),'regret_sum':float(regret[mask].sum()),
                       'mean_regret':float(regret[mask].mean()),'fallback_fraction':float((~active)[mask].mean())})
    return output


def choose(rows):
    return min(rows,key=lambda v:(-v['successes'],v['regret_sum'],-v['threshold']))


def run(data_dir,source,old,probability,out,config):
    out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((probability/'bundle.json').read_text(encoding='utf-8'))
    stats=json.loads((source/'statistics.json').read_text(encoding='utf-8'))
    torch.set_num_threads(manifest['config']['threads'])
    val=dataset(data_dir/'val.jsonl.gz','val',stats);networks=[]
    for seed in manifest['config']['seeds']:
        state=torch.load(probability/f'seed{seed}/best.pt',map_location='cpu',weights_only=True)
        net=First34Net(len(stats['stations']),state['config']);net.load_state_dict(state['state_dict']);net.eval();networks.append(net)
    raw=np.mean([sigmoid(logits(m,val,manifest['config']['batch_size'])) for m in networks],axis=0)
    corrected=calibrate(raw,manifest['calibrator']);cases=load_cases(source/'val_cases.npz');p=request_probabilities(cases,val,corrected)
    router=json.loads((old/'router.json').read_text(encoding='utf-8'));fallback=router_apply(router,cases)[0]
    selection_mask=(cases['dates']>=config['selection_start'])&(cases['dates']<=config['selection_end'])
    rows=table(p,cases,fallback,config['thresholds'],selection_mask);winner=choose(rows)
    chosen,active=threshold_cars(p,cases,fallback,winner['threshold'])
    selection={'config':config,'selected_threshold':winner['threshold'],'selected_validation':winner,
               'threshold_table':rows,'all_nine_days_diagnostic':table(p,cases,fallback,config['thresholds'],np.ones(len(p),bool)),
               'selection_dates':sorted(set(cases['dates'][selection_mask].tolist())),
               'probability_bundle_sha256':fingerprint(probability/'bundle.json'),
               'router_sha256':fingerprint(old/'router.json'),'validation_sha256':fingerprint(source/'val_cases.npz'),
               'source_sha256':fingerprint(Path(__file__)),'test_used':False}
    write(out/'selection.json',selection)
    np.savez_compressed(out/'validation_probabilities.npz',ids=cases['ids'],horizon=cases['horizon'],probabilities=p,
                        selection_mask=selection_mask,fallback=fallback,selected=chosen)
    # Threshold grid and winner now immutable. No test threshold search follows.
    test=load_cases(source/'test_cases.npz');saved=load_cases(probability/'test_decisions.npz')
    if not np.array_equal(test['ids'],saved['ids']) or not np.array_equal(test['horizon'],saved['horizon']):raise ValueError('test request alignment')
    p=saved['probabilities'];fallback=saved['regret_router'];chosen,active=threshold_cars(p,test,fallback,winner['threshold'])
    policies={'regret_router':fallback,'lstm':saved['lstm'],'fixed8':saved['fixed8'],
              'probability_0.5':saved['probability_calibrated'],'probability_selected':chosen}
    groups={g:{n:metrics(test,c,mask,34) for n,c in policies.items()} for g,mask in group_masks(test).items()}
    macro={n:{f:float(np.mean([groups[g][n][f] for g in CORE_GROUPS])) for f in ('first_success','mean_regret','top1')} for n in policies}
    intervals=paired_dates(test,{**policies,'probability_calibrated':chosen},config)
    comparison_half=paired_dates(test,{**policies,'regret_router':saved['probability_calibrated'],
                                       'probability_calibrated':chosen},config)['regret_router']
    adopt=(intervals['regret_router']['all']['first_success_difference_95ci'][0]>0 and
           macro['probability_selected']['first_success']>=macro['regret_router']['first_success'])
    row=np.arange(len(p));truth=test['true_first']<=34;ns=truth[row,chosen-1];os=truth[row,fallback-1]
    result={'selection_sha256':fingerprint(out/'selection.json'),'selected_threshold':winner['threshold'],
            'groups':groups,'macro_core':macro,'paired_intervals':intervals,'paired_vs_0.5':comparison_half,
            'fallback_fraction':float((~active).mean()),'adopt':bool(adopt),
            'changes_vs_router':{'rescued':int((ns&~os).sum()),'lost':int((~ns&os).sum())},
            'test_sha256':fingerprint(source/'test_cases.npz'),'test_status':config['limitations']}
    write(out/'evaluation.json',result)
    write(out/'deployment.json',{'selection_sha256':fingerprint(out/'selection.json'),'adopt':bool(adopt),
                                 'selected_threshold':winner['threshold'],'test_all':groups['all'],
                                 'test_macro':macro,'rule':config['deployment_gate']})
    np.savez_compressed(out/'test_decisions.npz',ids=test['ids'],horizon=test['horizon'],selected=chosen,active=active)
    return result


class ThresholdRecommender(ProbabilityRecommender):
    def __init__(self,probability,regret,policy):
        super().__init__(probability,regret)
        path=Path(policy);selection=json.loads((path/'selection.json').read_text(encoding='utf-8'))
        deployment=json.loads((path/'deployment.json').read_text(encoding='utf-8'))
        if fingerprint(path/'selection.json')!=deployment['selection_sha256']:raise ValueError('임계값 선택 파일 불일치')
        if fingerprint(Path(probability)/'bundle.json')!=selection['probability_bundle_sha256']:raise ValueError('확률 모델 버전 불일치')
        if fingerprint(Path(regret)/'router.json')!=selection['router_sha256']:raise ValueError('대안 추천 버전 불일치')
        self.manifest=copy.deepcopy(self.manifest);self.manifest['config']['probability_threshold']=selection['selected_threshold']
        self.manifest['version']+='-threshold-'+deployment['selection_sha256'][:10]
        self.selection=selection;self.deployment=deployment
