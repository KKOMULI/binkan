"""Select low Regret among validation thresholds within a paired one-SE band."""
from pathlib import Path
import json

import numpy as np

from subway_crowding.evaluation.baselines import fingerprint
from subway_crowding.service.expanded import CORE_GROUPS,group_masks,metrics
from subway_crowding.service.pipeline import write
from subway_crowding.service.routing import load_cases
from subway_crowding.service.probability import paired_dates
from subway_crowding.service.probability_threshold import table,choose,threshold_cars


def paired_se(differences,dates):
    days=sorted(set(dates));d=len(days)
    if d<2:raise ValueError('paired date uncertainty requires at least two dates')
    counts=np.array([(dates==day).sum() for day in days],dtype=float)
    sums=np.array([differences[dates==day].sum() for day in days],dtype=float)
    delta=float(sums.sum()/counts.sum())
    se=float(np.sqrt(d/(d-1)*np.square(sums-delta*counts).sum())/counts.sum())
    return delta,se


def select_band(p,cases,fallback,grid,mask,standard_errors=1.):
    rows=table(p,cases,fallback,grid,mask);best=choose(rows);row=np.arange(len(p))
    best_car=threshold_cars(p,cases,fallback,best['threshold'])[0]
    truth=cases['true_first']<=34;best_success=truth[row,best_car-1].astype(float)
    for record in rows:
        c=threshold_cars(p,cases,fallback,record['threshold'])[0]
        success=truth[row,c-1].astype(float)
        deficit,se=paired_se((best_success-success)[mask],cases['dates'][mask])
        record.update(success_deficit=deficit,paired_date_se=se,
                      within_band=bool(deficit<=standard_errors*se+1e-15))
    eligible=[r for r in rows if r['within_band']]
    selected=min(eligible,key=lambda r:(r['regret_sum'],-r['successes'],-r['threshold']))
    return rows,best,selected


def run(source,probability,prior,out,config):
    out.mkdir(parents=True,exist_ok=True)
    prior_selection=json.loads((prior/'selection.json').read_text(encoding='utf-8'))
    val=load_cases(source/'val_cases.npz');saved=load_cases(prior/'validation_probabilities.npz')
    if not np.array_equal(val['ids'],saved['ids']) or not np.array_equal(val['horizon'],saved['horizon']):raise ValueError('validation alignment changed')
    rows,best,winner=select_band(saved['probabilities'],val,saved['fallback'],
                                prior_selection['config']['thresholds'],saved['selection_mask'],config['standard_errors'])
    selection={'config':config,'threshold_table':rows,'empirical_best':best,'selected_validation':winner,
               'selected_threshold':winner['threshold'],'selection_dates':prior_selection['selection_dates'],
               'prior_selection_sha256':fingerprint(prior/'selection.json'),
               'validation_sha256':fingerprint(source/'val_cases.npz'),
               'validation_probabilities_sha256':fingerprint(prior/'validation_probabilities.npz'),
               'source_sha256':fingerprint(Path(__file__)),'test_used':False}
    write(out/'selection.json',selection)
    # Validation rule fixed; only now access test recommendations.
    test=load_cases(source/'test_cases.npz');pred=load_cases(probability/'test_decisions.npz')
    fallback=pred['regret_router'];selected,active=threshold_cars(pred['probabilities'],test,fallback,winner['threshold'])
    thirty=threshold_cars(pred['probabilities'],test,fallback,.3)[0]
    policies={'regret_router':fallback,'threshold_30':thirty,'threshold_50':pred['probability_calibrated'],'one_se_threshold':selected}
    groups={g:{n:metrics(test,c,mask,34) for n,c in policies.items()}for g,mask in group_masks(test).items()}
    macro={n:{f:float(np.mean([groups[g][n][f] for g in CORE_GROUPS]))for f in ('first_success','mean_regret','top1')}for n in policies}
    ci=paired_dates(test,{'probability_calibrated':selected,'regret_router':thirty,'lstm':pred['probability_calibrated'],'fixed8':fallback},config)
    intervals={n:ci[k]for n,k in [('threshold_30','regret_router'),('threshold_50','lstm'),('regret_router','fixed8')]}
    result={'selection_sha256':fingerprint(out/'selection.json'),'selected_threshold':winner['threshold'],
            'groups':groups,'macro_core':macro,'paired_intervals':intervals,
            'test_sha256':fingerprint(source/'test_cases.npz'),'fallback_fraction':float((~active).mean()),
            'demo_changed':False,'limitations':config['interpretation']+' Same repeatedly explored July test.'}
    write(out/'evaluation.json',result)
    np.savez_compressed(out/'test_decisions.npz',ids=test['ids'],horizon=test['horizon'],selected=selected,active=active)
    return result
