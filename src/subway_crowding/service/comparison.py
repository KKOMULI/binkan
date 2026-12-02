"""Extend M8 with an independent schedule-only Transformer, preserving M8 v1."""
import copy
import json
import logging
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from subway_crowding.evaluation.baselines import fingerprint, read_samples
from subway_crowding.service.core import PILOT, model_from_config
from subway_crowding.service.pipeline import data_tensors, derive_cases, evaluate_split, write
from subway_crowding.training.lstm import configure

LOGGER=logging.getLogger(__name__)
MODELS=('historical_average','lstm','transformer')


def train_transformer(data_dir,out,stats,config):
    """Read train/val only. Share v1 feature/scaler/labels and L1 training budget."""
    configure(config['seed'],config['threads'])
    train_cases=derive_cases(list(read_samples(data_dir/'train.jsonl.gz','train')))
    val_cases=derive_cases(list(read_samples(data_dir/'val.jsonl.gz','val')))
    _,numeric,categorical,actual,mask=data_tensors(train_cases,stats)
    _,vn,vc,vy,vm=data_tensors(val_cases,stats)
    model=model_from_config('transformer',stats,config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(config['seed'])
    best,stale,history,best_state,best_epoch=math.inf,0,[],None,0
    started=time.perf_counter()
    for epoch in range(1,config['max_epochs']+1):
        model.train();total=0.
        for idx in torch.randperm(len(actual),generator=generator).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            errors=(model(numeric[idx],categorical[idx])-(actual[idx]-stats['mean'])/stats['scale']).abs()
            loss=errors[mask[idx]].mean()
            if not torch.isfinite(loss):raise ValueError('nonfinite Transformer loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True)
            optimizer.step();total+=loss.item()*mask[idx].sum().item()
        model.eval();error=0.
        with torch.inference_mode():
            for i in range(0,len(vy),config['batch_size']):
                prediction=(model(vn[i:i+config['batch_size']],vc[i:i+config['batch_size']])*stats['scale']+stats['mean']).clamp_min(0)
                error+=(prediction.double()-vy[i:i+config['batch_size']].double()).abs()[vm[i:i+config['batch_size']]].sum().item()
        mae=error/vm.sum().item()
        history.append({'epoch':epoch,'train_unclipped_mae':total/mask.sum().item()*stats['scale'],'val_mae':mae})
        LOGGER.info('Service Transformer epoch %02d train %.4f val %.4f',epoch,history[-1]['train_unclipped_mae'],mae)
        if mae<best:best,best_epoch,stale,best_state=mae,epoch,0,copy.deepcopy(model.state_dict())
        else:stale+=1
        if stale>=config['patience']:break
    state={'model_type':'service_schedule_transformer','config':config,'state_dict':best_state,
           'best_epoch':best_epoch,'best_val_mae':best,'history':history,'training_seconds':time.perf_counter()-started,
           'parameter_count':sum(p.numel() for p in model.parameters()),
           'training_input_sha256':{n:fingerprint(data_dir/n) for n in ('train.jsonl.gz','val.jsonl.gz','manifest.json')},
           'statistics_sha256':fingerprint(out/'statistics.json'),
           'source_sha256':{n:fingerprint(Path(__file__).parent/n) for n in ('core.py','pipeline.py','comparison.py')},
           'environment':{'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,'device':'cpu'},
           'service_view':{'train_origins':len(train_cases),'val_origins':len(val_cases),'train_label_cells':int(mask.sum()),'val_label_cells':int(vm.sum())},
           'selection':'minimum masked all derived validation MAE; no test read during training',
           'attention':'causal known-planned-station attention, pad keys masked; no observed crowding'}
    torch.save(state,out/'service_transformer.pt')
    write(out/'training_transformer.json',{k:v for k,v in state.items() if k!='state_dict'})
    return state


def run(data_dir,base,out,config,replay=False):
    out.mkdir(parents=True,exist_ok=True)
    for n in ('statistics.json','service_lstm.pt'):
        if out.resolve()==base.resolve():raise ValueError('preserve original v1 output; use a separate directory')
        shutil.copyfile(base/n,out/n)
    stats=json.loads((out/'statistics.json').read_text(encoding='utf-8'))
    lstm_state=torch.load(out/'service_lstm.pt',map_location='cpu',weights_only=True)
    for k in lstm_state['config']:
        if config[k]!=lstm_state['config'][k]:raise ValueError(f'not the same LSTM training budget/input configuration: {k}')
    for n,digest in lstm_state['training_input_sha256'].items():
        if fingerprint(data_dir/n)!=digest:raise ValueError('M2 training input changed')
    if fingerprint(out/'statistics.json')!=lstm_state['statistics_sha256']:raise ValueError('LSTM scaler mismatch')
    if replay:
        state=torch.load(out/'service_transformer.pt',map_location='cpu',weights_only=True)
        if state['config']!=config or state['statistics_sha256']!=fingerprint(out/'statistics.json'):raise ValueError('replay protocol mismatch')
    else:state=train_transformer(data_dir,out,stats,config)
    configure(config['seed'],config['threads'])
    lstm=model_from_config('lstm',stats,lstm_state['config']);lstm.load_state_dict(lstm_state['state_dict']);lstm.eval()
    transformer=model_from_config('transformer',stats,config);transformer.load_state_dict(state['state_dict']);transformer.eval()
    validation=evaluate_split(data_dir,'val',lstm,stats,config,out,{'transformer':transformer})
    selected=min(MODELS,key=lambda m:validation['demo_pooled'][m]['mean_regret'])
    selection={'task':'service_schedule_only_v1','selected_model':selected,'test_used':False,
               'rule':'minimum supported 15-journey validation pooled Regret; ties HA then LSTM then Transformer; epochs by val MAE',
               'scope':'unchanged service input/features/data/scaler/labels/thresholds/objective from M8 v1',
               'validation':validation['demo_pooled']}
    if replay and (out/'selection.json').exists():
        if json.loads((out/'selection.json').read_text(encoding='utf-8'))!=selection:raise ValueError('validation selection changed')
    write(out/'selection.json',selection)
    LOGGER.info('Frozen three-model validation choice: %s; now reading test',selected)
    test=evaluate_split(data_dir,'test',lstm,stats,config,out,{'transformer':transformer})
    evaluation={'task':'service_schedule_only_v1','unit':'percentage_points','selection':selection,
                'splits':{'val':validation,'test':test},
                'input_sha256':{n:fingerprint(data_dir/n) for n in ('manifest.json','train.jsonl.gz','val.jsonl.gz','test.jsonl.gz')},
                'checkpoint_sha256':{m:fingerprint(out/f'service_{m}.pt') for m in ('lstm','transformer')},
                'reference_v1_evaluation_sha256':fingerprint(base/'evaluation.json'),
                'limitations':['already-explored July test; not a fresh holdout','one seed','no current crowding or train identity',
                               'not seat availability; first segment is a right-end crowding proxy']}
    # Verify unchanged HA/LSTM comparison before publishing the new bundle.
    old=json.loads((base/'evaluation.json').read_text(encoding='utf-8'))
    for split in ('val','test'):
        for name in ('historical_average','lstm'):
            for field,value in old['splits'][split]['demo_pooled'][name].items():
                if abs(evaluation['splits'][split]['demo_pooled'][name][field]-value)>1e-9:raise ValueError('v1 shared-cohort metric changed')
    write(out/'evaluation.json',evaluation)
    files=('statistics.json','service_lstm.pt','service_transformer.pt')
    write(out/'bundle.json',{'task':'service_schedule_only_v1','version':'m8-v2-'+fingerprint(out/f'service_{selected}.pt')[:10] if selected!='historical_average' else 'm8-v2-ha',
                            'selected_model':selected,'files':{n:fingerprint(out/n) for n in files},
                            'data_period':'2026-06-01 ~ 2026-07-31','pilot':list(PILOT),
                            'test_demo':test['demo_pooled'][selected],'selection_rule':selection['rule'],
                            'default_policy':'journey_mean','optional_policy':'early_space; no seat guarantee or probability'} )
    return evaluation
