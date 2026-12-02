"""Presentation adapters; trained models and their provenance stay unchanged."""
import numpy as np
import torch

from subway_crowding.service.core import Request,encode
from subway_crowding.service.expanded import public_request
from subway_crowding.service.probability import sigmoid,calibrate,recommend_cars

POLICY_VERSION='first34_lstm_or_transformer_mean_v2'
BEST_LABEL='민지의 빈칸 추천 · 기본'
MEAN_OPTIONS={
    '이동 중 평균 혼잡도 최소 · LSTM':'lstm',
    '이동 중 평균 혼잡도 최소 · Transformer':'transformer',
    'Historical Average · 이동 중 평균 최소':'historical_average',
}
MODEL_NAMES={'lstm':'LSTM','transformer':'Transformer','historical_average':'Historical Average'}


def recommend_mean(service,model,origin,destination,when):
    if model not in MODEL_NAMES:raise ValueError('지원하지 않는 비실시간 비교 모델입니다.')
    if hasattr(service,'predictors'):predictor=service.predictors[model]
    elif service.manifest['selected_model']==model:predictor=service
    else:raise ValueError('이 배포 묶음에는 선택한 비교 모델이 없습니다.')
    result=predictor.recommend(origin,destination,when,'journey_mean')
    return {**result,'comparison_model':model}


def first34_probabilities(predictor,origin,destination,when):
    """Direct probability inference: no legacy recommendation/router call."""
    request,_=public_request(origin,destination,when,predictor.stats)
    numeric,categorical=encode([Request(request.path[:2],request.weekday,request.seconds)],predictor.stats)
    with torch.inference_mode():
        raw=np.mean([sigmoid(net(numeric[:,0],categorical[:,0]).numpy().astype(float))for net in predictor.models],axis=0)
    return request,raw,calibrate(raw,predictor.manifest['calibrator'])


def recommend_best(predictor,origin,destination,when):
    """Max first34 probability at >=50%; otherwise Transformer mean minimum."""
    request,raw,p=first34_probabilities(predictor,origin,destination,when)
    forecast=predictor.base.predictors['transformer'].recommend(origin,destination,when,'journey_mean')
    fallback_car=forecast['recommended_car']
    selected,active=recommend_cars(p,np.asarray(forecast['car_means'])[None],
        np.max(forecast['trajectory'],axis=0)[None],np.array([fallback_car]),.5)
    car=int(selected[0]);fallback=not bool(active[0])
    source='transformer'if fallback else'lstm'
    rule='transformer_mean_fallback'if fallback else'first34_probability'
    values=[row[car-1]for row in forecast['trajectory']]
    worst=max(range(len(values)),key=values.__getitem__)
    aligned={**forecast,'recommended_car':car,'first_segment_percent':forecast['first_segment_cars'][car-1],
             'mean_percent':forecast['car_means'][car-1],'peak_percent':max(values),
             'worst_segment':f"{forecast['path'][worst]}→{forecast['path'][worst+1]}"}
    manifest=getattr(predictor,'manifest',{})
    probability_model=manifest.get('selected_family','mlp')if isinstance(manifest,dict)else'lstm'
    result={'recommended_car':car,'first34_probability':float(p[0,car-1]),
            'car_probabilities':p[0].tolist(),'raw_car_probabilities':raw[0].tolist(),
            'probability_fallback':fallback,'probability_threshold':.5,'fallback_recommendation':fallback_car,
            'model_version':predictor.manifest['version']+'-'+POLICY_VERSION,'path':list(request.path),
            'probability_prediction_model':probability_model,'crowding_prediction_model':'transformer',
            'recommendation_forecast_model':source,'recommendation_rule':rule,
            'first_segment_percent':aligned['first_segment_percent'],'mean_percent':aligned['mean_percent'],
            'peak_percent':aligned['peak_percent'],'display_policy_version':POLICY_VERSION,
            'note':'첫34 확률 최대, 최고확률50% 미만이면Transformer 이동평균 최소. 좌석 확보 확률이 아닙니다.'}
    return result,aligned
