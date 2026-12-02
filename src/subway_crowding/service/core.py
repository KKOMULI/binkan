"""Public inference boundary: planned stations, calendar weekday and clock only."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from subway_crowding.recommendation.journey import car_scores, recommend_car

PILOT = ('숙대입구', '삼각지', '신용산', '이촌', '동작', '총신대입구')


@dataclass(frozen=True)
class Request:
    path: tuple[str, ...]
    weekday: int
    seconds: int

    def __post_init__(self):
        if not 2 <= len(self.path) <= 6 or len(set(self.path)) != len(self.path):
            raise ValueError('1~5개 역의 연속 여정만 지원합니다.')
        if not 0 <= self.weekday < 7 or not 0 <= self.seconds < 86400:
            raise ValueError('올바른 날짜와 시각을 입력해 주세요.')


def request_from_sample(sample, stats, length=5):
    """Future labels, formation, past crowding and past timestamps are never read."""
    current = sample['inputs'][-1]
    order = stats['station_order']
    start = order.index(sample['origin_station'])
    step = order.index(current['next_station']) - start
    if not 1 <= length <= 5 or abs(step) != 1 or not 0 <= start + length * step < len(order):
        raise ValueError('unsupported planned route')
    path = tuple(order[start + h * step] for h in range(length+1))
    when = datetime.fromisoformat(sample['service_date'])
    return Request(path, when.weekday(), sample['prediction_time_seconds'])


def public_request(origin, destination, when: datetime, stats):
    if origin not in PILOT or destination not in PILOT:
        raise ValueError('지원 구간은 숙대입구→총신대입구 방향입니다.')
    a, b = PILOT.index(origin), PILOT.index(destination)
    if not a < b or b - a > 5:
        raise ValueError('출발역 다음의 도착역을 선택해 주세요. 반대 방향은 지원하지 않습니다.')
    if when.tzinfo is not None:
        from zoneinfo import ZoneInfo
        when = when.astimezone(ZoneInfo('Asia/Seoul'))
    request = Request(tuple(PILOT[a:b+1]), when.weekday(), when.hour * 3600 + when.minute * 60 + when.second)
    validate_support(request, stats)
    return request


def support_key(request):
    return '|'.join((request.path[0], request.path[1], str(request.weekday), str(request.seconds // 3600)))


def validate_support(request, stats):
    coverage = stats['coverage'].get(support_key(request), {'samples': 0, 'dates': 0})
    limits = stats['support_limits']
    if coverage['samples'] < limits['samples'] or coverage['dates'] < limits['dates']:
        raise ValueError('이 요일·시간대는 학습 관측이 부족합니다. 다른 시각을 선택해 주세요.')
    segment_seconds(request, stats)
    return coverage


def segment_seconds(request, stats):
    try:
        return np.array([stats['edge_seconds'][f'{a}|{b}'] for a, b in zip(request.path, request.path[1:])])
    except KeyError as error:
        raise ValueError('이 방향의 역간 소요 시간 자료가 없습니다.') from error


def encode(requests, stats, pad_to=None):
    """10 numeric values + origin/target station IDs for each planned horizon."""
    numeric, categorical = [], []
    for request in requests:
        phase = 2 * math.pi * request.seconds / 86400
        common = [math.sin(phase), math.cos(phase)] + [float(request.weekday == d) for d in range(7)]
        numbers = [common + [h / 5] for h in range(1, len(request.path))]
        categories = [[stats['stations'][request.path[0]], stats['stations'][station]] for station in request.path[1:]]
        if pad_to is not None:
            numbers += [[0.]*10 for _ in range(pad_to-len(numbers))]
            categories += [[0,0] for _ in range(pad_to-len(categories))]
        numeric.append(numbers); categorical.append(categories)
    return torch.tensor(numeric, dtype=torch.float32), torch.tensor(categorical, dtype=torch.long)


class ServiceLSTM(nn.Module):
    """Planned future station tokens -> absolute crowding; no observed residual."""
    def __init__(self, station_count, hidden_size=64, embedding_size=8):
        super().__init__()
        self.embedding = nn.Embedding(station_count + 1, embedding_size, padding_idx=0)
        self.lstm = nn.LSTM(10 + embedding_size * 2, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(), nn.Linear(hidden_size, 10))

    def forward(self, numeric, categorical):
        x = torch.cat((numeric, self.embedding(categorical).flatten(start_dim=2)), dim=-1)
        sequence, _ = self.lstm(x)
        return self.head(sequence)


class ServiceTransformer(nn.Module):
    """Causal planned-station attention preserves short-journey prefix outputs."""
    def __init__(self, station_count, d_model=48, nhead=4, feedforward_size=192,
                 hidden_size=64, embedding_size=8):
        super().__init__()
        self.embedding = nn.Embedding(station_count+1, embedding_size, padding_idx=0)
        self.projection = nn.Linear(10+embedding_size*2, d_model)
        positions=torch.arange(5,dtype=torch.float32)[:,None]
        frequency=torch.exp(torch.arange(0,d_model,2,dtype=torch.float32)*(-math.log(10000)/d_model))
        encoding=torch.zeros(1,5,d_model)
        encoding[0,:,0::2]=torch.sin(positions*frequency)
        encoding[0,:,1::2]=torch.cos(positions*frequency)
        self.register_buffer('position_encoding',encoding)
        layer=nn.TransformerEncoderLayer(d_model,nhead,feedforward_size,dropout=0.,
                                         activation='gelu',batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.Linear(d_model,hidden_size),nn.GELU(),nn.Linear(hidden_size,10))

    def forward(self,numeric,categorical):
        tokens=self.projection(torch.cat((numeric,self.embedding(categorical).flatten(start_dim=2)),dim=-1))
        h=numeric.shape[1]
        causal=torch.ones((h,h),dtype=torch.bool,device=numeric.device).triu(1)
        sequence=self.encoder(tokens+self.position_encoding[:,:h],mask=causal,
                              src_key_padding_mask=categorical[:,:,0].eq(0))
        return self.head(sequence)


def model_from_config(name,stats,config):
    common={'hidden_size':config['hidden_size'],'embedding_size':config['embedding_size']}
    if name=='lstm':
        return ServiceLSTM(len(stats['stations']),**common)
    if name=='transformer':
        return ServiceTransformer(len(stats['stations']),config['d_model'],config['nhead'],config['feedforward_size'],**common)
    raise ValueError('unknown service architecture')


def select_car(trajectory, seconds, policy='journey_mean'):
    """Early-space is a crowding proxy, not an estimate of seat availability."""
    values=np.asarray(trajectory,dtype=np.float64)
    means,peaks=car_scores(values,seconds)
    if policy=='journey_mean':
        return recommend_car(values,seconds)
    if policy!='early_space':
        raise ValueError('알 수 없는 추천 기준입니다.')
    candidates=np.flatnonzero(np.abs(values[0]-values[0].min()) <= 1e-9)
    return int(min(candidates,key=lambda c:(means[c],peaks[c],c)))+1


@torch.inference_mode()
def neural_predict(model, requests, stats):
    model.eval()
    numeric, categorical = encode(requests, stats)
    return (model(numeric, categorical) * stats['scale'] + stats['mean']).clamp_min(0).numpy().astype(np.float64)


def historical_predict(request, stats):
    origin, following = request.path[:2]
    keys = [f'{origin}|{following}|{request.weekday}|{request.seconds // 3600}',
            f'{origin}|{following}|{request.weekday}', f'{origin}|{following}', '*']
    values=[]
    for h in range(len(request.path)-1):
        found=next(k for k in keys if k in stats['historical'] and stats['historical_counts'][k][h] > 0)
        values.append(stats['historical'][found][h])
    return np.asarray(values, dtype=np.float64)


class Service:
    def __init__(self, bundle_dir: Path):
        manifest_path = bundle_dir / 'bundle.json'
        self.manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if self.manifest['task'] != 'service_schedule_only_v1':
            raise ValueError('서비스 입력 조건과 맞지 않는 모델입니다.')
        for name, expected in self.manifest['files'].items():
            if hashlib.sha256((bundle_dir / name).read_bytes()).hexdigest() != expected:
                raise ValueError('서비스 모델 파일의 버전이 일치하지 않습니다.')
        self.stats = json.loads((bundle_dir / 'statistics.json').read_text(encoding='utf-8'))
        self.model = None
        name=self.manifest['selected_model']
        if name in ('lstm','transformer'):
            state = torch.load(bundle_dir / f'service_{name}.pt', map_location='cpu', weights_only=True)
            if state['model_type'] != f'service_schedule_{name}':
                raise ValueError('서비스 입력 조건과 맞는 신경망이 아닙니다.')
            if state['statistics_sha256'] != hashlib.sha256((bundle_dir/'statistics.json').read_bytes()).hexdigest():
                raise ValueError('학습 통계와 체크포인트가 일치하지 않습니다.')
            torch.set_num_threads(state['config']['threads'])
            self.model = model_from_config(name,self.stats,state['config'])
            self.model.load_state_dict(state['state_dict']); self.model.eval()
        elif self.manifest['selected_model'] != 'historical_average':
            raise ValueError('알 수 없는 서비스 모델입니다.')

    def recommend(self, origin, destination, when, policy='journey_mean'):
        request = public_request(origin, destination, when, self.stats)
        if self.model is None:
            prediction = historical_predict(request, self.stats)
        else:
            prediction = neural_predict(self.model, [request], self.stats)[0]
        weights = segment_seconds(request, self.stats)
        means, peaks = car_scores(prediction, weights)
        car = select_car(prediction, weights,policy)
        worst = int(prediction[:, car-1].argmax())
        sorted_means = np.sort(prediction[0] if policy=='early_space' else means)
        return {'recommended_car': car, 'mean_percent': float(means[car-1]), 'peak_percent': float(peaks[car-1]),
                'first_segment_percent':float(prediction[0,car-1]), 'policy':policy,
                'near_tie': bool(sorted_means[1] - sorted_means[0] < 1), 'path': list(request.path),
                'worst_segment': f'{request.path[worst]}→{request.path[worst+1]}',
                'car_means': means.tolist(), 'trajectory': prediction.tolist(), 'segment_seconds': weights.tolist(),
                'model': self.manifest['selected_model'], 'model_version': self.manifest['version'],
                'training_support': validate_support(request, self.stats)}
