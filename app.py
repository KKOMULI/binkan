"""Local Streamlit M8 demo. Run: python -m streamlit run app.py"""
from datetime import datetime
from pathlib import Path
import os
import json
import sys
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from subway_crowding.service.core import PILOT, Service

st.set_page_config(page_title='빈칸 BINKAN · 4호선 탑승 칸 추천', page_icon='🚇', layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp {background:#f8fbff;}
.block-container {max-width:1120px;padding-top:3.5rem;padding-bottom:.5rem;}
[data-testid="stVerticalBlock"] {gap:.55rem;}
[data-testid="stSidebarUserContent"] {padding-top:1rem;padding-bottom:.5rem;}
h1,h2,h3,h4 {letter-spacing:-.04em;padding-top:0;margin-top:0;margin-bottom:.25rem;}
[data-testid="stMetric"] {background:white;border:1px solid #dfe7f1;border-radius:10px;padding:.65rem .8rem;}
[data-testid="stMetricValue"] {font-size:1.8rem;}
[data-testid="stSidebar"] [data-testid="stForm"] {padding:.6rem;}
div.stButton > button[kind="primary"] {border-radius:10px;}
.binkan-brand {display:flex;align-items:center;gap:14px;margin-bottom:.2rem;flex-wrap:wrap;}
.binkan-wordmark {display:flex;align-items:baseline;gap:9px;color:#003c7e;}
.binkan-wordmark strong {font-size:28px;letter-spacing:.08em;line-height:1.2;}
.binkan-wordmark span {font-size:11px;font-weight:700;letter-spacing:.24em;}
.binkan-tagline {font-size:14px;color:#334b63;}
.binkan-train {display:flex;gap:3px;align-items:center;}
.binkan-train i {display:block;position:relative;width:24px;height:17px;border:2px solid #00a5de;border-radius:5px;background:#00a5de;}
.binkan-train i::before {content:"";position:absolute;left:4px;top:4px;width:5px;height:5px;border-radius:1px;background:#f8fbff;box-shadow:7px 0 #f8fbff;}
.binkan-train i.empty {background:transparent;}
.binkan-train i.empty::before {display:none;}
.binkan-slogan {color:#48647b;font-size:12px;margin:0 0 .25rem;}
</style>''', unsafe_allow_html=True)
st.markdown('''<div class="binkan-brand" aria-label="빈칸 BINKAN · 같은 열차, 다른 여유.">
<div class="binkan-train" aria-hidden="true"><i></i><i></i><i></i><i class="empty"></i><i></i></div>
<div class="binkan-wordmark"><strong>빈칸</strong><span>BINKAN</span></div>
<span class="binkan-tagline">같은 열차, 다른 여유.</span></div>
<p class="binkan-slogan">데이터의 빈칸을 채워, 일상의 여백을 만들다.</p>''', unsafe_allow_html=True)


@st.cache_resource
def load_service(path, version):
    if json.loads((Path(path)/'bundle.json').read_text(encoding='utf-8')).get('task')=='service_routed_v1':
        from subway_crowding.service.routing import RoutedService
        return RoutedService(Path(path))
    if json.loads((Path(path)/'bundle.json').read_text(encoding='utf-8')).get('task')=='service_expanded_v1':
        from subway_crowding.service.expanded import ExpandedService
        return ExpandedService(Path(path))
    return Service(Path(path))


route_bundle=ROOT/'outputs/routed_service'
route_enabled=(route_bundle/'bundle.json').exists() and json.loads((route_bundle/'bundle.json').read_text(encoding='utf-8')).get('deploy_approved_by_comparison',False)
default_bundle = next((p for p in [ROOT/'service_bundle',*([route_bundle] if route_enabled else []),ROOT/'outputs/expanded_service',ROOT/'outputs/m8_service_comparison',ROOT/'outputs/m8_service']
                       if (p/'bundle.json').exists()),ROOT/'outputs/m8_service')
bundle = Path(os.environ.get('SUBWAY_SERVICE_BUNDLE', str(default_bundle)))
try:
    service = load_service(str(bundle), (bundle / 'bundle.json').stat().st_mtime_ns)
except (OSError, ValueError, KeyError, RuntimeError) as error:
    st.error('서비스 모델이 아직 준비되지 않았거나 파일이 일치하지 않습니다.')
    st.code('.\\.venv\\Scripts\\python.exe scripts/train_service.py', language='powershell')
    st.stop()

if service.manifest.get('task') in ('service_expanded_v1','service_routed_v1'):
    from subway_crowding.service.web import render
    probability_service=None
    threshold_service=None
    if service.manifest.get('task')=='service_routed_v1':
        family_path=ROOT/'outputs/first34_family_comparison'
        pattern_path=ROOT/'outputs/pattern_sequence'
        pattern_ready=(pattern_path/'bundle.json').exists() and json.loads((pattern_path/'bundle.json').read_text(encoding='utf-8')).get('adopt',False) and not os.environ.get('SUBWAY_THRESHOLD_POLICY_DIR')
        family_ready=(family_path/'bundle.json').exists() and json.loads((family_path/'bundle.json').read_text(encoding='utf-8')).get('adopt',False) and not os.environ.get('SUBWAY_THRESHOLD_POLICY_DIR')
        probability_bundle=next((p for p in [ROOT/'probability_bundle',*([pattern_path] if pattern_ready else []),*([family_path] if family_ready else []),ROOT/'outputs/first34_probability'] if (p/'bundle.json').exists()),None)
        if probability_bundle is not None:
            @st.cache_resource
            def load_probability(path,base_path,version,base_version):
                if json.loads((Path(path)/'bundle.json').read_text(encoding='utf-8')).get('task')=='first34_pattern_v1':
                    from subway_crowding.service.pattern_serving import ServingPatternRecommender
                    return ServingPatternRecommender(Path(path),Path(base_path))
                if json.loads((Path(path)/'bundle.json').read_text(encoding='utf-8')).get('task')=='first34_family_v1':
                    from subway_crowding.service.probability_family import FamilyProbabilityRecommender
                    return FamilyProbabilityRecommender(Path(path),Path(base_path))
                from subway_crowding.service.probability import ProbabilityRecommender
                return ProbabilityRecommender(Path(path),Path(base_path))
            probability_service=load_probability(str(probability_bundle),str(bundle),
                (probability_bundle/'bundle.json').stat().st_mtime_ns,service.manifest['version'])
            threshold_paths=[ROOT/'threshold_policy',ROOT/'outputs/demo_probability_policy',ROOT/'outputs/probability_threshold']
            if os.environ.get('SUBWAY_THRESHOLD_POLICY_DIR'):threshold_paths=[Path(os.environ['SUBWAY_THRESHOLD_POLICY_DIR'])]
            threshold_policy=next((p for p in threshold_paths if (p/'deployment.json').exists()),None)
            if probability_service.manifest.get('task') in ('first34_family_v1','first34_pattern_v1'):
                threshold_service=probability_service
            elif threshold_policy is not None:
                @st.cache_resource
                def load_threshold(path,base_path,policy_path,version,policy_version):
                    from subway_crowding.service.probability_threshold import ThresholdRecommender
                    return ThresholdRecommender(Path(path),Path(base_path),Path(policy_path))
                threshold_service=load_threshold(str(probability_bundle),str(bundle),str(threshold_policy),
                    probability_service.manifest['version'],(threshold_policy/'deployment.json').stat().st_mtime_ns)
    render(service,probability_service,threshold_service)
    st.stop()

now = datetime.now(ZoneInfo('Asia/Seoul'))
if 'result' in st.session_state and st.session_state['result'].get('model_version') != service.manifest['version']:
    st.session_state.pop('result',None)
with st.form('journey'):
    a, b = st.columns(2)
    origin = a.selectbox('출발역', PILOT[:-1], key='origin')
    destination = b.selectbox('도착역', PILOT[1:], index=4, key='destination')
    c, d = st.columns(2)
    day = c.date_input('탑승 예정 날짜', value=now.date(), key='travel_date')
    clock = d.time_input('탑승 예정 시각 (한국 시간)', value=now.time().replace(tzinfo=None, second=0, microsecond=0), key='travel_time')
    preference=st.radio('추천 기준',('전 구간 평균','초반 여유 우선 (실험)'),horizontal=True,key='recommendation_policy',
                        help='초반 여유 우선은 첫 구간 예상 혼잡도가 낮은 칸을 먼저 고릅니다. 빈자리나 착석 확률을 예측하지 않습니다.')
    st.caption('숙대입구 → 삼각지 → 신용산 → 이촌 → 동작 → 총신대입구 방향 · 1~5역 이동')
    submitted = st.form_submit_button('추천 칸 찾기', type='primary', width='stretch')

if submitted:
    try:
        policy='early_space' if preference=='초반 여유 우선 (실험)' else 'journey_mean'
        result = service.recommend(origin, destination, datetime.combine(day, clock),policy)
        st.session_state['result'] = result
        st.session_state['request_label'] = f'{origin} → {destination} · {day:%Y.%m.%d} {clock:%H:%M}'
    except (ValueError, KeyError) as error:
        st.session_state.pop('result', None)
        st.error(str(error))

if 'result' in st.session_state:
    result = st.session_state['result']
    car = result['recommended_car']
    st.divider()
    st.subheader(st.session_state['request_label'])
    c1, c2, c3 = st.columns(3)
    c1.metric('추천 탑승 칸', f'{car}호차')
    c2.metric('전 구간 예상 평균 혼잡도', f"{result['mean_percent']:.1f}%")
    c3.metric('가장 혼잡한 구간의 예상 혼잡도', f"{result['peak_percent']:.1f}%")
    st.caption(f"추천 칸에서 가장 혼잡할 것으로 예상하는 구간: {result['worst_segment']} · 역간 평균 소요 시간으로 가중")
    st.caption(f"첫 구간 예상 혼잡도: {result['first_segment_percent']:.1f}% · 선택 기준: {'초반 여유 우선' if result['policy']=='early_space' else '전 구간 평균'}")
    st.caption(f"일반 혼잡도 34% 참고선 {'이하' if result['first_segment_percent']<=34 else '초과'}입니다. 이 칸별 자료의 착석 기준으로 검증된 값이 아니며 빈자리를 보장하지 않습니다.")
    if result['policy']=='early_space':
        st.info('첫 구간의 예상 혼잡도를 우선했습니다. 이후 평균 혼잡도가 더 높아질 수 있습니다. 첫 구간 값은 역 관측 대리값이며 빈자리·착석을 보장하지 않습니다.')
    if result['near_tie']:
        st.info('선택 기준에서 상위 두 칸의 예상 혼잡도 차이가 1%p 미만입니다. 비슷한 수준으로 해석해 주세요.')
    st.markdown('#### 10개 칸을 한눈에')
    car_data = pd.DataFrame({'호차': [f'{i}호차' for i in range(1,11)],
                             '예상 평균 혼잡도 (%)': result['car_means'],
                             '선택': ['추천' if i == car else '다른 칸' for i in range(1,11)]})
    chart = alt.Chart(car_data).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
        x=alt.X('호차:N', sort=car_data['호차'].tolist(), axis=alt.Axis(labelAngle=0)),
        y=alt.Y('예상 평균 혼잡도 (%):Q', scale=alt.Scale(zero=True)),
        color=alt.Color('선택:N', scale=alt.Scale(domain=['추천','다른 칸'], range=['#007ac2','#c6d9ea']), legend=None),
        tooltip=['호차',alt.Tooltip('예상 평균 혼잡도 (%):Q',format='.1f'),'선택']).properties(height=230)
    st.altair_chart(chart, width='stretch')
    st.markdown('#### 역별 예상 혼잡 변화')
    trajectory = pd.DataFrame(result['trajectory'], index=result['path'][1:], columns=[f'{i}호차' for i in range(1,11)])
    trajectory.index.name = '도착역'
    selected = trajectory[[f'{car}호차']].reset_index()
    line = alt.Chart(selected).mark_line(point=True, color='#007ac2', strokeWidth=3).encode(
        x=alt.X('도착역:N',sort=result['path'][1:],axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f'{car}호차:Q',title='예상 혼잡도 (%)',scale=alt.Scale(zero=True)),
        tooltip=['도착역',alt.Tooltip(f'{car}호차:Q',format='.1f')]).properties(height=220)
    st.altair_chart(line, width='stretch')
    with st.expander('모든 칸의 역별 예상값 보기'):
        st.dataframe(trajectory.round(1), width='stretch')
    st.caption('호차는 원본 자료의 번호입니다. 플랫폼의 진행 방향·계단 위치는 별도 확인해 주세요. 관측값의 역간 대응은 확정되지 않아 혼잡 노출의 대리 지표로 제공합니다.')
else:
    st.caption('출발·도착역과 시각을 입력한 뒤 추천 버튼을 눌러 주세요. 관측이 희박한 요일·시간대는 추천을 제공하지 않습니다.')

with st.expander('모델과 검증 범위'):
    model_name = {'lstm':'서비스용 LSTM','transformer':'서비스용 Transformer','historical_average':'서비스용 Historical Average'}[service.manifest['selected_model']]
    metrics = service.manifest['test_demo']
    st.write(f"사용 모델: **{model_name}** · 모델 버전: `{service.manifest['version']}`")
    st.write('현재 열차의 실제 혼잡도는 입력하지 않습니다. 2026년 6~7월 이력의 요일·시각·역 순서로 예상하며, 서비스용 검증 데이터의 추천 Regret로 모델을 선택했습니다.')
    st.write(f"7/22~7/31 과거 지원 여정 평가: MAE {metrics['mae']:.2f}%p · Regret {metrics['mean_regret']:.2f}%p · 최적 칸 선택 비율 {metrics['top1']:.1%}")
    st.caption('최적 칸 선택 비율은 실제 평균 혼잡도가 가장 낮았던 칸을 정확히 고른 비율입니다. 위 수치는 전 구간 평균 기준이며 초반 여유 우선 기준의 성능을 뜻하지 않습니다.')
    st.write('일반 혼잡도에서 34%는 승객 수와 좌석 수가 같은 수준으로 설명되지만, 이 칸별 자료에는 빈자리·차량별 좌석 배치가 없어 착석 여부를 판단할 수 없습니다.')
    st.markdown('[일반 혼잡도 정의](https://www.data.go.kr/data/15071311/fileData.do) · [현재 칸별 자료 설명](https://www.data.go.kr/data/15167486/fileData.do)')
    st.caption('표본은 같은 운행의 여러 여정 길이와 중첩 관측을 포함합니다. 실시간 서비스 정확도·12월 운행 정확도·실제 승객 편익을 검증한 결과가 아닙니다. 0% 관측의 의미도 미확정입니다.')
