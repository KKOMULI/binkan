"""Journey-first Streamlit presentation for the non-realtime service."""
from datetime import datetime,time,timedelta
from zoneinfo import ZoneInfo
from pathlib import Path
import json

import altair as alt
import pandas as pd
import streamlit as st
from subway_crowding.service.demo_comparison import BEST_LABEL,MEAN_OPTIONS,MODEL_NAMES,POLICY_VERSION,recommend_mean,recommend_best


EXAMPLES=(
    ('example_quiet','초반 여유 살펴보기','숙대입구','총신대입구',14),
    ('example_morning','출근길 대안 살펴보기','한성대입구','혜화',8),
    ('example_evening','퇴근길 대안 살펴보기','동대문','혜화',18),
)
PROBABILITY_LABEL=BEST_LABEL
RESULT_KEYS=('result','probability_result','result_forecast','completed_request','inspected_car')


def probability_label(value):
    if 0<value<.001:return '<0.1%'
    if .999<value<1:return '>99.9%'
    return f'{value:.1%}'


def clear_result():
    for key in RESULT_KEYS:st.session_state.pop(key,None)


def request_policy_change():
    st.session_state['policy_change_requested']=True


def criteria(cutoff,compact=False):
    with st.expander('34%와 50%, 무엇이 다른가요?' if cutoff==.5 else '혼잡도와 예측 확률, 무엇이 다른가요?'):
        left,right=(st.container(),st.container())if compact else st.columns(2)
        left.markdown('**혼잡도 34% · 쾌적함의 참고선**\n\n첫 구간의 실제 혼잡도가 이 값 이하인지를 예측합니다. 좌석 유무를 판정하는 기준으로 검증된 값은 아닙니다.')
        right.markdown(f'**확률 {cutoff:.0%} · 추천 방식의 전환 기준**\n\n10칸 중 가장 높은 예측 확률이 {cutoff:.0%} 이상이면 확률이 가장 높은 칸을 추천합니다. 모두 미만이면 Transformer의 이동 중 평균 혼잡도가 가장 낮은 칸을 추천합니다.')
        st.caption(f'예를 들어 예측 확률 70%는 “첫 구간 혼잡도가 34% 이하일 것으로 예측한 확률”입니다. 혼잡도가 70%라는 뜻이 아닙니다. {cutoff:.0%}는 좌석 확보 보장 기준도 아닙니다.')


def train_view(forecast,car,probabilities=None):
    """Native keyboard-accessible car buttons; inspection never changes recommendation."""
    st.caption(('칸별 첫 구간 34% 이하 확률'if probabilities is not None else'칸별 이동 평균 혼잡도')+' · ★ 추천 · 클릭하여 비교')
    st.markdown('''<style>
    .st-key-train_cars [data-testid="stHorizontalBlock"] {flex-wrap:nowrap;overflow-x:auto;padding:4px 2px 10px;gap:6px;}
    .st-key-train_cars [data-testid="stColumn"] {min-width:68px;flex:1 0 68px;}
    .st-key-train_cars button {position:relative;min-height:78px;width:100%;padding:20px 4px 10px;border-radius:10px 10px 5px 5px;overflow:visible;}
    .st-key-train_cars button::before {content:"";position:absolute;top:9px;left:25%;width:50%;height:8px;border-radius:2px;background:linear-gradient(to right,#b9cddd 0 27%,transparent 27% 36%,#b9cddd 36% 63%,transparent 63% 72%,#b9cddd 72% 100%);}
    .st-key-train_cars button::after {content:"";position:absolute;bottom:-6px;left:20%;width:60%;height:10px;background:radial-gradient(circle at 15% 50%,#334155 0 4px,transparent 4.5px),radial-gradient(circle at 85% 50%,#334155 0 4px,transparent 4.5px);}
    .st-key-train_cars button p {font-size:14px;white-space:normal;}
    .st-key-train_cars button strong {display:block;font-size:14px;margin-bottom:3px;}
    </style>''',unsafe_allow_html=True)
    with st.container(key='train_cars'):
        for i,column in enumerate(st.columns(10,gap='small'),1):
            value=probability_label(probabilities[i-1]) if probabilities is not None else f"{forecast['car_means'][i-1]:.1f}%"
            if column.button(f"**{'★ ' if i==car else ''}{i}호차** {value}",key=f'inspect_car_{i}',
                             type='primary' if i==car else 'secondary',width='stretch',
                             help=f'{i}호차 상세 보기'+(' · 추천 칸' if i==car else '')):
                st.session_state['inspected_car']=i
    inspected=st.session_state.get('inspected_car',car)
    with st.container(key='inspected_car_detail'):
        probability=f' · 첫34 확률 {probability_label(probabilities[inspected-1])}'if probabilities is not None else''
        st.caption(f"{inspected}호차{' ★'if inspected==car else''}{probability} · 첫 구간 {forecast['first_segment_cars'][inspected-1]:.1f}% · 이동 평균 {forecast['car_means'][inspected-1]:.1f}%")
    with st.expander('칸별 예상 혼잡도와 이동 중 변화 보기'):
        frame=pd.DataFrame({'호차':[f'{i}호차'for i in range(1,11)],'첫 구간 예상 혼잡도 (%)':forecast['first_segment_cars'],
                            '이동 중 예상 평균 혼잡도 (%)':forecast['car_means']})
        if probabilities is not None:frame.insert(1,'첫 구간 34% 이하일 확률 (%)',[p*100 for p in probabilities])
        st.dataframe(frame.round(1),hide_index=True,width='stretch')
        cars=list(dict.fromkeys([car,inspected]));points=[]
        for index,station in enumerate(forecast['path'][1:]):
            for c in cars:points.append({'도착역':station,'예상 혼잡도 (%)':forecast['trajectory'][index][c-1],'호차':f'{c}호차'})
        chart=alt.Chart(pd.DataFrame(points)).mark_line(point=True).encode(
            x=alt.X('도착역:N',sort=forecast['path'][1:],axis=alt.Axis(labelAngle=0)),
            y=alt.Y('예상 혼잡도 (%):Q',scale=alt.Scale(zero=True)),color='호차:N',
            tooltip=['도착역','호차',alt.Tooltip('예상 혼잡도 (%):Q',format='.1f')])
        reference=alt.Chart(pd.DataFrame({'참고선':[34]})).mark_rule(strokeDash=[4,4],color='#8b98a8').encode(y='참고선:Q')
        st.altair_chart((chart+reference).properties(height=240),width='stretch')
        st.caption('점선은 혼잡도 34% 참고선입니다. 이후 구간에서 더 혼잡해질 수 있습니다. 역별 관측값으로 역간 혼잡을 대신 나타내며, 평균은 역간 예상 소요 시간으로 가중합니다.')
        st.caption('칸 번호는 원본 자료 기준이며 플랫폼 진행 방향·계단 위치를 나타내지 않습니다.')


def research_details(service,predictor):
    with st.expander('예측 방식과 연구 지표 · 상세 설명'):
        if predictor is not None:
            family=predictor.manifest.get('selected_family','mlp').upper();method=predictor.manifest['calibrator']['method']
            st.markdown(f'**현재 기본 확률 모델: {family}** · LSTM 3개를 각각 학습한 뒤 예측 확률을 평균'if family=='LSTM'else f'**현재 기본 확률 모델: {family}** · 모델 3개의 예측 확률을 평균')
            st.caption('같은 구조·데이터로 난수 시작값(시드42·43·44)을 달리해 세 번 학습했습니다. 초기 가중치와 학습 순서의 차이로 달라지는 예측을 평균해 한 번의 학습 결과에 덜 의존하게 합니다.')
            with st.container(border=True):
                st.markdown('**민지의 빈칸 추천**')
                st.markdown('1. **초반 여유 우선** · LSTM이 예측한 첫 구간 혼잡도 34% 이하 확률이 가장 높은 칸을 추천합니다.\n2. **모두 50% 미만이면** · Transformer의 이동 중 예상 평균 혼잡도가 가장 낮은 칸을 추천합니다.')
                st.caption('혼잡도와 그래프는 Transformer 예측입니다. 확률이 같으면 예상 평균 혼잡도 → 최대 혼잡도 → 호차 번호 순으로 고릅니다.')
            st.caption('Transformer는 서비스 검증 MAE·RMSE에서 우세했고 테스트 수치는 LSTM과 근접했습니다. 테스트에서는 LSTM이 소폭 낮았으며 통계적 동등성을 입증한 것은 아닙니다. 검증 결과와 역할 구분을 고려한 명시적 운영 선택입니다.')
            st.caption(f"확률 보정: {'추가 보정 없이 원확률 유지' if method=='identity' else method} · 모델 버전: {predictor.manifest['version']}")
            if predictor.manifest.get('input_type')=='historical_pattern_sequence':st.write('입력에는 과거 날짜의 혼잡 패턴 5개 토큰도 포함합니다. 당일 열차의 실제 관측은 아닙니다.')
            root=Path(__file__).resolve().parents[3]
            policy_path=next((p for p in (root/'forecast_policy/deployment.json',root/'outputs/demo_forecast_policy/deployment.json')if p.exists()),None)
            deployed=json.loads(policy_path.read_text(encoding='utf-8'))if policy_path is not None else{}
            if deployed.get('version')==POLICY_VERSION and'recommendation_test'in deployed:
                summary=deployed['recommendation_test'];rows=[]
                for key,label in [('simplified','민지의 빈칸 추천'),('previous_conditional','이전 조건별 대안 (연구 비교)'),('transformer_mean','Transformer 평균 최소')]:
                    m=summary[key];rows.append({'추천 방식':label,'실제 첫34 달성률 (%)':m['first_success']*100,'Regret (%p)':m['mean_regret'],'최적 칸 선택 (%)':m['top1']*100})
                st.markdown('**과거 여정 평가 · 7월 22일–31일**')
                st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch',column_config={name:st.column_config.NumberColumn(format='%.2f')for name in ('실제 첫34 달성률 (%)','Regret (%p)','최적 칸 선택 (%)')})
                st.caption('실제 첫34 달성률은 추천 칸의 관측 혼잡도가 첫 구간에서 34% 이하였던 비율입니다. Regret는 실제 이동 평균 혼잡도의 최적 칸 대비 차이이며 낮을수록 좋습니다. 최적 칸 선택은 실제 이동 평균이 가장 낮은 칸을 고른 비율입니다.')
        st.markdown('**대안 추천과 지원 범위**')
        st.write('평균 혼잡도만 비교하고 싶다면 사이드바에서 LSTM·Transformer·Historical Average를 선택할 수 있습니다.')
        st.markdown('- **학습 자료:** 2026년 6월–7월 일부 4호선 차량의 과거 관측\n- **지원 여정:** 관측이 충분한 양방향 1–5역 이동\n- **예측 조건:** 현재 열차의 실시간 관측 없이 과거 패턴으로 예측')
        st.caption('4호선 전 구간·전 시간대 지원이나 실제 빈자리·착석을 보장하지 않습니다.')
        if predictor is None:
            m=service.manifest['test_all'];st.write(f"기존 모델 과거 평가: Regret {m['mean_regret']:.2f}%p · 최적 칸 선택 {m['top1']:.1%} · 실제 첫 구간 34% 이하 {m['first_success']:.1%}")
        st.caption('같은 운행의 여러 여정 길이와 중첩 관측을 포함하며, 이미 반복 분석한 7월 자료입니다. 새로운 기간·실시간 성능·12월 정확도·착석 성공률을 검증한 결과가 아닙니다.')
        st.markdown('[일반 혼잡도 정의](https://www.data.go.kr/data/15071311/fileData.do) · [현재 칸별 자료 설명](https://www.data.go.kr/data/15167486/fileData.do)')


def journey_settings(service,default_predictor,threshold_default,cutoff,now):
    """Keep example callbacks before widgets so one-click journeys remain safe."""
    example_selected=False
    with st.sidebar:
        st.subheader('여정 설정')
        with st.expander('대표 여정으로 먼저 살펴보기'):
            example_day=now.date()+timedelta(days=(2-now.weekday())%7)
            for key,label,origin,destination,hour in EXAMPLES:
                if st.button(label,key=key,width='stretch',help=f'{example_day:%Y-%m-%d} 수요일 {hour:02d}:00 · {origin} → {destination}'):
                    clear_result();st.session_state.update(origin=origin,destination=destination,travel_time=time(hour),travel_date=example_day)
                    if threshold_default:st.session_state['recommendation_policy']=PROBABILITY_LABEL
                    example_selected=True
                st.caption(f'{origin} → {destination} · 수요일 {hour:02d}:00')
        origins=service.origins()
        if st.session_state.get('origin')not in origins:st.session_state['origin']='한성대입구'if'한성대입구'in origins else origins[0]
        origin=st.selectbox('출발역',origins,key='origin');destinations=service.destinations(origin)
        if st.session_state.get('destination')not in destinations:st.session_state['destination']='혜화'if'혜화'in destinations else destinations[0]
        destination=st.selectbox('도착역',destinations,key='destination')
        day=st.date_input('날짜',value=None if'travel_date'in st.session_state else now.date(),key='travel_date')
        clock=st.time_input('시각 (한국)',value=None if'travel_time'in st.session_state else now.time().replace(tzinfo=None,second=0,microsecond=0),key='travel_time')
        with st.expander('추천 방식 비교 · 고급 설정'):
            options=([PROBABILITY_LABEL]if default_predictor is not None else[])+list(MEAN_OPTIONS)
            if st.session_state.get('recommendation_policy')not in options:st.session_state['recommendation_policy']=PROBABILITY_LABEL if threshold_default else options[0]
            preference=st.radio('추천 기준',options,index=None,key='recommendation_policy',on_change=request_policy_change)
            st.caption('즉시 적용됩니다. 민지의 빈칸 추천: 첫34 확률 최대 → 모두50% 미만이면Transformer 평균 최소.')
        submitted=st.button('추천 칸 찾기',key='submit_journey',type='primary',width='stretch')
        criteria(cutoff,compact=True)
        with st.expander('빈칸 BINKAN 소개'):
            st.markdown('**같은 열차, 다른 여유.**')
            st.caption('AI 기반 지하철 혼잡도 예측 및 탑승 칸 추천 서비스')
            st.markdown('**01. 비어 있는 칸**\n\n같은 열차에서도 상대적으로 덜 붐비는 칸을 찾아 더 여유로운 이동을 돕습니다.')
            st.markdown('**02. 미래의 빈칸을 채우다**\n\nLSTM과 Transformer로 과거 혼잡 패턴을 학습해, 아직 알 수 없는 미래의 혼잡도를 예측합니다. 현재 데모는 실시간 관측 없이 과거 자료를 사용합니다.')
            st.markdown('**03. 일상 속 여백**\n\n반복되는 출퇴근과 바쁜 도시 생활 속에서 조금 더 여유로운 이동 경험을 제안합니다.')
            st.markdown('**데이터의 빈칸을 채워, 일상의 여백을 만들다.**')
    changed=st.session_state.pop('policy_change_requested',False)
    return origin,destination,day,clock,preference,submitted or example_selected or changed


def render(service,probability_service=None,threshold_service=None):
    threshold_default=threshold_service is not None and threshold_service.deployment['adopt']
    default_predictor=threshold_service if threshold_default else probability_service
    cutoff=default_predictor.manifest['config']['probability_threshold'] if default_predictor is not None else .5
    if st.session_state.get('presentation_version')!='journey_v10_simple':
        clear_result();st.session_state['presentation_version']='journey_v10_simple'
    if threshold_default and st.session_state.get('threshold_default_version')!=threshold_service.manifest['version']:
        st.session_state['recommendation_policy']=PROBABILITY_LABEL
        st.session_state['threshold_default_version']=threshold_service.manifest['version'];clear_result()
    if 'result'in st.session_state and st.session_state['result']['model_version']!=service.manifest['version']:clear_result()
    versions=[s.manifest['version']+'-'+POLICY_VERSION for s in (probability_service,threshold_service)if s is not None]
    if 'probability_result'in st.session_state and st.session_state['probability_result']['model_version']not in versions:clear_result()
    now=datetime.now(ZoneInfo('Asia/Seoul'))
    origin,destination,day,clock,preference,submitted=journey_settings(service,default_predictor,threshold_default,cutoff,now)
    if submitted:
        try:
            if day is None or clock is None:raise ValueError('탑승 예정 날짜와 시각을 모두 입력해 주세요.')
            when=datetime.combine(day,clock)
            with st.spinner('과거 패턴으로 여정을 살펴보고 있어요…'):
                if preference==PROBABILITY_LABEL:
                    predictor=default_predictor
                    result,forecast=recommend_best(predictor,origin,destination,when)
                    clear_result();st.session_state['probability_result']=result;st.session_state['result_forecast']=forecast
                else:
                    model=MEAN_OPTIONS[preference]
                    result=recommend_mean(service,model,origin,destination,when)
                    clear_result();st.session_state['result']=result;st.session_state['result_forecast']=result
            st.session_state['inspected_car']=result['recommended_car']
            st.session_state['completed_request']={'origin':origin,'destination':destination,'when':when.isoformat(),'policy':preference}
            st.session_state['request_label']=f'{origin} → {destination} · {day:%Y.%m.%d} {clock:%H:%M}'
        except(ValueError,KeyError)as error:clear_result();st.error(str(error))
    if'probability_result'in st.session_state:
        result=st.session_state['probability_result'];car=result['recommended_car'];cutoff=result['probability_threshold']
        st.markdown('**'+st.session_state['request_label']+'**')
        model_name=MODEL_NAMES[result['crowding_prediction_model']]
        if result['probability_fallback']:
            st.caption(f'Transformer 평균 최소 · 혼잡도: {model_name}',help=f'모든 칸의 첫34 확률이 {cutoff:.0%} 미만이어서 이동 평균 혼잡도가 가장 낮은 칸을 고릅니다. 실제 여유 있는 칸이 전혀 없다는 뜻은 아닙니다.')
        else:st.caption(f'첫34 확률: LSTM · 경로 혼잡도: {model_name}')
        a,b,c=st.columns(3);a.metric('혼잡을 고려한 대안'if result['probability_fallback']else'초반 여유 우선 추천',f'{car}호차')
        b.metric('첫 구간 34% 이하일 확률',probability_label(result['first34_probability']));c.metric('이동 중 예상 평균 혼잡도',f"{result['mean_percent']:.1f}%")
        train_view(st.session_state['result_forecast'],car,result['car_probabilities'])
    elif'result'in st.session_state:
        result=st.session_state['result'];car=result['recommended_car']
        st.markdown('**'+st.session_state['request_label']+'**')
        model=result['comparison_model'];name=MODEL_NAMES[model]
        st.caption(f'이동 평균 최소 · 추천·혼잡도: {name}')
        a,b,c=st.columns(3);a.metric('추천 탑승 칸',f'{car}호차');b.metric('첫 구간 예상 혼잡도',f"{result['first_segment_percent']:.1f}%");c.metric('이동 중 예상 평균 혼잡도',f"{result['mean_percent']:.1f}%")
        train_view(result,car)
        with st.expander('이 여정의 추천 방식과 관측 범위'):
            st.write(f'혼잡도 예측: {name} · 추천 기준: 역간 시간 가중 평균 최소')
            st.write(f"경로: {' → '.join(result['path'])}")
            st.caption(f"같은 여정·요일·시간대 학습 관측 {result['training_support']['samples']}개 / {result['training_support']['dates']}일")
    else:st.info('사이드바에서 여정을 선택해 주세요.')
    research_details(service,default_predictor)
    st.caption('과거 패턴 예측 · 실시간·착석 보장 아님')
