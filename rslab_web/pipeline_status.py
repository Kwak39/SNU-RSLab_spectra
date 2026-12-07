"""Read-only progress summaries for the input and model-specific pipelines."""
from __future__ import annotations

import hashlib
from html import escape
from pathlib import Path

from . import blank_gate_core as gate

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
TABS = {'입력파일 · 전처리': None, 'SVM': 'svm', 'k-NN': 'knn', 'Sparse NNLS': 'nnls'}
NAMES = {'svm': 'SVM', 'knn': 'k-NN', 'nnls': 'Sparse NNLS'}


def _card(key, title, status, tone='pending', detail=''):
    return dict(key=key, title=title, status=status, tone=tone, detail=detail, current=False)


def _params_enabled(result):
    params = (result or {}).get('params')
    return bool(params.get('enabled', True) if isinstance(params, dict) else getattr(params, 'enabled', True))


def _live_gate(session):
    state = getattr(session, 'blank_gate', {}) or {}
    if not state.get('enabled'):
        return _card('blank', 'Blank-gate', '건너뜀 · OFF', 'skipped', '선택 단계 · 계속 진행할 수 있습니다')
    result = state.get('result')
    if not result:
        return _card('blank', 'Blank-gate', '검사 전', detail='사용 ON · 아직 후보 검사를 실행하지 않았습니다')
    if result.get('signature') != state.get('scan_key'):
        return _card('blank', 'Blank-gate', '재검사 필요', 'stale', '조건 또는 reference가 변경되었습니다')
    candidates = {(r['fi'], r['pi']) for r in result.get('records', []) if r.get('candidate')}
    confirmed = set(state.get('confirmed', ())) - set(state.get('kept', ()))
    reviewed = set(state.get('confirmed', ())) | set(state.get('kept', ()))
    pending = len(candidates-reviewed)
    if pending:
        return _card('blank', 'Blank-gate', '후보 검토 중', 'active',
            f'미검토 후보 {pending:,} · 확정 blank {len(confirmed):,}')
    return _card('blank', 'Blank-gate', '검토 완료' if candidates else '검사 완료', 'done',
        f'후보 {len(candidates):,} · 확정 blank {len(confirmed):,}')


def _frozen_gate(info, blocked=False):
    if not info:
        return _card('blank', 'Blank-gate', '기록 없음', 'unknown', 'ML 전달 데이터에 검사 이력이 없습니다')
    if not info.get('enabled'):
        return _card('blank', 'Blank-gate', '건너뜀 · OFF', 'skipped', 'ML 전달 당시 OFF · 분석 진행 가능')
    if not info.get('screened'):
        return _card('blank', 'Blank-gate', '검사 이력 없음', 'unknown', 'ON 설정만으로 검사 완료가 되지는 않습니다')
    policy = '확정 blank 제외' if info.get('policy') == 'exclude_confirmed' else 'blank 포함'
    card = _card('blank', 'Blank-gate', '검사 이력 있음', 'done',
        f'전달 시 확정 {info.get("confirmed_count", 0):,} · {policy}')
    if blocked:
        card.update(status='ML 전달 갱신 필요', tone='stale', detail='검토/포함 범위가 변경되어 현재 전달 데이터와 다릅니다')
    return card


def _count_data(packet):
    data = (packet or {}).get('data')
    return len(data.X) if hasattr(data, 'X') else len(data) if data is not None else 0


def _fallback_context(state, tool, pool):
    """Old sessions remain readable; no arrays are hashed or copied."""
    mode = state.get(tool+'_input_mode', '전처리 데이터' if pool is not None else 'CSV 직접 입력')
    train = state.get(tool+('_refs_parsed' if tool == 'nnls' else '_train_parsed')) or {}
    test = state.get(tool+'_test_parsed') or {}
    return dict(input_mode=mode, pool_signature=getattr(pool, 'signature', None) if mode == '전처리 데이터' else None,
        train_signature=train.get('signature'), test_signature=test.get('signature'),
        train_count=_count_data(train), test_count=_count_data(test), train_labels={}, config={}, blocked=False)


def _same_prediction(snapshot, context):
    if not snapshot:
        return False
    keys = ('input_mode', 'pool_signature', 'assignment_revision', 'train_signature',
            'test_signature', 'train_labels', 'config')
    return all(snapshot.get(key) == context.get(key) for key in keys)


def _model_card(state, tool, context, train_ready):
    if tool == 'nnls':
        return _card('model', 'Reference model', 'REFERENCE 준비' if train_ready else 'REFERENCE 대기',
            'done' if train_ready else 'pending', '기준 스펙트럼 구성 · classifier 학습 단계 없음')
    bundle = state.get(tool+'_bundle')
    if not bundle:
        return _card('model', 'Model · '+NAMES[tool], '학습 대기', detail='TRAIN 배정 후 모델을 학습하세요')
    meta = bundle.get('metadata', {})
    stale = context.get('blocked', False)
    if context.get('train_signature') != meta.get('input_signature'):
        stale = True
    if context.get('train_labels') != meta.get('training_labels', {}):
        stale = True
    if context.get('config') != meta.get('config', {}):
        stale = True
    return _card('model', 'Model · '+NAMES[tool], '재학습 필요' if stale else '학습 완료',
        'stale' if stale else 'done', 'TRAIN 또는 학습 설정이 변경되었습니다' if stale else
        f'실제 학습 {meta.get("train_used", meta.get("train_total", 0)):,} spectra')


def _result_cards(state, tool, context, model):
    result = state.get(tool+'_result')
    n = context.get('test_count', 0)
    if not result:
        return [_card('test', 'TEST · fitting' if tool == 'nnls' else 'TEST · prediction',
                '실행 대기' if n else 'TEST 대기', detail=f'TEST {n:,} spectra'),
            _card('review', 'Result review', '결과 대기', detail='예측/피팅 후 스펙트럼을 확인하세요')]
    stale = context.get('blocked', False) or model['tone'] == 'stale'
    snapshot = result.get('pipeline_snapshot')
    fresh = _same_prediction(snapshot, context)
    if tool != 'nnls':
        bundle_meta = (state.get(tool+'_bundle') or {}).get('metadata', {})
        result_meta = result.get('model_metadata', {})
        fresh = fresh and result_meta.get('created') == bundle_meta.get('created')
    if stale or (snapshot and not fresh):
        return [_card('test', 'TEST · fitting' if tool == 'nnls' else 'TEST · prediction',
                     '다시 실행 필요', 'stale', '현재 입력·배정·모델·조건이 기존 결과와 다릅니다'),
                _card('review', 'Result review', '이전 결과', 'stale', '현재 조건으로 실행한 뒤 검토하세요')]
    if not snapshot:
        return [_card('test', 'TEST · fitting' if tool == 'nnls' else 'TEST · prediction',
                     '기존 결과 있음', 'unknown', '현재 입력과의 일치 이력을 확인할 수 없습니다'),
                _card('review', 'Result review', '입력 확인 필요', 'unknown', '다시 실행하면 현재 진행 상태가 기록됩니다')]
    test = _card('test', 'TEST · fitting' if tool == 'nnls' else 'TEST · prediction', '실행 완료', 'done',
        f'TEST {n:,} spectra · 결과 생성')
    if tool == 'svm':
        config = dict(enabled=state.get('svm_review_enabled', True),
            probability=state.get('svm_review_probability', .8), gap=state.get('svm_review_gap', .15),
            use_pearson=state.get('svm_review_use_pearson', False), pearson=state.get('svm_review_pearson', .8))
        # The result renderer has already summarized current decisions this run.
        # Reuse counts without rescoring or allocating all spectrum rows again.
        summary = result.get('_pipeline_review_summary', {})
        if summary.get('config') != config or summary.get('revision') != result.get('review_revision', 0):
            return [test, _card('review', 'Result review', '검토 화면 확인', 'active', 'SVM 결과에서 보류 기준과 스펙트럼을 확인하세요')]
        held, confirmed = summary['held'], summary['confirmed']
        if not config['enabled']:
            review = _card('review', 'Result review', '보류 검사 OFF', 'skipped', '원래 SVM 예측 사용 · 검토는 선택 사항')
        else:
            review = _card('review', 'Result review', '보류 있음' if held else '보류 없음',
                'active' if held else 'done', f'보류 {held:,} · 실험자 확정 {confirmed:,} · 자동 통과와 구별')
        return [test, review]
    detail = '재구성과 잔차를 직접 확인하세요' if tool == 'nnls' else '예측 결과를 직접 확인하세요'
    return [test, _card('review', 'Result review', '결과 확인 가능', 'active', detail)]


def describe(state, tool=None, active_tab=None):
    """Summarize only evidence attached to the selected route, without mutation."""
    if active_tab in TABS:
        tool = TABS[active_tab]
    session, pool = state.get('session'), state.get('ml_pool')
    if tool not in NAMES:
        store = state.get('pre_store')
        items = getattr(session, 'items', ()) if session is not None else ()
        count = len(getattr(store, 'entries', {})) if store is not None else len(items)
        processing = []
        baseline = getattr(session, 'asls_result', None)
        if baseline and _params_enabled(baseline): processing.append('Baseline')
        for attr, label in [('smoothing_result', 'SG'), ('blape_result', 'BLaPE'), ('final_result', 'Final')]:
            if getattr(session, attr, None): processing.append(label)
        cards = [_card('input', 'Input spectra', '불러옴' if count else '파일 대기',
                       'done' if count else 'pending', f'{count:,} files'),
            _card('processing', 'Signal processing', '처리 완료' if baseline else '전처리 대기',
                  'done' if baseline else 'pending', ' · '.join(
                      name + (' ✓' if name in processing else ' —')
                      for name in ('Baseline', 'SG', 'BLaPE', 'Final')) if baseline else
                  ('Raw 유지 · 처리 단계 OFF' if baseline else '실행된 처리 단계가 표시됩니다')),
            _live_gate(session),
            _card('dataset', 'ML dataset', '전달 데이터 있음' if pool is not None else 'ML 전달 대기',
                  'done' if pool is not None else 'pending', f'{len(pool.data.X):,} spectra' if pool is not None else
                  '원하는 처리 단계에서 ML로 보내기'),
            _card('model', 'Model', '모델 탭에서 진행', detail='SVM · k-NN · Sparse NNLS'),
            _card('test', 'TEST', '모델 탭에서 진행', detail='학습 또는 reference 구성 후 실행'),
            _card('review', 'Result review', '결과 대기', detail='예측·피팅 결과 확인')]
        scope, route = '입력파일 · 전처리', '현재 입력 세션'
    else:
        context = state.get(tool+'_pipeline_context') or _fallback_context(state, tool, pool)
        pooled = context.get('input_mode') == '전처리 데이터'
        provenance = getattr(pool, 'provenance', {}) if pooled and pool is not None else {}
        lineage = provenance.get('processing_steps', ())
        stage_names = {'Raw':'Raw','AsLS':'Baseline','Smoothing':'SG','BLaPE':'BLaPE','Final':'Final','Range':'Range'}
        stages = [stage_names.get(stage, str(stage)) for stage in lineage if stage != 'Raw']
        total = len(pool.data.X) if pooled and pool is not None else context.get('train_count',0)+context.get('test_count',0)
        cards = [_card('input', 'Input spectra', 'ML 입력 준비' if total else '입력 대기',
            'done' if total else 'pending', f'{total:,} spectra · '+('전처리 공용 풀' if pooled else 'CSV 직접 입력'))]
        if pooled:
            cards.extend([_card('processing','Signal processing','전달 단계 확인' if stages else '미적용 · Raw 전달' if provenance else '기록 없음',
                'done' if stages else 'skipped' if provenance else 'unknown', ' · '.join(
                    name + (' ✓' if name in stages else ' —')
                    for name in ('Baseline', 'SG', 'BLaPE', 'Final')) if stages else ('Raw 전달 · 처리 단계 미적용' if provenance else '전처리 이력이 없습니다')),
                _frozen_gate(provenance.get('blank_gate'), context.get('blocked',False))])
        else:
            cards.extend([_card('processing','Signal processing','이력 미확인','unknown','CSV 파일의 전처리 이력은 자동 확인하지 않습니다'),
                _card('blank','Blank-gate','검토 이력 없음','unknown','직접 입력 CSV · 현재 세션 gate 이력과 별개')])
        train_n, test_n = context.get('train_count',0), context.get('test_count',0)
        labels = list(context.get('train_labels',{}).values())
        missing = sum(not str(label).strip() for label in labels)
        train_ready = bool(train_n) and (tool == 'nnls' or (len(labels) == train_n and not missing))
        if tool == 'nnls' and 'selected' in context.get('config', {}):
            train_ready = train_ready and bool(context['config']['selected'])
        ready = train_ready and bool(test_n)
        cards.append(_card('dataset','REFERENCE / TEST' if tool=='nnls' else 'TRAIN / TEST',
            'ML 전달 갱신 필요' if context.get('blocked') else '배정 완료' if ready else '배정 중' if total else '배정 대기',
            'stale' if context.get('blocked') else 'done' if ready else 'active' if total else 'pending',
            f'{"REF" if tool=="nnls" else "TRAIN"} {train_n:,} · TEST {test_n:,}'+(f' · Label 누락 {missing:,}' if missing and tool!='nnls' else '')))
        model = _model_card(state,tool,context,train_ready)
        cards.append(model)
        cards.extend(_result_cards(state,tool,context,model))
        scope, route = NAMES[tool], 'ML 전달 데이터 기준' if pooled else 'CSV 직접 입력 기준'
    # Optional skipped/unknown preprocessing does not stop a usable CSV route.
    choices = cards[3:] if tool in NAMES else cards
    current = next((card for card in choices if card['tone'] == 'stale'), None)
    if current is None:
        current = next((card for card in choices if card['tone'] in ('active','pending')), cards[-1])
    current['current'] = True
    return dict(tool=tool, scope=scope, route=route, cards=cards, current=current['key'],
                next_action=current['detail'])


def pipeline_html(description):
    """Return a compact theme-aware sidebar timeline with escaped content."""
    icons = {'done':'✓','pending':'·','active':'●','skipped':'−','unknown':'?','stale':'!'}
    parts = []
    for number, card in enumerate(description['cards'],1):
        tone = card['tone'] if card['tone'] in icons else 'pending'
        current = ' current' if card.get('current') else ''
        parts.append(f'<div class="pipeline-step {tone}{current}"><div class="pipeline-dot" aria-hidden="true">{icons[tone]}</div>'
            f'<div class="pipeline-copy"><div class="pipeline-line"><span class="pipeline-title">{escape(card["title"])}</span>'
            f'<span class="pipeline-index">{number:02}</span></div><div class="pipeline-status">{escape(card["status"])}</div>'
            f'<div class="pipeline-detail">{escape(card["detail"])}</div></div></div>')
    return '''<style>
.rslab-pipeline{font-family:inherit;color:inherit;margin:.25rem 0 1rem}
.rslab-pipeline .pipeline-eyebrow{font-size:.66rem;letter-spacing:.16em;font-weight:700;opacity:.6;margin-bottom:.3rem}
.rslab-pipeline .pipeline-scope{font-size:1.12rem;font-weight:750;line-height:1.3}
.rslab-pipeline .pipeline-route{font-size:.71rem;opacity:.65;margin:.25rem 0 .85rem}
.rslab-pipeline .pipeline-step{position:relative;display:flex;gap:.55rem;margin:0 0 .35rem;padding:.6rem .55rem;border:1px solid rgba(128,128,128,.17);border-radius:.75rem;background:rgba(128,128,128,.035);--step:#8794a1}
.rslab-pipeline .pipeline-step.done{--step:#0f9b8e}.rslab-pipeline .pipeline-step.active{--step:#7580ef}.rslab-pipeline .pipeline-step.stale{--step:#d59a36}.rslab-pipeline .pipeline-step.unknown{--step:#a38b69}
.rslab-pipeline .pipeline-step.current{border-color:var(--step);box-shadow:inset 3px 0 0 var(--step);background:rgba(100,110,210,.055)}
.rslab-pipeline .pipeline-dot{flex:0 0 1.22rem;height:1.22rem;display:flex;align-items:center;justify-content:center;border-radius:50%;font-size:.73rem;font-weight:750;color:var(--step);background:rgba(128,128,128,.10);margin-top:.12rem}
.rslab-pipeline .pipeline-copy{min-width:0;flex:1}.rslab-pipeline .pipeline-line{display:flex;align-items:center;justify-content:space-between;gap:.3rem}
.rslab-pipeline .pipeline-title{font-size:.75rem;font-weight:650}.rslab-pipeline .pipeline-index{font-size:.62rem;opacity:.4;letter-spacing:.05em}
.rslab-pipeline .pipeline-status{font-size:.73rem;color:inherit;font-weight:650;margin-top:.13rem}
.rslab-pipeline .pipeline-current{font-size:.72rem;font-weight:650;margin:.35rem 0 .7rem;padding:.4rem .55rem;border-radius:.5rem;background:rgba(115,125,220,.09)}
.rslab-pipeline .pipeline-detail{font-size:.68rem;opacity:.68;line-height:1.45;margin-top:.12rem;overflow-wrap:anywhere}
.rslab-pipeline .pipeline-legend{font-size:.64rem;opacity:.6;margin:.6rem .2rem;line-height:1.5}
</style><div class="rslab-pipeline" aria-label="ML-SERS 진행 상태"><div class="pipeline-eyebrow">ML–SERS WORKFLOW</div>''' + (
        f'<div class="pipeline-scope">{escape(description["scope"])}</div><div class="pipeline-route">{escape(description["route"])}</div>'
        + '<div class="pipeline-current">현재 확인 · ' + escape(next(
            card['title'] for card in description['cards'] if card['current'])) + '</div>'
        + ''.join(parts) + '<div class="pipeline-legend">✓ 수행됨　강조 카드: 현재 확인　−/— 건너뜀　! 갱신 필요<br>Blank-gate는 선택 단계입니다.</div></div>')


def render(state, active_tab=None):
    import streamlit as st
    from .ui_helpers import section_header
    section_header('Pipeline', '각 모델에 실제 전달한 데이터와 실행 결과를 기준으로 표시합니다. '
        '전처리·Blank-gate의 미수행/이력 미확인은 분석을 막지 않습니다. '
        '강조 카드는 다음으로 확인할 작업이며, 모델마다 배정·학습·TEST 상태가 별개입니다. '
        '완료 표시는 실행 이력이며 물질 동정이나 결과 검증의 완료를 뜻하지 않습니다.', key='sidebar_pipeline_help')
    if active_tab not in TABS:
        active_tab = st.selectbox('진행 경로', list(TABS), key='pipeline_scope')
    description = describe(state, active_tab=active_tab)
    st.markdown(pipeline_html(description), unsafe_allow_html=True)
    return description
