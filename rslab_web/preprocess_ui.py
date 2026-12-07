"""Compact input workflow: baseline -> native BLaPE -> final common axis."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import subprocess
import io
import inspect
import logging
import time
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from . import preprocess_core as core
from . import workflow
from . import blank_gate_core as gate, blank_gate_ui, ml_ui
from . import ui_helpers, pipeline_status, row_selection, text_input_ui, report_capture, analysis_report, nnls_visualization, font_support
from .ui_helpers import APP_VERSION, cached_png, section_header, help_button
from .common import file_pairs
from .workflow import UploadStore, clear_ml, clear_results, make_pool

INPUT_PATCH = 'GATE-2.7.1'
UI_PATCH = APP_VERSION
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(logging.INFO)
if not LOGGER.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s'))
    LOGGER.addHandler(handler)
    LOGGER.propagate = False
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def compatible_input_files():
    return (getattr(core, 'INPUT_PATCH', None) == INPUT_PATCH
            and getattr(workflow, 'INPUT_PATCH', None) == INPUT_PATCH
            and gate.INPUT_PATCH == INPUT_PATCH and blank_gate_ui.INPUT_PATCH == INPUT_PATCH
            and ml_ui.INPUT_PATCH == INPUT_PATCH)


def load_core():
    return core, Path(core.__file__)


def init_state():
    if 'workdir' not in st.session_state:
        st.session_state.pre_temp = tempfile.TemporaryDirectory(prefix='rslab_streamlit_')
        st.session_state.workdir = Path(st.session_state.pre_temp.name)
    for key, value in [('session', None), ('processed', False), ('messages', []),
                       ('pre_upload_generation', 0), ('pre_point_generation', 0)]:
        st.session_state.setdefault(key, value)
    if 'pre_store' not in st.session_state:
        st.session_state.pre_store = UploadStore(Path(st.session_state.workdir) / 'inputs')
    if st.session_state.get('pre_engine_version') != core.VERSION:
        if st.session_state.session is not None or st.session_state.get('ml_pool') is not None:
            reset_session()
            if st.session_state.get('ml_pool') is not None:
                clear_ml(st.session_state)
            st.session_state.pre_notice = ('입력 엔진 업데이트: 이전 전처리 결과를 초기화했습니다. '
                '입력 파일 목록은 유지됩니다. 전처리를 다시 실행하고 ML로 보내세요.')
        st.session_state.pre_engine_version = core.VERSION


def reset_session(remove_files=False):
    st.session_state.session = None
    st.session_state.processed = False
    st.session_state.messages = []
    st.session_state.pop('pre_last_timings', None)
    st.session_state.pre_point_generation = st.session_state.get('pre_point_generation', 0) + 1
    for key in ('export_zip', 'export_choice', 'pre_load_token', 'pre_pipeline_images'):
        st.session_state.pop(key, None)
    st.session_state.get('_rslab_plot_cache', {}).pop('pre_pipeline_images', None)
    if remove_files:
        st.session_state.pre_store.clear()
        st.session_state.pre_upload_generation += 1


def export_snapshot(session):
    """Keep completed arrays alive if the page changes during a download."""
    snapshot = copy.copy(session)
    snapshot.items = list(session.items)
    snapshot.excluded_pixels = set(session.excluded_pixels)
    return snapshot


def make_export_zip(engine, session, include_asls, include_range=False,
                    include_blape=False, include_final=False, include_smoothing=False, include_raw=False):
    """Pure download worker: no Streamlit/session-state access or shared folders."""
    stages = [name for name, selected in [('Raw', include_raw), ('AsLS', include_asls), ('Smoothing', include_smoothing), ('Range', include_range),
              ('BLaPE', include_blape), ('Final', include_final)] if selected]
    if not stages:
        raise ValueError('내보낼 처리 단계를 선택하세요.')
    buffer = io.BytesIO()
    with tempfile.TemporaryDirectory(prefix='rslab_export_') as temp:
        root = Path(temp)
        for stage in stages:
            session.save(stage, root)
        report = getattr(session, 'blank_gate_report', None)
        if report:
            with (root/'blank_gate_review.csv').open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(report[0]))
                writer.writeheader(); writer.writerows(report)
        with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(root))
    return buffer.getvalue()


def plot_current(engine, session, stage, file_index, spectrum_index):
    data = session.plot_data(stage, (file_index, spectrum_index))
    count = max(row[0] for row in data['series'])+1
    figure, axes = plt.subplots(1, count, figsize=(12.3, 2.9), dpi=300, squeeze=False)
    for row, x, y, label in data['series']:
        display_label = label.replace('Savitzky-Golay', 'SG').replace('Final (uniform grid)', 'Final')
        axes[0, row].plot(x, y, lw=.9, label=display_label)
    for i, axis in enumerate(axes[0]):
        for lo, hi in data.get('excluded_ranges', []):
            axis.axvspan(lo, hi, color='#d62728', alpha=.15)
        axis.set(xlabel='Raman shift (cm$^{-1}$)', ylabel='Intensity')
        axis.legend(fontsize=7, loc='upper right')
        if data.get('panel_titles'):
            axis.set_title(data['panel_titles'][i], fontsize=9)
    figure.suptitle(data['label'], fontsize=9)
    figure.tight_layout()
    return figure


def _apply_sg_preview(window, order):
    st.session_state.pre_sg_enabled = True
    st.session_state.pre_sg_window = int(window)
    st.session_state.pre_sg_order = int(order)
    st.session_state.pre_sg_apply_pending = True


def _smoothing_preview(session, settings, fi, pi):
    """Controls share the overview selection; preview only replaces its SG panel."""
    with st.expander('SG 파라미터 조절 · 같은 spectrum 미리보기'):
        section_header('SG 미리보기',
            '**Window**는 3 이상의 홀수 point 수이며 입력 길이 이하여야 합니다. '
            '**Polynomial order**는 Window보다 작은 다항식 차수입니다.\n\n'
            '미리보기는 아래 SG 패널만 바꿉니다. CSV·ML 및 다른 단계는 마지막 실행 결과를 사용합니다. '
            '**이 SG 설정 적용 · 전처리**를 누르면 전체 데이터와 이후 활성 단계를 다시 계산합니다.')
        preview_on = st.checkbox('SG 미리보기 표시', False, key='sg_preview_enabled')
        a, b, c = st.columns([1, 1, 2], vertical_alignment='bottom')
        window = int(a.number_input('Window (points)', min_value=3, value=settings['sg_window'],
                                   step=2, key='sg_preview_window'))
        order = int(b.number_input('Polynomial order (n)', min_value=0, value=settings['sg_order'],
                                  step=1, key='sg_preview_order'))
        if c.button('이 SG 설정 적용 · 전처리', key='sg_apply_preview',
                    on_click=lambda: _apply_sg_preview(window, order)):
            st.rerun()
        current = session.smoothing_result
        st.caption(f'조절값: window={window}, n={order} · '
                   + (f'저장된 SG: window={current["params"].window_length}, n={current["params"].polyorder}'
                      if current else '저장된 SG 결과 없음'))
        if not preview_on:
            return None
        try:
            values = core.smooth_spectrum(session.asls_result['arrays'][fi][pi],
                                           core.SmoothingSettings(window, order))
        except ValueError as exc:
            st.warning(str(exc))
            return None
        return (values, window, order)


def plot_pipeline(session, fi, pi, sg_preview=None):
    """Five ordered, independent axes in a compact 3 + 2 layout, always 300 dpi."""
    available = {'Raw': True, 'AsLS': session.asls_result is not None and session.asls_result['params'].enabled,
                 'Smoothing': session.smoothing_result is not None,
                 'BLaPE': session.blape_result is not None, 'Final': session.final_result is not None}
    titles = {'Raw': '1. Raw', 'AsLS': '2. Baseline correction', 'Smoothing': '3. SG smoothing',
              'BLaPE': '4. BLaPE', 'Final': '5. Final'}
    visible = [stage for stage in titles if available[stage] or (stage == 'Smoothing' and sg_preview is not None)]
    columns = min(3, len(visible))
    rows = (len(visible)+columns-1)//columns
    figure, axes = plt.subplots(rows, columns, figsize=(12.3, 2.9*rows), dpi=300, squeeze=False)
    for axis, stage in zip(axes.flat, visible):
        title = titles[stage]
        if stage == 'Smoothing' and sg_preview is not None:
            values, window, order = sg_preview
            axis.plot(session.items[fi]['axis'], values, lw=.8, color='#dd7f13')
            title += f' [PREVIEW w={window}, n={order}]'
        elif available[stage]:
            data = session.plot_data(stage, (fi, pi))
            for _, x, y, _ in data['series']:
                axis.plot(x, y, lw=.8, color='#2878b5')
            for lo, hi in data.get('excluded_ranges', []):
                axis.axvspan(lo, hi, color='#d62728', alpha=.12)
            if stage == 'AsLS':
                title += f" ({session.asls_result['params'].method})"
            elif stage == 'Smoothing':
                cfg = session.smoothing_result['params']
                title += f' (w={cfg.window_length}, n={cfg.polyorder})'
        axis.set_title(title, fontsize=9)
        axis.set(xlabel='Raman shift (cm$^{-1}$)', ylabel='Intensity')
        axis.tick_params(labelsize=8)
    for axis in list(axes.flat)[len(visible):]:
        figure.delaxes(axis)
    figure.suptitle(session.label((fi, pi)), fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, .96))
    return figure


def _result_overview(session, settings):
    a, b = st.columns([3, 1])
    fi = a.selectbox('파일', range(len(session.items)),
                     format_func=lambda i: session.items[i]['path'].name, key='pre_view_file')
    item = session.items[fi]
    number_key = f'pre_view_pixel_{fi}_{len(item["raw"])}'
    pi = int(b.number_input('Spectrum 번호', min_value=1, max_value=len(item['raw']), value=1,
                            step=1, key=number_key)) - 1
    formats = {'single': 'Single', 'mapping': 'Mapping · 좌표 있음', 'matrix': '다중 spectrum · 좌표 없음'}
    st.caption(f'{formats[item["kind"]]} · {len(item["raw"]):,} spectra × {len(item["axis"]):,} 원본 points · '
               f'파수 {item["axis"][0]:.3f}–{item["axis"][-1]:.3f} cm⁻¹')
    controls, plots = st.columns([1, 4], gap='medium') if item['kind'] != 'single' else (None, None)
    if controls is not None:
        with controls:
            section_header('Mapping 지점',
                '지점을 클릭하면 모든 처리 단계가 같은 spectrum으로 바뀝니다. '
                '좌표가 없는 수정 매핑은 원본 열 순서의 번호표이며 실제 위치 지도는 아닙니다.\n\n'
                '주황 테두리: 선택 · 파랑: 포함 · 빨강: 수동 제외 · 노랑: blank 후보 · 회색: 확정 blank')
            if item['coords'] is not None:
                x, y = item['coords'][pi]
                st.caption(f'실제 위치 x={x:g}, y={y:g} · Spectrum {pi+1}')
                spec = mapping_spec(session, fi, pi)
            else:
                first = (pi//100)*100+1
                st.caption(f'원본 열 순서: {first}–{min(first+99,len(item["raw"]))} / {len(item["raw"])}')
                spec = index_spec(session, fi, pi)
            key = f'pre_map_{st.session_state.pre_point_generation}_{fi}_{pi}'
            spec = dict(spec, config={**spec.get('config', {}), 'font': font_support.WEB_FONT_FAMILY})
            st.vega_lite_chart(spec=spec, use_container_width=True, key=key,
                selection_mode='mapping_pick',
                on_select=lambda: _mapping_click(key, number_key, len(item['raw'])))
        with plots:
            preview = _smoothing_preview(session, settings, fi, pi)
            _show_pipeline(session, fi, pi, preview)
    else:
        preview = _smoothing_preview(session, settings, fi, pi)
        _show_pipeline(session, fi, pi, preview)
    _exclusion_controls(session, fi, pi)


def _pipeline_token(session, fi, pi, preview):
    """Small immutable identity for completed stages; never hash spectral arrays."""
    stages = tuple((name, id(result), result.get('computed_at'), result.get('asls_computed_at'))
                   for name, result in [('Baseline', session.asls_result),
                       ('Smoothing', session.smoothing_result), ('BLaPE', session.blape_result),
                       ('Final', session.final_result)] if result is not None)
    preview_settings = None if preview is None else (preview[1], preview[2])
    return (id(session), int(fi), int(pi), stages, preview_settings)


def _show_pipeline(session, fi, pi, preview):
    inactive = [name for name, result in [('Baseline', session.asls_result if session.asls_result['params'].enabled else None),
                 ('SG', session.smoothing_result), ('BLaPE', session.blape_result), ('Final', session.final_result)]
                if result is None]
    if inactive:
        st.caption('OFF / 미완료: ' + ', '.join(inactive))
    if preview is not None:
        st.warning('SG 칸은 미리보기입니다. 다른 칸은 마지막 전처리 실행 결과이며, SG 조절값을 적용하려면 적용 버튼을 누르세요.')
    if session.blape_result is not None:
        source = session.blape_result['input_stage']
        if source == 'AsLS':
            source = session.asls_result['params'].method if session.asls_result['params'].enabled else 'Raw'
        st.caption(f'실제 BLaPE 입력: {source}')
    token = _pipeline_token(session, fi, pi, preview)
    png = cached_png('pre_pipeline_images', token,
                     lambda: plot_pipeline(session, fi, pi, preview), max_entries=2)
    st.image(png, width='stretch')


def _picked_spectrum(event, count):
    """Read field-projected Vega point selections, never coordinate/row guessing."""
    picked = (event or {}).get('selection', {}).get('mapping_pick', {})
    if isinstance(picked, dict):
        values = picked.get('spectrum', [])
    elif isinstance(picked, list):
        values = [row.get('spectrum') for row in picked if isinstance(row, dict)]
    else:
        return None
    if not isinstance(values, (list, tuple)):
        values = [values]
    if len(values) != 1 or isinstance(values[0], bool):
        return None
    try:
        number = int(values[0])
        return number if float(values[0]) == number and 1 <= number <= count else None
    except (ValueError, TypeError, OverflowError):
        return None


def _mapping_click(chart_key, number_key, count):
    # Streamlit runs callbacks before the number-input widget is instantiated.
    number = _picked_spectrum(st.session_state.get(chart_key), count)
    if number is not None:
        st.session_state[number_key] = number


def point_statuses(session, fi):
    chosen = gate.confirmed(session)
    result = gate.current_result(session) if gate.gate_state(session).get('enabled') else None
    candidates = {(r['fi'], r['pi']) for r in result['records'] if r['candidate']} if result else set()
    return ['제외' if (fi, pi) in session.excluded_pixels else '확정 blank' if (fi, pi) in chosen
            else 'blank 후보' if (fi, pi) in candidates else '저장 대상'
            for pi in range(len(session.items[fi]['raw']))]


def mapping_spec(session, fi, pi):
    item = session.items[fi]
    status = point_statuses(session, fi)
    rows = [dict(spectrum=i+1, x=float(x), y=float(y),
                 status=status[i],
                 current=i == pi)
            for i, (x, y) in enumerate(item['coords'])]
    return dict(data=dict(values=rows), height=250,
        mark=dict(type='circle', cursor='pointer', opacity=1),
        params=[dict(name='mapping_pick', select=dict(type='point', fields=['spectrum'],
                     toggle=False, clear='dblclick'))],
        encoding=dict(
            x=dict(field='x', type='quantitative', title='x position', scale=dict(zero=False)),
            y=dict(field='y', type='quantitative', title='y position', scale=dict(zero=False, reverse=True)),
            color=dict(field='status', type='nominal', title=None,
                       scale=dict(domain=['저장 대상', '제외', 'blank 후보', '확정 blank'], range=['#2878b5', '#d64242', '#b78b20', '#777777']),
                       legend=dict(orient='bottom')),
            size=dict(condition=dict(test='datum.current', value=220), value=90),
            stroke=dict(condition=dict(test='datum.current', value='#f0a000'), value='white'),
            strokeWidth=dict(condition=dict(test='datum.current', value=3), value=1),
            tooltip=[dict(field='spectrum', type='ordinal', title='Spectrum'),
                     dict(field='x', type='quantitative'), dict(field='y', type='quantitative'),
                     dict(field='status', type='nominal', title='상태')]))


def index_spec(session, fi, pi):
    """Numbered tiles follow column order; they carry no spatial coordinates."""
    start = (pi // 100) * 100
    stop = min(start+100, len(session.items[fi]['raw']))
    status = point_statuses(session, fi)
    rows = [dict(spectrum=i+1, column=(i-start) % 10, row=(i-start) // 10,
                 status=status[i],
                 current=i == pi) for i in range(start, stop)]
    return dict(data=dict(values=rows), height=max(110, ((stop-start+9)//10)*28),
        params=[dict(name='mapping_pick', select=dict(type='point', fields=['spectrum'],
                     toggle=False, clear='dblclick'))],
        encoding=dict(
            x=dict(field='column', type='ordinal', axis=None, scale=dict(padding=.12)),
            y=dict(field='row', type='ordinal', axis=None, scale=dict(padding=.12)),
            tooltip=[dict(field='spectrum', type='ordinal', title='Spectrum'),
                     dict(field='status', type='nominal', title='상태')]),
        layer=[dict(mark=dict(type='rect', cursor='pointer'), encoding=dict(
            color=dict(field='status', type='nominal', title=None,
                scale=dict(domain=['저장 대상', '제외', 'blank 후보', '확정 blank'], range=['#2878b5', '#d64242', '#b78b20', '#777777']),
                legend=dict(orient='bottom')),
            stroke=dict(condition=dict(test='datum.current', value='#f0a000'), value='white'),
            strokeWidth=dict(condition=dict(test='datum.current', value=3), value=1))),
            dict(mark=dict(type='text', cursor='pointer', color='white', fontSize=10),
                 encoding=dict(text=dict(field='spectrum', type='ordinal')))])



def set_excluded(session, fi, pi, excluded, restore_file=False):
    """Change export membership only; raw/corrected arrays remain available."""
    if not 0 <= fi < len(session.items) or not 0 <= pi < len(session.items[fi]['raw']):
        raise ValueError('유효하지 않은 spectrum 번호입니다.')
    if restore_file:
        session.excluded_pixels.difference_update(
            {(fi, index) for index in range(len(session.items[fi]['raw']))})
    elif excluded:
        session.excluded_pixels.add((fi, pi))
    else:
        session.excluded_pixels.discard((fi, pi))


def _exclusion_controls(session, fi, pi, key_prefix='pre'):
    excluded = (fi, pi) in session.excluded_pixels
    removed = sum((fi, i) in session.excluded_pixels for i in range(len(session.items[fi]['raw'])))
    st.caption(f'현재 spectrum: {"제외" if excluded else "저장 대상"} · '
               f'이 파일 {len(session.items[fi]["raw"])-removed:,}개 포함 / {removed:,}개 제외')
    a, b, c = st.columns(3)
    if a.button('현재 지점 제외', disabled=excluded, key=f'{key_prefix}_point_exclude', width='stretch'):
        set_excluded(session, fi, pi, True)
        st.rerun()
    if b.button('현재 지점 복원', disabled=not excluded, key=f'{key_prefix}_point_restore', width='stretch'):
        set_excluded(session, fi, pi, False)
        st.rerun()
    if c.button('이 파일 전체 복원', disabled=not removed, key=f'{key_prefix}_file_restore', width='stretch'):
        set_excluded(session, fi, pi, False, restore_file=True)
        st.rerun()


def _input_files():
    store = st.session_state.pre_store
    section_header('1 · 입력 파일', '파일 선택 후 **목록에 추가**를 누르세요. 여러 폴더에서 반복 추가할 수 있습니다. '
                   '원본은 현재 세션에서 직접 삭제할 때까지 유지됩니다.\n\n'
                   '2열 Single, 좌표가 있는 Mapping, 첫 열이 파수축인 다중 spectrum/수정 매핑을 함께 넣을 수 있습니다. '
                   '상단 메타데이터는 고정된 줄 번호 대신 내용으로 구분하고, 인코딩·구분자·입력 형식은 자동 판별합니다.')
    uploaded = st.file_uploader('Single / Mapping / 다중 spectrum', type=['txt', 'csv', 'dat', 'tsv'],
        accept_multiple_files=True, key=f'pre_upload_{st.session_state.pre_upload_generation}')
    if st.button('목록에 추가', disabled=not uploaded, key='pre_add_files', width='stretch'):
        try:
            added, duplicates = store.add(file_pairs(uploaded))
            if added:
                reset_session()
            st.session_state.pre_upload_generation += 1
            st.session_state.pre_notice = f'{len(added)}개 추가 · 중복 {duplicates}개 제외'
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
    if st.session_state.get('pre_notice'):
        st.success(st.session_state.pop('pre_notice'))
    st.caption(f'누적 {len(store.entries):,} files · {store.size / 1024**2:.1f} MiB')
    with st.expander('누적 파일 확인 · 삭제'):
        section_header('목록 관리',
            '선택 삭제·전체 삭제는 입력 목록에서 파일을 제거합니다. 결과만 비우기는 원본 목록을 유지합니다. '
            '데이터는 현재 브라우저 세션에서 사용되므로 필요한 결과는 다운로드하세요.')
        remove_ids = st.multiselect('파일 목록', list(store.entries),
            format_func=lambda uid: store.entries[uid]['name'], key=f'pre_remove_{store.revision}')
        left, right = st.columns(2)
        if left.button('선택 삭제', disabled=not remove_ids, key='pre_remove_selected'):
            store.remove(remove_ids)
            reset_session()
            st.rerun()
        if right.button('전체 삭제', key='pre_clear_inputs'):
            reset_session(remove_files=True)
            st.rerun()
        if st.button('결과만 비우기 · 입력 유지', key='pre_clear_results'):
            reset_session()
            st.rerun()


def _settings():
    with st.expander('입력 · 전처리 설정', expanded=True):
        files, baseline, blape = st.columns([1.05, 1, 1.15], gap='medium')
        with files:
            _input_files()
        with baseline:
            section_header('2 · Baseline correction',
                '전체 원본 파수 범위에서 배경을 보정합니다. AsLS 또는 arPLS를 선택하세요. '
                'OFF이면 Baseline 단계는 원본을 그대로 전달하고, SG와 BLaPE는 각각의 사용 설정을 따릅니다.\n\n'
                '- **λ**: 배경의 매끄러움. 클수록 더 완만한 배경을 추정합니다.\n'
                '- **ρ (p)**: AsLS의 비대칭 가중치. 작은 값은 양의 피크 아래쪽 배경을 추정하도록 유도합니다.\n'
                '- **Tolerance**: arPLS 수렴 기준. 작을수록 엄격하게 수렴을 확인합니다.\n'
                '- **N of iterations**: 최대 반복 횟수.')
            baseline_enabled = st.checkbox('Baseline correction 사용', True, key='pre_baseline_enabled')
            method = st.radio('방법', ['AsLS', 'arPLS'], horizontal=True, key='pre_baseline_method', disabled=not baseline_enabled)
            a, b, c = st.columns(3)
            lam = a.number_input('λ', min_value=1., value=1e5,
                format='%.5g', key=f'pre_lambda_{method}', disabled=not baseline_enabled)
            if method == 'AsLS':
                p = b.number_input('ρ (p)', min_value=.000001, max_value=.999999, value=.001,
                                   format='%.6f', key='pre_asls_p', disabled=not baseline_enabled)
                tol = .001
            else:
                p = .001
                tol = b.number_input('Tolerance', min_value=.0000001, value=.001,
                                     format='%.5g', key='pre_arpls_tol', disabled=not baseline_enabled)
            niter = c.number_input('N of iterations', min_value=1, value=50,
                                  step=1, key=f'pre_iterations_{method}', disabled=not baseline_enabled)
            st.caption('원본 전체 범위·point 유지')
            with st.expander('이상치 보정 (선택)'):
                section_header('이상치 보정',
                    '양의 spike 후보를 주변 중앙값으로 대체합니다. 좁고 강한 실제 피크도 바뀔 수 있습니다. '
                    '기준: 주변 중앙값 + Threshold × 전체 표준편차. **Window**는 좌우 point 수, '
                    '**Threshold**는 표준편차에 곱할 배수입니다.')
                anomaly = st.checkbox('보정 사용', False, key='pre_anomaly', disabled=not baseline_enabled)
                a, b = st.columns(2)
                window = a.number_input('Window', min_value=1, value=5, step=1,
                                        disabled=not anomaly, key='pre_anomaly_window')
                threshold = b.number_input('Threshold', min_value=.01, value=2., step=.1,
                                            disabled=not anomaly, key='pre_anomaly_threshold')
            section_header('3 · Smoothing · Savitzky–Golay',
                '주변 데이터에 다항식을 맞춰 잡음을 완화합니다. 독립된 단계로 확인·저장·ML 전달할 수 있으며 '
                '원본 파수와 point 수를 유지합니다.\n\n'
                '- **Window (points)**: 입력 길이 이하인 3 이상의 홀수입니다.\n'
                '- **Polynomial order (n)**: Window보다 작은 다항식 차수입니다.\n\n'
                'SG를 켜는 것만으로 BLaPE 입력이 바뀌지는 않습니다. BLaPE에서 SG 입력 옵션을 별도로 켜세요.')
            sg_enabled = st.checkbox('Smoothing 사용', False, key='pre_sg_enabled')
            a, b = st.columns(2)
            sg_window = a.number_input('Window (points)', min_value=3, value=11, step=2,
                disabled=not sg_enabled, key='pre_sg_window')
            sg_order = b.number_input('Polynomial order (n)', min_value=0, value=3, step=1,
                disabled=not sg_enabled, key='pre_sg_order')

        with blape:
            section_header('4 · BLaPE',
                '기본 입력은 Baseline 결과이며 Baseline OFF이면 Raw입니다. '
                '**BLaPE 입력에 SG 결과 사용**을 켠 경우에만 별도로 계산된 SG 결과를 사용합니다. '
                '패널의 표시 순서는 입력 연결을 뜻하지 않습니다.\n\n'
                '- **σ (points)**: Gaussian smoothing의 표준편차로, cm⁻¹가 아닌 원본 point 단위입니다.\n'
                '- **ε**: BLaPE 분모를 안정화하는 기준값의 비중입니다.\n'
                '- **Edge trim**: 원본 양끝에서 생략할 point 수. 내부 제외 경계의 자동 보호 폭과는 별개입니다.')
            enabled = st.checkbox('BLaPE 실행', True, key='pre_use_blape')
            blape_use_sg = st.checkbox('BLaPE 입력에 SG 결과 사용', False,
                disabled=not (enabled and sg_enabled), key='pre_blape_use_sg')
            a, b, c = st.columns(3)
            sigma = a.number_input('σ (points)', min_value=.01, value=30., step=1.,
                                   disabled=not enabled, key='pre_sigma')
            eps = b.number_input('ε', min_value=.000001, value=.25, format='%.5g',
                                 disabled=not enabled, key='pre_eps')
            edge = c.number_input('Edge trim', min_value=0, value=10, step=1,
                                  disabled=not enabled, key='pre_edge')
            with st.expander('제외 구간 (modified BLaPE)'):
                section_header('제외 구간 설정',
                    '**구간**은 하한,상한 쌍으로 입력하며 여러 구간은 세미콜론으로 구분합니다. '
                    '예: 500,540; 950,1000. **여유 폭**은 각 제외 구간 양옆에 추가하는 cm⁻¹ 단위 폭입니다.\n\n'
                    '내부 경계에는 자동 보호 폭도 추가됩니다. 여유 폭이 0이어도 적용되며 cm⁻¹ 폭은 원본 간격에 따라 달라집니다. '
                    '보호 폭 = max(Edge trim, SG 윈도우 반경 + Gaussian 약 4σ + 4 points). '
                    'SG 윈도우가 11이면 반경은 5 points이고, SG를 BLaPE 입력에 연결한 경우에만 더합니다.')
                exclusion_text = st.text_input('구간: 500,540; 950,1000', '',
                                               disabled=not enabled, key='pre_exclusions')
                margin = st.number_input('여유 폭 (cm⁻¹)', min_value=0., value=0., step=1.,
                                         disabled=not enabled, key='pre_exclusion_margin')
                guard_points = max(int(edge), (int(sg_window)//2 if sg_enabled and blape_use_sg else 0)
                                   + int(4*float(sigma)+.5) + 4)
                st.caption(f'내부 경계당 자동 보호: {guard_points:,} points')
            st.caption('Edge trim 후 남은 원본 파수·point 유지')
        section_header('5 · Final 범위 추출',
            '완료된 마지막 단계의 유효 범위에서 1 cm⁻¹ 간격으로 보간합니다. '
            '양끝을 포함하며 외삽하거나 제외 구간을 연결하지 않습니다.\n\n'
            '**Final만 재추출**은 마지막 완료 결과에서 범위만 다시 추출합니다. '
            '다른 처리 설정까지 바꿨다면 **전처리 실행**으로 적용하세요.')
        a, b, c, d = st.columns([1.15, 1, 1, 1.7], vertical_alignment='bottom')
        use_final = a.checkbox('Final 사용', False, key='pre_use_final')
        lower = b.number_input('하한 (cm⁻¹)', value=400., step=1.,
                               disabled=not use_final, key='pre_final_lower')
        upper = c.number_input('상한 (cm⁻¹)', value=1700., step=1.,
                               disabled=not use_final, key='pre_final_upper')
        with d:
            left, right = st.columns(2)
            run = left.button('전처리 실행', type='primary', width='stretch', key='pre_run')
            existing = st.session_state.session
            final_only = right.button('Final만 재추출', key='pre_final_only', width='stretch',
                disabled=not (use_final and existing and existing.asls_result))
        st.caption('Final 간격 1 cm⁻¹ · 기본 400–1700 cm⁻¹ / 제외 구간이 없으면 1,301 points')
    return dict(run=run, final_only=final_only, baseline_enabled=baseline_enabled, method=method, lam=lam, p=p, tol=tol,
                niter=int(niter), anomaly=anomaly, window=int(window), threshold=threshold,
                enabled=enabled, sigma=sigma, eps=eps, edge=int(edge), exclusions=exclusion_text,
                margin=margin, use_final=use_final, lower=lower, upper=upper,
                sg_enabled=sg_enabled, blape_use_sg=bool(sg_enabled and blape_use_sg),
                sg_window=int(sg_window), sg_order=int(sg_order))


def _run(settings):
    store = st.session_state.pre_store
    if not store.entries:
        st.warning('파일 선택 후 목록에 추가하세요.')
        return
    started = time.perf_counter()
    phase = '설정 확인'
    progress = st.progress(0, text='전처리 준비 중…')
    try:
        baseline = core.AsLSSettings(lam=float(settings['lam']), p=float(settings['p']),
            niter=settings['niter'], method=settings['method'], tol=float(settings['tol']),
            anomaly=settings['anomaly'], anomaly_window=settings['window'],
            anomaly_threshold=float(settings['threshold']), enabled=settings['baseline_enabled'])
        sg = core.SmoothingSettings(settings['sg_window'], settings['sg_order'])
        blape = core.BLaPESettings(sigma=float(settings['sigma']), eps=float(settings['eps']),
            edge_trim=settings['edge'], target_points=None,
            exclude_ranges=core.parse_exclusions(settings['exclusions']) if settings['enabled'] else (),
            exclusion_margin=float(settings['margin']), sg_enabled=settings['blape_use_sg'],
            sg_window=settings['sg_window'], sg_order=settings['sg_order'])
        input_settings = core.InputSettings()
        load_token = (INPUT_PATCH, core.VERSION, store.revision, input_settings)
        reused = (st.session_state.get('pre_load_token') == load_token
                  and st.session_state.session is not None and bool(st.session_state.session.items))
        session = st.session_state.session if reused else core.SpectraSession()
        logs = []
        stage_timings = {}
        ranges = {'파일 읽기':(0,10), 'Baseline':(10,70), 'Smoothing':(70,75), 'BLaPE':(75,95), 'Final':(95,99)}
        def emit(kind, value):
            if kind == 'log': logs.append(str(value))
            elif kind == 'progress':
                percent, message = value
                lo, hi = ranges.get(phase, (0,99))
                progress.progress(min(99, int(lo+(hi-lo)*max(0,min(100,float(percent)))/100)),
                    text=f'{message} · {time.perf_counter()-started:.1f}초 경과')
        def step(label, operation):
            nonlocal phase
            phase = label
            LOGGER.info('Preprocessing stage started: %s', label)
            progress.progress(ranges[label][0], text=f'{label} 처리 중…')
            tick = time.perf_counter()
            value = operation()
            elapsed = time.perf_counter()-tick
            stage_timings[label] = elapsed
            logs.append(f'{label}: {elapsed:.3f}초')
            LOGGER.info('Preprocessing stage completed: %s %.3fs', label, elapsed)
            return value
        with st.spinner(f'{settings["method"]} / Smoothing / BLaPE 처리 중…'):
            if not reused:
                step('파일 읽기', lambda: session.load(store.paths, input_settings, emit=emit))
            if session.asls_result is None or session.asls_result['params'] != baseline:
                step('Baseline', lambda: session.run_asls(baseline, emit=emit))
            else:
                logs.append(f'{baseline.method}: 동일 조건의 결과 재사용')
            # This application no longer offers a pre-BLaPE crop.
            session.range_result = None
            if settings['sg_enabled']:
                if (session.smoothing_result is None or session.smoothing_result['params'] != sg
                        or session.smoothing_result['asls_computed_at'] != session.asls_result['computed_at']):
                    step('Smoothing', lambda: session.run_smoothing(sg, emit=emit))
                else:
                    logs.append('Smoothing: 동일 조건의 결과 재사용')
            elif session.smoothing_result is not None:
                session.smoothing_result = None
                session.blape_result = session.final_result = None
            if settings['enabled']:
                if (session.blape_result is None or session.blape_result['params'] != blape
                        or session.blape_result['input_stage'] != ('Smoothing' if settings['blape_use_sg'] else 'AsLS')):
                    step('BLaPE', lambda: session.run_blape(blape, emit=emit, use_range=False))
                else:
                    logs.append('BLaPE: 동일 조건의 결과 재사용')
            else:
                session.blape_result = None
            session.final_result = None
            if settings['use_final']:
                try:
                    step('Final', lambda: session.run_final(core.FinalRangeSettings(settings['lower'], settings['upper']), emit=emit))
                except ValueError as exc:
                    logs.append(f'Final 미완료: {exc}')
                    st.warning(f'이전 단계 완료. Final 범위를 확인하세요: {exc}')
        st.session_state.session = session
        st.session_state.processed = True
        st.session_state.pre_load_token = load_token
        total_seconds = time.perf_counter()-started
        logs.append(f'전체 전처리: {total_seconds:.3f}초 (그래프 생성 시간 제외)')
        st.session_state.messages = logs
        st.session_state.pre_last_timings = dict(stages=stage_timings, total_seconds=total_seconds)
        progress.progress(100, text=f'전처리 완료 · {total_seconds:.1f}초 · 결과 그래프를 준비합니다.')
        LOGGER.info('Preprocessing completed: %.3fs', total_seconds)
        st.success(f'전처리 완료 · {total_seconds:.1f}초')
    except Exception as exc:
        LOGGER.exception('Preprocessing failed at %s after %.3fs', phase, time.perf_counter()-started)
        reset_session()
        progress.progress(0, text=f'{phase} 단계에서 중단되었습니다.')
        st.error(f'{phase}: {exc}')


def _exports(session, stages):
    names = {'Raw': 'Raw (원본)', 'AsLS': f'Baseline ({session.asls_result["params"].method})',
             'Smoothing': 'Smoothing (SG)', 'BLaPE': 'BLaPE', 'Final': 'Final'}
    state = gate.gate_state(session)
    total = sum(len(item['raw']) for item in session.items)
    st.caption(f'전체 {total:,} · 확정 blank {len(gate.confirmed(session)):,} · 수동 제외 {len(session.excluded_pixels):,}')
    if not state.get('enabled'):
        st.caption('Blank-gate OFF. 제외 선택 시 수동 지점 제외만 적용합니다.')
    section_header('내보내기 범위', '포함 범위와 처리 단계는 별개입니다. 원본 전체 CSV는 전체 포함 + Raw를 선택하세요. '
                   'ML 공용 풀에는 마지막으로 보낸 결과가 들어가며 이전 전달 데이터에 누적 추가하지 않습니다.')
    a, b = st.columns(2)
    labels = {'exclude_confirmed': '확정 blank 제외 · 수동 제외 반영', 'all': '전체 포함 · blank/수동 제외도 모두 포함'}
    csv_policy = a.radio('CSV 포함 범위', list(labels), format_func=lambda key: labels[key], key='bg_csv_policy')
    ml_policy = b.radio('ML 포함 범위', list(labels), format_func=lambda key: labels[key], key='bg_ml_policy')
    snapshots, policy_snapshots = {}, {}
    for role, policy in [('CSV', csv_policy), ('ML', ml_policy)]:
        try:
            if policy not in policy_snapshots:
                policy_snapshots[policy] = gate.export_session(session, policy)
            snapshots[role] = policy_snapshots[policy]
        except ValueError as exc:
            st.info(f'{role}: {exc}')
            snapshots[role] = None
    token = (st.session_state.pre_point_generation, id(session))
    if st.session_state.get('pre_bridge_token') == token:
        old = st.session_state.get('ml_pool')
        old_gate = old.provenance.get('blank_gate') if old else None
        old_exclusions = st.session_state.get('pre_bridge_exclusions')
        if old_gate and (old_gate['state_signature'] != gate.state_signature(session) or
                         old_gate['policy'] != ml_policy or old_exclusions != frozenset(session.excluded_pixels)):
            st.warning('Blank 판정/포함 범위/수동 제외가 ML 전달 후 변경되었습니다. ML로 보내기를 다시 눌러 반영하세요.')
    csv_snapshot, ml_snapshot = snapshots['CSV'], snapshots['ML']
    csv_kept = total-len(csv_snapshot.excluded_pixels) if csv_snapshot else 0
    ml_kept = total-len(ml_snapshot.excluded_pixels) if ml_snapshot else 0
    st.caption(f'현재 선택 기준 CSV {csv_kept:,} / ML {ml_kept:,} spectra')
    export_stages = ['Raw']+[stage for stage in stages if stage != 'Raw']
    for stage in export_stages:
        title, csv_col, ml_col = st.columns([2, 1, 1], vertical_alignment='center')
        title.markdown(f'**{names[stage]}**')
        selection = {f'include_{key}': stage == label for key, label in
                     [('raw', 'Raw'), ('asls', 'AsLS'), ('smoothing', 'Smoothing'), ('blape', 'BLaPE'), ('final', 'Final')]}
        csv_col.download_button('CSV 다운로드',
            data=lambda selection=selection, snapshot=csv_snapshot: make_export_zip(core, snapshot, **selection),
            file_name=f'RSLab_{stage}_{csv_policy}_CSV.zip', mime='application/zip',
            disabled=not csv_kept, on_click='ignore', key=f'pre_download_{stage}', width='stretch')
        if ml_col.button('ML로 보내기', key=f'bridge_send_{stage}', disabled=not ml_kept, width='stretch'):
            _send_to_ml(ml_snapshot, stage, names[stage], token,
                        manual_exclusions=frozenset(session.excluded_pixels))
    with st.expander('여러 단계 CSV를 하나의 ZIP으로 저장'):
        cols = st.columns(5)
        choices = [cols[i].checkbox(names[stage], value=stage != 'Raw', key=f'pre_export_{stage}')
                   if stage in export_stages else False for i, stage in enumerate(('Raw', 'AsLS', 'Smoothing', 'BLaPE', 'Final'))]
        selection = tuple(choices)
        st.download_button('선택 단계 ZIP 다운로드',
            data=lambda: make_export_zip(core, csv_snapshot, selection[1], False, selection[3], selection[4], selection[2], selection[0]),
            file_name='RSLab_Spectra_results.zip', mime='application/zip',
            disabled=not any(choices) or not csv_kept, on_click='ignore', key='pre_download', width='stretch')
    if st.session_state.get('pre_bridge_stage'):
        st.caption(f'마지막 ML 전달: {st.session_state.pre_bridge_stage} · '
                   f'{st.session_state.get("pre_bridge_count", 0):,} spectra')


def _send_to_ml(session, stage, name, token, manual_exclusions=None):
    try:
        pool = make_pool(session, stage)
        if st.session_state.get('ml_pool') is None or st.session_state.ml_pool.signature != pool.signature:
            st.session_state.ml_pool = pool
            for tool in ('svm', 'knn', 'nnls'):
                st.session_state.pop(f'{tool}_pool_assignments', None)
                clear_results(st.session_state, tool)
        for tool in ('svm', 'knn', 'nnls'):
            st.session_state[f'{tool}_input_mode'] = '전처리 데이터'
        st.session_state.pre_bridge_token = token
        st.session_state.pre_bridge_exclusions = (frozenset(session.excluded_pixels) if manual_exclusions is None else manual_exclusions)
        st.session_state.pre_bridge_stage = name
        st.session_state.pre_bridge_count = len(pool.data.X)
        st.success(f'{name} · {len(pool.data.X):,} spectra 전달. ML 탭에서 Label/TRAIN/TEST를 지정하세요.')
    except Exception as exc:
        st.error(str(exc))


def deployment_status():
    """Verify expected, imported and on-disk sources without a remote request."""
    folder = Path(__file__).resolve().parent
    try:
        manifest = json.loads((folder / 'build_manifest.json').read_text(encoding='utf-8'))
        expected = manifest['sha256']
        assets = manifest.get('assets', {})
        if not isinstance(expected, dict) or not isinstance(assets, dict):
            raise ValueError('Invalid sha256 record')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return dict(ok=False, release=INPUT_PATCH, rows=[], error=f'배포 확인 파일을 읽을 수 없습니다: {exc}')
    rows = []
    package = sys.modules[__package__]
    for module in (core, workflow, gate, blank_gate_ui, ml_ui, ml_ui.split_ui, ml_ui.svm_review,
                   ui_helpers, pipeline_status, row_selection, text_input_ui,
                   report_capture, analysis_report, nnls_visualization, font_support, package):
        path = Path(module.__file__).resolve()
        rows.append(_file_status(path, getattr(module, 'INPUT_PATCH', ''),
                                 getattr(module, 'LOADED_SOURCE_SHA256', ''), expected))
    rows.append(_file_status(Path(__file__).resolve(), INPUT_PATCH, LOADED_SOURCE_SHA256, expected))
    checked = {row['파일'] for row in rows}
    for name in sorted(set(expected)-checked):
        rows.append(_file_status(folder / name, '', '', expected))
    loaded_assets = dict(row_selection.LOADED_ASSET_SHA256, **font_support.LOADED_ASSET_SHA256)
    for name in sorted(set(assets) | set(loaded_assets)):
        if name not in loaded_assets:
            rows.append({'파일': name, '일치': False})
            continue
        row = _file_status(folder / name, '', loaded_assets[name], {Path(name).name: assets.get(name, '')})
        row['파일'] = name
        rows.append(row)
    ok = (manifest.get('release') == INPUT_PATCH and compatible_input_files()
          and manifest.get('app_version') == APP_VERSION
          and all(row['일치'] for row in rows))
    return dict(ok=ok, release=manifest.get('release', 'unknown'), rows=rows,
                built_at=manifest.get('built_at_utc', ''), error='')


def _file_status(path, version, loaded_hash, expected):
    try:
        disk_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        disk_hash = ''
    wanted = expected.get(path.name, '')
    # Keep the compatibility marker internal; the UI only shows status and hashes.
    return {'파일': path.name, '실행 버전': version,
            '기대 SHA256': wanted, '실행 SHA256': loaded_hash, '디스크 SHA256': disk_hash,
            '일치': bool(wanted and wanted == loaded_hash == disk_hash), '실제 경로': str(path)}


def _deployment_banner():
    status = deployment_status()
    if st.checkbox('그림 글꼴 테스트 표시',False,key='pre_font_diagnostic'):
        st.image(cached_png('font_diagnostic',APP_VERSION,font_support.diagnostic_figure),width='stretch')
    if status['ok']:
        st.success(f'현재 버전 {APP_VERSION} · 적용 완료')
    else:
        st.warning(f'현재 버전 {APP_VERSION} · 적용 확인 필요. 파일 업로드 또는 서버 재시작 상태를 확인하세요.')
    with st.expander('배포 적용 상태 · 파일 확인'):
        st.caption(f"파일 확인 {sum(row['일치'] for row in status['rows'])}/{len(status['rows'])}")
        if status['error']:
            st.warning(status['error'])
        if status['rows']:
            st.dataframe([{'파일': row['파일'], '상태': '일치' if row['일치'] else '확인 필요'}
                          for row in status['rows']], hide_index=True, width='stretch')
        help_button('파일 일치는 현재 서버에서 배포 파일·디스크 파일·실행 중인 코드를 비교한 결과입니다. '
                    '업로드한 파일과 디스크가 다르면 같은 위치에 다시 올리세요. 디스크와 실행 코드만 다르면 '
                    'share.streamlit.io의 앱 목록 → ⋮ → Reboot로 서버를 재시작하세요. '
                    '브라우저 새로고침만으로 Python 모듈이 갱신되지 않을 수 있습니다.')
        with st.expander('상세 진단'):
            commit = checkout_commit()
            st.caption(f'서버 커밋: {commit or "확인할 수 없음"}')
            if status.get('built_at'):
                st.caption(f"파일 묶음 제작 시각 (UTC): {status['built_at']}")
            if status['rows']:
                st.dataframe([{key: value for key, value in row.items()
                               if key not in ('실행 버전', '실제 경로')}
                              for row in status['rows']], hide_index=True, width='stretch')
        if st.button('적용 상태 다시 확인', key='pre_check_build'):
            st.rerun()


def checkout_commit():
    """Read this server's checkout only; never contact a GitHub remote."""
    try:
        result = subprocess.run(['git', '-C', str(Path(__file__).resolve().parents[1]),
                                 'rev-parse', '--short=12', 'HEAD'],
                                capture_output=True, text=True, timeout=2, check=False)
        value = result.stdout.strip()
        return value if result.returncode == 0 and 7 <= len(value) <= 40 and all(
            c in '0123456789abcdef' for c in value) else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _result_tabs():
    """Persist the selected result tab on Streamlit versions that support it.

    Streamlit 1.52 has only frontend tab selection. Newer versions expose
    key/on_change and can restore the selection across explicit script reruns.
    Continue rendering every tab on every run so its widgets keep their state.
    """
    labels = ['처리 결과 확인', 'Blank-gate · 검토', 'CSV · ML 내보내기', '처리 기록']
    parameters = inspect.signature(st.tabs).parameters
    if 'key' in parameters and 'on_change' in parameters:
        return st.tabs(labels, key='pre_result_tabs', on_change='rerun')
    return st.tabs(labels)


def render():
    _deployment_banner()
    if not compatible_input_files():
        st.error('입력 기능의 파일 호환 상태가 일치하지 않습니다. 이번 업데이트의 모든 파일을 같은 위치에 적용하고 '
                 '앱을 재시작하세요. 계속되면 위의 파일 확인 표를 확인하세요.')
        return
    init_state()
    section_header('입력파일 · 전처리', '파일 추가 → 전처리 실행 → 결과 확인 → CSV 저장 또는 ML로 보내기 순서입니다. '
                   'Baseline·SG·BLaPE·Final을 따로 확인하고 내보낼 수 있습니다. BLaPE의 SG 입력은 별도 옵션입니다.')
    settings = _settings()
    pending_sg = st.session_state.pop('pre_sg_apply_pending', False)
    if settings['run'] or pending_sg:
        _run(settings)
    elif settings['final_only']:
        try:
            st.session_state.session.run_final(core.FinalRangeSettings(settings['lower'], settings['upper']))
            st.success('Final 재추출 완료')
        except Exception as exc:
            st.error(str(exc))
    session = st.session_state.session
    if not st.session_state.processed or session is None or session.asls_result is None:
        return
    stages = ['AsLS'] if session.asls_result['params'].enabled else []
    if session.smoothing_result is not None:
        stages.append('Smoothing')
    if session.blape_result is not None:
        stages.append('BLaPE')
    if session.final_result is not None:
        stages.append('Final')
        result = session.final_result
        st.caption(f'Final {result["params"].lower:g}–{result["params"].upper:g} cm⁻¹ · '
                   f'{len(result["targets"][0]):,} points · 제외/보호 구간 생략 {result["omitted_points"]:,} points')
    if not stages:
        stages = ['Raw']
    format_names = {'single': 'Single', 'mapping': 'Mapping · 좌표 있음', 'matrix': '다중 spectrum · 좌표 없음'}
    view, blank, export, log = _result_tabs()
    with blank:
        blank_gate_ui.render(session)
    with view:
        section_header('처리 결과 확인', '파일과 spectrum 번호 또는 mapping 지점을 선택해 Raw부터 완료된 단계까지 비교합니다. '
                       'SG 미리보기는 적용 전 결과이며, 적용 버튼을 눌러야 저장·ML용 결과가 갱신됩니다.')
        _result_overview(session, settings)
    with export:
        section_header('CSV · ML 내보내기', '먼저 blank·수동 제외를 반영할지 정하고, 원하는 처리 단계의 버튼을 누르세요. '
                       'ML로 보낸 뒤 각 모델 탭에서 물질명과 TRAIN/TEST를 배정합니다.')
        _exports(session, stages)
    with log:
        st.caption(f'{session.kind} · {len(session.items)} files')
        st.dataframe([{'파일': item['path'].name, '자동 판별': format_names[item['kind']],
                       'Spectra': len(item['raw']), '원본 points': len(item['axis']),
                       '데이터 시작 행': item.get('data_start_line'),
                       '상단 metadata 행': len(item.get('leading_metadata', []))}
                      for item in session.items], hide_index=True, width='stretch')
        if st.session_state.messages:
            st.code('\n'.join(st.session_state.messages), language='text')
        st.json({name: vars(result['params']) for name, result in
                 [('Baseline', session.asls_result), ('Smoothing', session.smoothing_result), ('BLaPE', session.blape_result),
                  ('Final', session.final_result)] if result is not None})
