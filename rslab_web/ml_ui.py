"""Compact SVM, k-NN and NNLS interfaces with isolated per-session state."""
from __future__ import annotations

import io
import hashlib
import tempfile
import uuid
from collections import Counter
from dataclasses import replace
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from . import __version__, analysis, nnls_core, split_ui, svm_core, blank_gate_core as gate
from .common import (broken_line, content_hashes, csv_bytes, file_pairs, json_bytes,
                     load_files, signature, zip_bytes)
from .workflow import clear_results, nnls_from_subset
from .ui_helpers import section_header, cached_png
from . import svm_review, report_capture, analysis_report, nnls_visualization


INPUT_PATCH = 'GATE-2.7.1'
SVM_VIEW_PATCH = 'SVM-VIEW-2.7.2'
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def inputs(tool, role, title, loader):
    key = f'{tool}_{role}'
    uploads = st.file_uploader(title, type=['csv'], accept_multiple_files=True, key=f'{key}_files')
    files = file_pairs(uploads)
    cache_key = f'{key}_parsed'
    if not files:
        if st.session_state.pop(cache_key, None) is not None:
            clear_results(st.session_state, tool)
        return None
    sig = signature(files)
    previous = st.session_state.get(cache_key)
    if previous is None or previous['signature'] != sig:
        try:
            packet = dict(data=load_files(files, loader), signature=sig, hashes=content_hashes(files))
        except Exception as exc:
            st.session_state.pop(cache_key, None)
            clear_results(st.session_state, tool)
            st.error(str(exc))
            return None
        st.session_state[cache_key] = packet
        clear_results(st.session_state, tool)
    packet = st.session_state[cache_key]
    data = packet['data']
    st.caption(f'{len(data) if isinstance(data, list) else len(data.X):,} spectra')
    return packet


def label_controls(tool, role, packet):
    data = packet['data']
    key = f'{tool}_{role}_{packet["signature"][:16]}'
    state_key = key + '_labels'
    if state_key not in st.session_state:
        st.session_state[state_key] = dict(labels=[''] * len(data.X), groups=list(data.groups), revision=0)
    state = st.session_state[state_key]
    with st.expander('TRAIN Label (필수)' if role == 'train' else 'TEST 정답 Label (선택)', expanded=role == 'train'):
        by_source = {}
        for source, label in zip(data.sources, state['labels']):
            entry = by_source.setdefault(source, dict(count=0, labels=set()))
            entry['count'] += 1
            entry['labels'].add(label)
        rows = [dict(file=name, spectra=entry['count'],
                     label=next(iter(entry['labels'])) if len(entry['labels']) == 1 else '')
                for name, entry in by_source.items()]
        with st.form(key=key + '_file_labels_form'):
            table = st.data_editor(pd.DataFrame(rows), hide_index=True, width='stretch', height=min(200, 38+35*len(rows)),
                disabled=['file', 'spectra'], column_config={'file': '파일', 'spectra': 'Spectrum 수', 'label': 'Label'},
                key=f'{key}_files_{state["revision"]}')
            apply_files = st.form_submit_button('파일 Label 한 번에 적용')
        if apply_files:
            before = {r['file']: r['label'] for r in rows}
            updates = {r['file']: str(r['label']).strip() for r in table.fillna('').to_dict('records')
                       if str(r['label']).strip() != before[r['file']]}
            changed_labels = [updates.get(name, old) for name, old in zip(data.sources, state['labels'])]
            if changed_labels != state['labels']:
                state['labels'] = changed_labels
                state['revision'] += 1
                clear_results(st.session_state, tool)
                st.rerun()
        with st.expander('개별 Label · Labeling CSV'):
            pages = max(1, (len(data.X) + 499) // 500)
            page = int(st.number_input('페이지 (500개씩)', 1, pages, 1, key=key + '_page'))
            start, stop = (page-1)*500, min(page*500, len(data.X))
            with st.form(key=key + '_spectrum_labels_form'):
                edited = st.data_editor(pd.DataFrame(dict(sample_id=data.sample_ids[start:stop],
                    label=state['labels'][start:stop])), hide_index=True, width='stretch', height=200,
                    disabled=['sample_id'], key=f'{key}_rows_{page}_{state["revision"]}')
                apply_rows = st.form_submit_button('Spectrum Label 한 번에 적용')
            if apply_rows:
                changed_labels = edited['label'].fillna('').astype(str).str.strip().tolist()
                if changed_labels != state['labels'][start:stop]:
                    state['labels'][start:stop] = changed_labels
                    state['revision'] += 1
                    clear_results(st.session_state, tool)
                    st.rerun()
            ids_snapshot, labels_snapshot = tuple(data.sample_ids), tuple(state['labels'])
            st.download_button('Labeling CSV 저장', data=lambda ids=ids_snapshot, labels=labels_snapshot: csv_bytes(['sample_id', 'label'], zip(ids, labels)),
                file_name=f'{tool}_{role}_labeling.csv', mime='text/csv', on_click='ignore', key=key + '_csv')
            uploaded = st.file_uploader('Labeling CSV', type=['csv'], key=key + '_csv_upload')
            if st.button('Labeling 불러오기', disabled=uploaded is None, key=key + '_csv_apply'):
                try:
                    with tempfile.TemporaryDirectory() as temp:
                        path = Path(temp) / 'labels.csv'
                        path.write_bytes(uploaded.getvalue())
                        labels, _, count = svm_core.read_labels(path, data, state['labels'], state['groups'])
                    state.update(labels=labels, revision=state['revision']+1)
                    clear_results(st.session_state, tool)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
        st.caption(f'Label 지정 {sum(bool(x) for x in state["labels"]):,} / {len(data.X):,}')
    return state


def classifier_config(tool):
    if tool == 'svm':
        section_header('SVM 파라미터',
            '- **Kernel**: 분류 경계를 만드는 방식입니다. rbf는 스펙트럼 사이의 거리를 이용하는 비선형 커널, linear는 선형 경계입니다.\n'
            '- **C**: 오분류·margin 위반의 벌점입니다. 클수록 학습 데이터에 엄격하며 기본값은 1입니다.\n'
            '- **gamma**: RBF 등의 거리 민감도입니다. scale은 정규화 후 TRAIN의 분산을 반영하고, auto는 파수 변수 수의 역수입니다. 양수도 직접 입력할 수 있습니다.\n'
            '- **Balanced class weights**: TRAIN이 적은 클래스의 경계 위반에 더 큰 가중치를 줍니다. gamma와 별개이며 데이터를 복제하지 않습니다.\n'
            '- **정규화**: L2는 스펙트럼별 벡터 길이를 1로 맞춥니다. StandardScaler는 TRAIN의 파수별 평균·표준편차를 구하고 TEST에도 같은 변환을 적용합니다.\n'
            '- **Class당 최대 학습 수**: 같은 Label의 TRAIN에서 최대 이 개수만 중복 없이 무작위 선택합니다. 0은 전체 사용이며 부족한 데이터를 늘리지는 않습니다.',
            key=f'{tool}_parameters_help')
        a, b, c = st.columns(3)
        with a:
            kernel = st.selectbox('Kernel', ['rbf', 'linear', 'poly', 'sigmoid'], key='svm_kernel')
            C = st.number_input('C', min_value=.000001, value=1., format='%.6g', key='svm_C')
        with b:
            gamma = st.text_input('gamma', 'scale', key='svm_gamma')
            balanced = st.checkbox('Balanced class weights', True, key='svm_balanced')
        with c:
            norm = st.selectbox('정규화', ['L2', 'None', 'StandardScaler', 'L2 + StandardScaler'], key='svm_norm')
            cap = st.number_input('Class당 최대 학습 수', min_value=0, value=500, step=100, key='svm_cap')
        return dict(kernel=kernel, C=C, gamma=gamma.strip(), balanced=balanced,
                    normalization=norm, max_per_class=int(cap))
    section_header('k-NN 파라미터',
        '- **k**: 예측할 때 참고할 가까운 TRAIN 스펙트럼의 개수입니다.\n'
        '- **정규화**: L2는 스펙트럼별 세기 배율을, z-score는 TRAIN의 파수별 척도 차이를 조정합니다. TEST에도 TRAIN에서 정한 변환을 적용합니다.',
        key=f'{tool}_parameters_help')
    a, b = st.columns(2)
    k = a.number_input('k', min_value=1, value=5, step=1, key='knn_k')
    norm = b.selectbox('정규화', ['L2 normalize', 'None', 'z-score per wavenumber',
                               'L2 normalize + z-score'], key='knn_norm')
    return dict(k=int(k), normalization=norm)


def prediction_table(result):
    data = result['data']
    frame = pd.DataFrame(dict(sample_id=data.sample_ids, true_label=result['labels'],
        predicted_label=result['predicted'], zero_signal=result['zero']))
    for k in range(min(3, len(result['classes']))):
        indices = result['ranks'][:, k]
        frame[f'top{k+1}_class'] = result['classes'][indices]
        frame[f'top{k+1}_score'] = result['probabilities'][np.arange(len(frame)), indices]
    return frame


def _classifier_zip(result):
    with tempfile.TemporaryDirectory(prefix='rslab_prediction_') as temp:
        folder = svm_core.save_results(temp, result)
        return zip_bytes({p.name: p.read_bytes() for p in folder.iterdir() if p.is_file()})


def svm_class_templates(data, labels, classes, selected_ids):
    """Small, frozen TRAIN-only display summaries from actual selected samples."""
    labels = np.asarray(labels, dtype=str)
    if len(labels) != len(data.X) or len(data.sample_ids) != len(data.X):
        raise ValueError('TRAIN Label / sample ID 수가 일치하지 않습니다.')
    if len(set(data.sample_ids)) != len(data.sample_ids):
        raise ValueError('TRAIN sample ID가 중복되었습니다.')
    selected = set(selected_ids)
    if not selected or not selected.issubset(set(data.sample_ids)):
        raise ValueError('모델의 실제 TRAIN 선택 목록을 확인할 수 없습니다.')
    used = np.asarray([sid in selected for sid in data.sample_ids])
    means, unit_means, counts = [], [], []
    for label in classes:
        indices = np.flatnonzero(used & (labels == label))
        if not len(indices):
            raise ValueError(f'{label}: 비교용 TRAIN spectrum이 없습니다.')
        total = np.zeros(len(data.axis)); unit_total = np.zeros(len(data.axis))
        for start in range(0, len(indices), 256):
            block = np.asarray(data.X[indices[start:start+256]], dtype=float)
            norms = np.linalg.norm(block, axis=1)
            if not np.isfinite(block).all() or np.any(norms == 0):
                raise ValueError('비교용 TRAIN spectrum에 0 / NaN / Inf가 있습니다.')
            total += block.sum(axis=0)
            unit_total += (block/norms[:, None]).sum(axis=0)
        means.append(total/len(indices)); unit_means.append(unit_total/len(indices)); counts.append(len(indices))
    return dict(axis=np.array(data.axis, copy=True), classes=list(map(str, classes)),
                raw_means=np.asarray(means), unit_means=np.asarray(unit_means), counts=counts,
                method='Per-class mean of actual selected TRAIN spectra; L2 view averages per-spectrum L2-normalized TRAIN rows.',
                patch=SVM_VIEW_PATCH)


def prediction_row(event, count):
    selected = (event or {}).get('selection', {}).get('rows', [])
    if not selected:
        return None
    row = selected[0]
    return int(row) if isinstance(row, (int, np.integer)) and not isinstance(row, bool) and 0 <= row < count else None


def svm_overlay_data(result, row, normalization='L2'):
    if not 0 <= row < len(result['data'].X):
        raise ValueError('유효하지 않은 TEST 행입니다.')
    templates = result.get('comparison_templates')
    if templates is None:
        raise ValueError('이 결과에는 학습 대표 spectrum이 없습니다. SVM을 다시 학습하고 TEST 예측을 실행하세요.')
    svm_core.match_axis(result['data'].axis, templates['axis'])
    top_index = int(result['ranks'][row, 0])
    label = str(result['classes'][top_index])
    if label not in templates['classes']:
        raise ValueError('예측 클래스의 학습 대표 spectrum이 없습니다. 다시 학습하세요.')
    index = templates['classes'].index(label)
    observed = np.array(result['data'].X[row], dtype=float, copy=True)
    if normalization == 'L2':
        reference = np.array(templates['unit_means'][index], copy=True)
        for values in (observed, reference):
            norm = np.linalg.norm(values)
            if norm > 0:
                values /= norm
    elif normalization == 'Original':
        reference = np.array(templates['raw_means'][index], copy=True)
    else:
        raise ValueError('그래프 정규화는 L2 또는 Original을 선택하세요.')
    return dict(axis=np.asarray(templates['axis']), observed=observed, reference=reference,
                sample_id=result['data'].sample_ids[row], true_label=result['labels'][row],
                top_class=label, top_score=float(result['probabilities'][row,top_index]),
                count=int(templates['counts'][index]), normalization=normalization,
                zero=bool(result['zero'][row]))


def _plot_name_defaults(result, tool):
    if tool == 'nnls':
        tests = [f'{str(t.source).replace(chr(92), "/").rsplit("/", 1)[-1]} · {t.name}' for t in result['tests']]
        names = result.get('reference_plot_defaults', list(map(str, result['names'])))
        return dict(references=list(names), tests=tests)
    data = result['data']
    tests = [str(label) if str(label).strip() else
        f'{str(source).replace(chr(92), "/").rsplit("/", 1)[-1]} · {name}'
        for label, source, name in zip(result['labels'], data.sources, data.names)]
    return dict(tests=tests)


def _plot_name_editor(result, tool):
    defaults = _plot_name_defaults(result, tool)
    aliases = result.setdefault('plot_display_names', {k: list(v) for k, v in defaults.items()})
    if tool == 'nnls':
        # Upgrade untouched defaults in existing results; preserve plot-only edits.
        for i, original in enumerate(result['names']):
            if i < len(aliases['references']) and aliases['references'][i] == str(original):
                aliases['references'][i] = defaults['references'][i]
    view_id = result.setdefault('prediction_view_id', uuid.uuid4().hex)
    with st.expander('그림에 표시할 이름 편집'):
        st.caption('표시 이름만 수정합니다. 파일명·학습 Label·정답·계수·예측은 유지됩니다. 여러 이름을 고친 뒤 한 번에 적용하세요. 페이지를 바꾸기 전 적용하세요.')
        slices = {}
        for role, names in aliases.items():
            page = int(st.number_input(('Reference' if role == 'references' else 'TEST')+' 이름 페이지',
                min_value=1, max_value=max(1, (len(names)+99)//100), value=1,
                key=f'{tool}_plot_page_{view_id}_{role}'))
            start = (page-1)*100
            slices[role] = (start, min(start+100, len(names)))
        with st.form(f'{tool}_plot_names_{view_id}'):
            edited = {}
            for role, (start, stop) in slices.items():
                frame = pd.DataFrame([dict(number=i+1, original=defaults[role][i], display_name=aliases[role][i])
                    for i in range(start, stop)])
                st.caption('Reference 가로축·범례' if role == 'references' else 'TEST 제목·범례·행 이름')
                edited[role] = st.data_editor(frame, hide_index=True, width='stretch',
                    disabled=['number', 'original'], num_rows='fixed',
                    height=min(330, 38+35*len(frame)),
                    column_config={'number':'번호', 'original':'원래 이름 (유지)', 'display_name':'그림 표시 이름'},
                    key=f'{tool}_plot_names_table_{view_id}_{role}_{start}')
            if st.form_submit_button('그림 이름 일괄 적용'):
                for role, frame in edited.items():
                    start, stop = slices[role]
                    for offset, value in enumerate(frame['display_name'].tolist()):
                        i = start+offset
                        aliases[role][i] = str(value).strip() if pd.notna(value) and str(value).strip() else defaults[role][i]
                st.success('그림 표시 이름을 적용했습니다.')
    return aliases


def _svm_probability_figure(result, indices, names):
    values = np.asarray(result['probabilities'])[indices, :]
    figure, axis = plt.subplots(figsize=(max(7., min(18., len(result['classes'])*.65)),
        max(3., len(indices)*.30+1.5)), dpi=300)
    image = axis.imshow(values, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    axis.set_xticks(range(len(result['classes'])), list(map(str, result['classes'])), rotation=40, ha='right', fontsize=8)
    axis.set_yticks(range(len(indices)), [names[i] for i in indices], fontsize=8)
    for text in axis.get_xticklabels()+axis.get_yticklabels(): nnls_visualization.plot_text(text)
    if values.size <= 500:
        for i in range(len(indices)):
            for j in range(values.shape[1]):
                axis.text(j, i, f'{values[i,j]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if values[i,j] > .55 else '#253649')
    axis.set(xlabel='TRAIN class', ylabel='TEST', title='SVM prediction probability matrix')
    figure.colorbar(image, ax=axis, label='Predicted class probability')
    figure.tight_layout()
    return figure


def _svm_prediction_matrices(result, aliases):
    section_header('Prediction matrix', 'TEST × 학습 클래스 표는 원래 SVM 예측 확률(0–1)입니다. 정답 Label 없이도 표시됩니다. '
        '보류·수동 확정 전 값이며 혼합물 조성비가 아닙니다. 정답 × 예측 혼동행렬은 정답이 있는 TEST만 집계합니다. '
        '많은 TEST는 30개씩 나눠 표시하며 그림 이름은 위에서 편집할 수 있습니다.')
    tabs = st.tabs(['TEST × class 확률', '정답 × 예측 혼동행렬'])
    view_id = result['prediction_view_id']
    with tabs[0]:
        total = len(result['probabilities'])
        if total:
            page = int(st.number_input('Prediction matrix 페이지 (30 TEST씩)', min_value=1,
                max_value=max(1, (total+29)//30), value=1, key='svm_matrix_page_'+view_id))
            indices = list(range((page-1)*30, min(page*30, total)))
            names = aliases['tests']
            token = (view_id, page, tuple(names[i] for i in indices))
            png = cached_png('svm_probability_matrix', token,
                lambda: _svm_probability_figure(result, indices, names))
            st.image(png, width='stretch')
            st.download_button('확률 matrix PNG 저장 · 300 dpi', data=png,
                file_name=f'SVM_prediction_matrix_page_{page}_300dpi.png', mime='image/png',
                key='svm_probability_png', on_click='ignore')
    with tabs[1]:
        if result.get('matrix') is not None:
            png = cached_png('svm_matrix', view_id, lambda: _classification_figure(result))
            st.image(png, width=600)
            st.download_button('혼동행렬 PNG 저장 · 300 dpi', data=png,
                file_name='SVM_confusion_matrix_300dpi.png', mime='image/png',
                key='svm_confusion_png', on_click='ignore')
        else:
            st.caption('TEST 정답 Label이 없어 혼동행렬은 계산하지 않습니다. 위 확률 matrix는 사용할 수 있습니다.')


def svm_overlay_figure(data):
    figure, axis = plt.subplots(figsize=(12.3, 3.2), dpi=300)
    for values, label, color in [(data['observed'], data.get('display_name', 'Selected TEST'), '#2878b5'),
                                  (data['reference'], f"{data['top_class']} · TRAIN mean (n={data['count']})", '#e38a1d')]:
        x, y = broken_line(data['axis'], values)
        axis.plot(x, y, lw=1., alpha=.9, color=color, label=label)
    axis.set(xlabel='Raman shift (cm$^{-1}$)',
             ylabel='L2-normalized intensity' if data['normalization'] == 'L2' else 'Intensity',
             title=data.get('display_name', 'Selected TEST')+' vs '+data['top_class'])
    nnls_visualization.plot_text(axis.title)
    for text in axis.legend(fontsize=8).get_texts(): nnls_visualization.plot_text(text)
    figure.tight_layout()
    return figure


def _svm_prediction_overlay(result, row):
    if row is None:
        st.caption('스펙트럼 비교: 예측 결과표에서 한 행을 선택하세요.')
        return
    section_header('선택 스펙트럼 비교',
        '실제 학습에 사용된 Top-1 클래스 TRAIN의 평균과 비교합니다. '
        'L2 표시는 각 TRAIN을 L2 정규화한 뒤 평균해 다시 정규화합니다. '
        'Original은 원래 세기를 표시합니다. 이 선택은 비교 그림에만 적용되며 학습 모델과 예측값은 바뀌지 않습니다. '
        'SVM 판정은 학습한 결정 경계에 기반하며, 이 평균은 시각적 확인용입니다.')
    normalization = st.radio('비교 그래프 정규화', ['L2', 'Original'], horizontal=True,
        format_func=lambda value: 'L2 · 모양 비교' if value == 'L2' else '원래 세기', key='svm_overlay_norm')
    try:
        data = svm_overlay_data(result, row, normalization)
    except ValueError as exc:
        st.info(str(exc))
        return
    st.caption(f"선택 TEST: {data['sample_id']} · True: {data['true_label'] or '(미지정)'} · "
               f"Top-1: {data['top_class']} · score: {data['top_score']:.4f}")
    st.markdown(f"**예측 1순위 물질: {data['top_class']}** · 예측 확률 {data['top_score']:.1%}")
    st.caption(f"비교 곡선: {data['top_class']}의 실제 학습 스펙트럼 {data['count']:,}개 평균. Top-1은 SVM이 가장 높은 확률로 예측한 학습 클래스입니다.")
    if data['zero']:
        st.warning('선택한 TEST는 0 spectrum입니다. 이 예측을 신뢰하지 마세요.')
    if 'prediction_view_id' not in result:
        result['prediction_view_id'] = uuid.uuid4().hex
    data['display_name'] = result.get('plot_display_names', _plot_name_defaults(result, 'svm'))['tests'][row]
    token = (result['prediction_view_id'], int(row), normalization, data['display_name'])
    png = cached_png('svm_overlay', token, lambda: svm_overlay_figure(data))
    st.image(png, width='stretch')
    st.download_button('선택 TEST 비교 PNG 저장 · 300 dpi', data=png,
        file_name=f'SVM_TEST_{row+1}_comparison_300dpi.png', mime='image/png', key='svm_overlay_png', on_click='ignore')


def _classification_figure(result):
    values, names = result['matrix'], result['matrix_labels']
    fig, ax = plt.subplots(figsize=(4.5, 3.5), dpi=300)
    ax.imshow(values, cmap='Blues')
    ax.set_xticks(range(len(names)), names, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set(xlabel='Predicted', ylabel='True')
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, str(values[i, j]), ha='center', va='center', fontsize=7,
                    color='white' if values[i, j] > values.max()/2 else 'black')
    fig.tight_layout()
    return fig


def _svm_review_panel(result):
    aliases = _plot_name_editor(result, 'svm')
    _svm_prediction_matrices(result, aliases)
    section_header('SVM · 보류 후보 검토',
        '기준을 하나라도 충족하지 못하면 보류 후보로 둡니다. Mapping도 각 spectrum별로 검사합니다.\n\n'
        '- **Top-1 확률**: 학습 클래스 중 최고 예측 확률의 하한입니다.\n'
        '- **1·2위 차이**: 최고 확률에서 두 번째 확률을 뺀 값의 하한입니다. 작으면 두 클래스 사이에서 모호합니다.\n'
        '- **Pearson**: 선택 시 Top-1 클래스의 실제 TRAIN을 L2 정규화해 평균한 곡선과 비교합니다. 완전 일치를 요구하지 않습니다.\n\n'
        '초기값 0.40 / 0.04는 조절을 위한 시작값입니다. Pearson은 기본 OFF이며 켜면 초기값 0.80입니다. '
        '학습에 없는 물질도 높은 확률을 받을 수 있습니다. 자동 통과는 실험자 확정과 구별됩니다. '
        '확정할 근거가 없으면 보류로 남겨 다른 분석에 사용하세요. 기준을 바꿔도 수동 판단은 유지됩니다. '
        '검토 OFF에서는 원래 SVM 예측을 사용하며, 수동 판단은 저장해 두되 적용하지 않습니다.', key='svm_review_help')
    enabled = st.checkbox('SVM 보류 기준 사용', True, key='svm_review_enabled')
    a, b, c, d = st.columns(4)
    probability = a.number_input('Top-1 확률 하한', 0., 1., .40, .01, key='svm_review_probability')
    gap = b.number_input('1·2위 확률 차이 하한', 0., 1., .04, .01, key='svm_review_gap')
    use_pearson = c.checkbox('Pearson 기준도 적용', False, key='svm_review_use_pearson')
    pearson = d.number_input('Pearson 하한', 0., 1., .80, .01,
        disabled=not use_pearson, key='svm_review_pearson')
    config = dict(enabled=enabled, probability=probability, gap=gap, use_pearson=use_pearson, pearson=pearson)
    decisions = result.setdefault('review_decisions', {})
    revision = result.setdefault('review_revision', 0)
    view_id = result.setdefault('prediction_view_id', uuid.uuid4().hex)
    rows = svm_review.review_rows(result, config, decisions)
    held = sum(not row['final_label'] for row in rows)
    confirmed = sum(row['review_status'] == '실험자 확정' for row in rows)
    result['_pipeline_review_summary'] = dict(config=dict(config), revision=revision,
                                             held=held, confirmed=confirmed)
    st.caption(f'전체 {len(rows):,} · 보류 {held:,} · 실험자 확정 {confirmed:,} · '
               f'자동 통과 {sum(row["review_status"] == "자동 통과" for row in rows):,}')
    view = st.selectbox('표시할 결과', ['보류', '전체', '실험자 확정', '자동 통과'], key='svm_review_filter')
    indices = [i for i, row in enumerate(rows) if view == '전체' or
        (view == '보류' and not row['final_label']) or row['review_status'] == view]
    token = signature([(repr((view_id, config, revision, view)), b'')])[:16]
    page = int(st.number_input('검토 페이지', min_value=1, max_value=max(1, (len(indices)+499)//500),
        value=1, key='svm_review_page_'+token))
    visible = indices[(page-1)*500:page*500]
    if visible:
        frame = pd.DataFrame([rows[i] for i in visible])
        event = st.dataframe(frame, hide_index=True, width='stretch', height=min(310, 38+35*len(frame)),
            column_config={'source':'파일', 'spectrum':'Spectrum / 지점', 'true_label':'정답 Label',
                'svm_prediction':'원래 SVM 예측', 'top1_probability':'Top-1 확률',
                'probability_gap':'1·2위 확률 차이', 'top1_train_pearson':'Top-1 TRAIN Pearson',
                'review_candidate':'보류 후보', 'reason':'보류 사유', 'review_status':'검토 상태',
                'final_label':'최종 물질 (빈칸=보류)'},
            on_select='rerun', selection_mode='multi-row', key=f'svm_review_table_{token}_{page}')
        selection = (event or {}).get('selection', {}).get('rows', [])
        selected = [visible[i] for i in selection if 0 <= i < len(visible)]
        current = st.selectbox('비교할 spectrum', visible,
            index=visible.index(selected[0]) if selected else 0,
            format_func=lambda i: f'{rows[i]["source"]} · {rows[i]["spectrum"]}',
            key=f'svm_review_current_{token}_{page}_'+str(selected[:1]))
        _svm_prediction_overlay(result, current)
        a, b, c = st.columns([2, 1, 1])
        classes = list(map(str, result['classes']))
        chosen = a.selectbox('현재 spectrum의 확정 물질', classes,
            index=classes.index(rows[current]['svm_prediction']), key=f'svm_review_label_{view_id}_{current}')
        def apply(targets, label, top1=False):
            for i in targets:
                if label is None: decisions.pop(i, None)
                else: decisions[i] = str(result['predicted'][i]) if top1 else label
            result['review_revision'] += 1
            st.rerun()
        if b.button('현재 항목 확정', disabled=not enabled, key='svm_review_confirm'): apply([current], chosen)
        if c.button('현재 항목 보류', disabled=not enabled, key='svm_review_hold'): apply([current], '')
        with st.expander('다중선택 검토 · 판단 초기화'):
            st.caption(f'현재 페이지 선택 {len(selected):,}개 · 일괄 확정은 각 항목의 원래 Top-1을 사용합니다.')
            a, b, c = st.columns(3)
            if a.button('선택 항목 Top-1 확정', disabled=not enabled or not selected, key='svm_review_bulk_confirm'):
                apply(selected, '', top1=True)
            if b.button('선택 항목 보류', disabled=not enabled or not selected, key='svm_review_bulk_hold'):
                apply(selected, '')
            if c.button('선택 판단 초기화', disabled=not enabled or not selected, key='svm_review_reset'):
                apply(selected, None)
    else:
        st.caption('이 범위에 해당하는 spectrum이 없습니다. 전체 보기에서 다른 항목도 검토할 수 있습니다.')
    snapshot = [dict(row) for row in rows]
    st.download_button('검토 결과 + 보류·통과 스펙트럼 ZIP',
        data=lambda cfg=dict(config), records=snapshot: svm_review.review_zip(result, cfg, records),
        file_name='RSLab_SVM_review.zip', mime='application/zip', key='svm_review_download', on_click='ignore')
    with st.expander('원래 SVM 예측 · 평가 · 다운로드'):
        st.download_button('원래 예측 결과 ZIP', data=lambda: _classifier_zip(result),
            file_name='RSLab_SVM_original_results.zip', key='svm_original_download', on_click='ignore')
        for note in result['scores']['notes']: st.caption(note)
    return config, rows


def _analysis_report_download(tool, result, review_config=None, review_rows=None):
    """Immutable Markdown bytes, cached only for this result and review state."""
    context = st.session_state.get(tool + '_pipeline_context')
    token = hashlib.sha256(json_bytes(dict(version=__version__, context=context,
        review_config=review_config, revision=result.get('review_revision', 0),
        contribution_display=result.get('contribution_display'),
        plot_display_names=result.get('plot_display_names'),
        decisions=sorted(result.get('review_decisions', {}).items())))).hexdigest()
    cached = result.get('_analysis_report_cache')
    if cached is None or cached[0] != token:
        payload = analysis_report.build_markdown(tool, result,
            review_config=review_config, review_rows=review_rows,
            current_context=context, app_version=__version__)
        if isinstance(payload, str): payload = payload.encode('utf-8')
        result['_analysis_report_cache'] = (token, payload)
    else:
        payload = cached[1]
    with st.tabs(['AI 분석 기록 (.md)'])[0]:
        section_header('분석 과정·결과 기록',
            '이 TEST 실행에 실제 사용한 입력·전처리·Blank-gate·모델 파라미터와 결과를 Markdown 한 파일로 저장합니다. '
            'SVM 보류는 다운로드 화면에 적용된 기준과 수동 판단을 반영하며 모든 페이지를 포함합니다. '
            '이력을 알 수 없는 항목은 미확인으로 표시합니다. 원본 intensity 배열은 포함하지 않습니다.',
            key=tool + '_analysis_report_help')
        run_id = str(result.get('report_snapshot', {}).get('run_id') or result.get('prediction_view_id', 'legacy'))[:12]
        st.download_button('분석 과정·결과 Markdown 다운로드', data=payload,
            file_name=f'RSLab_{tool.upper()}_analysis_{run_id}.md', mime='text/markdown; charset=utf-8',
            key=tool + '_analysis_report_download', on_click='ignore')


def classifier_results(tool, result):
    scores = result['scores']
    section_header('예측 결과', '정답 Label이 있으면 정확도와 confusion matrix를 함께 표시합니다. '
        'SVM 결과표의 한 행을 선택하면 TEST와 Top-1 클래스 학습 평균을 비교할 수 있습니다. '
        '점수는 학습 클래스 사이의 추정값이며 농도나 성분 함량이 아닙니다.', key=f'{tool}_prediction_help')
    if tool == 'svm':
        st.caption('아래 Accuracy·F1은 보류·수동 확정 전 SVM 원래 예측의 평가입니다.')
    if 'accuracy' in scores:
        st.caption(f'TEST {scores["test_count"]:,} · 정답 Label {scores["labeled_count"]:,} · '
            f'Accuracy {scores["accuracy"]:.3f} · Macro F1 {scores["macro_f1"]:.3f} · '
            f'Top-2 {scores.get("top_2_accuracy", scores["accuracy"]):.3f}')
    else:
        st.caption(f'TEST {scores["test_count"]:,} · 정답 Label 없음: 예측만 표시')
    if tool == 'svm':
        config, rows = _svm_review_panel(result)
        _analysis_report_download(tool, result, config, rows)
        return
    table, matrix = st.columns([1.8, 1])
    with table:
        if '_prediction_frame' not in result:
            result['_prediction_frame'] = prediction_table(result)
        frame = result['_prediction_frame']
        if tool == 'svm':
            event = st.dataframe(frame, hide_index=True, width='stretch', height=min(310, 38+35*len(frame)),
                on_select='rerun', selection_mode='single-row',
                key=f'svm_predictions_{result.get("prediction_view_id", id(result))}')
            selected_row = prediction_row(event, len(frame))
        else:
            st.dataframe(frame, hide_index=True, width='stretch', height=min(310, 38+35*len(frame)))
        st.download_button('예측 결과 ZIP 다운로드', data=lambda: _classifier_zip(result),
            file_name=f'RSLab_{tool}_results.zip', mime='application/zip',
            key=f'{tool}_download', on_click='ignore')
    with matrix:
        if result['matrix'] is not None:
            if 'prediction_view_id' not in result:
                result['prediction_view_id'] = uuid.uuid4().hex
            st.image(cached_png(tool+'_matrix', result['prediction_view_id'],
                lambda: _classification_figure(result)), width='stretch')
    if tool == 'svm':
        _svm_prediction_overlay(result, selected_row)
    if scores['notes']:
        with st.expander('평가 해석'):
            for note in scores['notes']:
                st.caption(note)
    _analysis_report_download(tool, result)


def _data_mode(tool, pool):
    options = ['전처리 데이터', 'CSV 직접 입력'] if pool is not None else ['CSV 직접 입력']
    section_header('데이터 가져오기',
        '- **전처리 데이터**: 입력파일 탭에서 ML로 보낸 공용 데이터를 배정합니다.\n'
        '- **CSV 직접 입력**: TRAIN/REFERENCE와 TEST 파일을 따로 업로드합니다. 직접 입력 CSV에는 Blank-gate가 자동 적용되지 않습니다.',
        key=f'{tool}_data_mode_help')
    mode = st.radio('데이터 가져오기', options, horizontal=True, key=tool + '_input_mode',
        label_visibility='collapsed')
    if st.session_state.get(tool + '_last_input_mode') != mode:
        clear_results(st.session_state, tool)
        st.session_state[tool + '_last_input_mode'] = mode
    if pool is None:
        st.caption('전처리 데이터 없음 · 입력파일 탭에서 ML로 보내면 공용 데이터를 선택할 수 있습니다.')
    return mode == '전처리 데이터'


def _pool_ready(pool):
    info = pool.provenance.get('blank_gate')
    if info:
        policy = '확정 blank 제외' if info['policy'] == 'exclude_confirmed' else '전체 포함 (blank 포함)'
        st.caption(f"전달 데이터: {policy} · gate {'ON' if info['enabled'] else 'OFF'} · "
                   f"확정 blank {info['confirmed_count']:,} · 제외 {info['removed_count']:,}")
        session = st.session_state.get('session')
        if session is not None and (info['state_signature'] != gate.state_signature(session) or
                info['policy'] != st.session_state.get('bg_ml_policy', info['policy']) or
                info.get('manual_exclusions', []) != [list(v) for v in sorted(session.excluded_pixels)]):
            st.warning('Blank 판정/포함 범위/수동 제외가 변경되었습니다. 입력파일 탭에서 ML로 보내기를 다시 눌러주세요.')
            return False
    return True


def _model_bytes(bundle):
    stream = io.BytesIO()
    joblib.dump(bundle, stream)
    return stream.getvalue()


def _pipeline_context(tool, pooled, pool, train, test, labels, config, blocked=False):
    """Small provenance for the sidebar; spectral arrays never enter this record."""
    assignments = st.session_state.get(tool + '_pool_assignments', {})
    revision = assignments.get('revision') if pooled and assignments.get('pool_signature') == pool.signature else None
    def count(packet):
        if packet is None:
            return 0
        data = packet['data']
        return len(data) if isinstance(data, list) else len(data.X)
    if train is None:
        training_labels = {}
    elif isinstance(train['data'], list):
        # NNLS names carry user labels; changing them changes reference identity.
        training_labels = {str(i): (s.name, s.source) for i, s in enumerate(train['data'])}
    else:
        training_labels = dict(zip(train['data'].sample_ids, labels['labels']))
    context = dict(input_mode='전처리 데이터' if pooled else 'CSV 직접 입력',
        pool_signature=pool.signature if pooled else None, assignment_revision=revision,
        train_signature=train['signature'] if train else None,
        test_signature=test['signature'] if test else None,
        train_count=count(train), test_count=count(test), train_labels=training_labels,
        config=dict(config), blocked=bool(blocked))
    st.session_state[tool + '_pipeline_context'] = context
    return context


def classifier(tool):
    title = 'SVM' if tool == 'svm' else 'k-NN'
    section_header(f'{title} 분류', 'TRAIN은 물질명이 알려진 학습 데이터, TEST는 예측할 데이터입니다. '
        '두 데이터의 전처리와 파수축을 맞추세요. Labeling을 마친 뒤 모델을 학습하고 TEST 예측을 실행합니다.',
        key=f'{tool}_overview_help')
    pool = st.session_state.get('ml_pool')
    pooled = _data_mode(tool, pool)
    if pooled and not _pool_ready(pool):
        _pipeline_context(tool, pooled, pool, None, None, None, {}, blocked=True)
        return
    if pooled:
        train_packet, train_labels, test_packet, test_labels = split_ui.render(tool, pool)
    else:
        a, b = st.columns(2)
        with a:
            train_packet = inputs(tool, 'train', 'TRAIN CSV', svm_core.combine)
            train_labels = label_controls(tool, 'train', train_packet) if train_packet else None
        with b:
            test_packet = inputs(tool, 'test', 'TEST CSV', svm_core.combine)
            test_labels = label_controls(tool, 'test', test_packet) if test_packet else None
    section_header('모델 학습 · TEST 예측', '학습 설정을 정하고 학습 버튼을 누른 뒤 TEST 예측을 실행하세요. '
        '설정이나 TRAIN Label이 바뀌면 다시 학습해야 합니다. TEST 정답 Label은 평가할 때만 필요합니다.',
        key=f'{tool}_training_help')
    settings_panel = st.container(border=True) if tool == 'svm' else st.expander(f'{title} 학습 설정')
    with settings_panel:
        config = classifier_config(tool)
    context = _pipeline_context(tool, pooled, pool, train_packet, test_packet, train_labels, config)
    train_count = len(train_packet['data'].X) if train_packet else 0
    test_count = len(test_packet['data'].X) if test_packet else 0
    st.caption(f'TRAIN {train_count:,} / TEST {test_count:,}')
    a, b = st.columns(2)
    train_ready = train_packet is not None and train_labels is not None and all(train_labels['labels'])
    if a.button(f'{title} 학습', type='primary', disabled=not train_ready,
                key=tool + '_train_button', width='stretch'):
        try:
            with st.spinner(f'{title} 학습 중…'):
                trainer = svm_core.train_model if tool == 'svm' else analysis.train_knn
                bundle = trainer(train_packet['data'], train_labels['labels'], train_labels['groups'], config)
            if tool == 'svm':
                bundle['comparison_templates'] = svm_class_templates(train_packet['data'], train_labels['labels'],
                    bundle['model'].classes_, bundle['metadata']['selected_training_ids'])
            bundle['content_hashes'] = train_packet['hashes']
            bundle['metadata'].update(input_signature=train_packet['signature'], web_app_version=__version__,
                training_labels=dict(zip(train_packet['data'].sample_ids, train_labels['labels'])),
                training_groups=dict(zip(train_packet['data'].sample_ids, train_labels['groups'])))
            if 'provenance' in train_packet:
                bundle['metadata']['spectral_preprocessing'] = train_packet['provenance']
            bundle['report_training_snapshot'] = report_capture.packet_summary(train_packet,
                train_labels, bundle['metadata'].get('selected_training_ids'))
            execution = report_capture.model_execution(bundle) or {}
            if tool == 'svm': execution['sampling_seed'] = svm_core.SEED
            bundle['report_execution_parameters'] = execution
            st.session_state[tool + '_bundle'] = bundle
            clear_results(st.session_state, tool)
            st.success(f'{title} 학습 완료')
        except Exception as exc:
            st.error(str(exc))
    bundle = st.session_state.get(tool + '_bundle')
    if b.button('TEST 예측', type='primary', disabled=bundle is None or test_packet is None,
                key=tool + '_predict_button', width='stretch'):
        try:
            with st.spinner('TEST 예측 중…'):
                result = analysis.predict(bundle, test_packet['data'], test_labels['labels'],
                                          test_labels['groups'], test_packet['hashes'])
            if tool == 'svm' and 'comparison_templates' in bundle:
                result['comparison_templates'] = bundle['comparison_templates']
            result['prediction_view_id'] = uuid.uuid4().hex
            result['pipeline_snapshot'] = dict(context, model_created=bundle['metadata'].get('created'))
            result['report_snapshot'] = report_capture.capture_classifier(tool, bundle,
                test_packet, test_labels, context)
            st.session_state[tool + '_result'] = result
        except Exception as exc:
            clear_results(st.session_state, tool)
            st.error(str(exc))
    if bundle:
        if train_packet:
            meta = bundle['metadata']
            changed = (meta.get('input_signature') != train_packet['signature'] or
                meta.get('training_labels') != dict(zip(train_packet['data'].sample_ids, train_labels['labels'])))
            if changed:
                st.warning('TRAIN 데이터 또는 Label이 변경되었습니다. 현재 모델에 반영하려면 다시 학습하세요.')
        if config != bundle['metadata'].get('config'):
            st.info('설정 변경됨 · 모델을 다시 학습하세요.')
        with st.expander('학습 모델 정보 · 다운로드'):
            st.json({k: v for k, v in bundle['metadata'].items()
                     if k not in ('app_version', 'selected_training_ids', 'training_labels', 'training_groups')})
            st.download_button('학습 모델 저장 (.joblib)', data=lambda: _model_bytes(bundle),
                file_name=f'RSLab_{tool}_model.joblib', key=tool + '_model_download', on_click='ignore')
    if st.session_state.get(tool + '_result'):
        classifier_results(tool, st.session_state[tool + '_result'])


def _labeled_refs(packet, labels):
    """Name reference templates by Label without changing the spectral arrays."""
    if packet is None:
        return None
    spectra = [replace(s, name=label, source=f'{label} | {s.source}') if label else s
               for s, label in zip(packet['data'], labels)]
    return dict(packet, data=spectra, original_sources=[s.source for s in packet['data']],
        reference_labels_by_source={s.source: str(label).strip() for s,label in zip(spectra,labels) if str(label).strip()})


def _reference_plot_defaults(result, reference_packet=None):
    """Attach figure names without changing fitted IDs, templates, or coefficients."""
    if 'reference_plot_defaults' not in result:
        labels = (reference_packet or {}).get('reference_labels_by_source', {})
        templates = result.get('refs', [])
        if len(templates) == len(result['names']):
            result['reference_plot_defaults'] = [labels.get(s.source) or s.name for s in templates]
        else:
            result['reference_plot_defaults'] = list(map(str,result['names']))
    return result['reference_plot_defaults']


def _nnls_zip(result, index, display_config=None, plot_png=None, reconstruction_png=None, plot_names=None):
    spectrum = result['tests'][index]
    grid = result['grid']
    y = np.interp(grid, spectrum.axis, spectrum.y)
    fit = result['norms'][index] * (result['A'] @ result['coeff'][index])
    display_config = dict(display_config or result.get('contribution_display') or
                          dict(min_contribution_pct=5., max_components=3))
    settings = dict(alpha=result['alpha'], policy=result['policy'], strict_axis=result['strict_axis'],
        references=result['names'], grid=grid, similar_pairs=result['similar_pairs'],
        contribution_display=display_config,
        plot_display_names=plot_names or result.get('plot_display_names'),
        display_interpretation='Display-only cutoff/top-K. Full coefficients and reconstruction remain unchanged; no renormalization.',
        interpretation='Normalized-reference fitting coefficients; not concentration or detection probability')
    with tempfile.TemporaryDirectory(prefix='rslab_nnls_') as temp:
        path = Path(temp) / 'contributions.csv'
        nnls_core.export_results(path, result)
        view = nnls_visualization.contribution_view(result, index,
            display_config['min_contribution_pct'], display_config['max_components'])
        files = {'contributions.csv': path.read_bytes(), 'settings.json': json_bytes(settings),
            f'fit_{index+1}.csv': csv_bytes(['Raman shift (cm^-1)', 'test', 'fit', 'residual'], zip(grid, y, fit, y-fit)),
            f'components_{index+1}.csv': csv_bytes(['reference_index','reference','coefficient','contribution_pct','displayed'],
                ((j+1, name, result['coeff'][index,j], view['percentages'][j], bool(view['visible'][j]))
                 for j, name in enumerate(result['names'])))}
        if plot_png is not None: files[f'contribution_{index+1}_300dpi.png'] = plot_png
        if reconstruction_png is not None: files[f'reconstruction_residual_{index+1}_300dpi.png'] = reconstruction_png
        return zip_bytes(files)


def _nnls_reference_names(refs, policy):
    """Avoid recomputing large mapping means just to redraw a names widget."""
    token = (refs['signature'], policy, tuple((s.name, s.source) for s in refs['data']))
    cached = st.session_state.get('nnls_template_names_cache')
    if cached is not None and cached[0] == token:
        return cached[1]
    _, names = nnls_core.reference_templates(refs['data'], policy)
    st.session_state['nnls_template_names_cache'] = (token, names)
    return names


def _nnls_figure(result, index, min_pct=5., max_components=3, reference_names=None, test_name=None):
    return nnls_visualization.contribution_figure(result, index, min_pct, max_components, reference_names, test_name)


def nnls():
    section_header('Sparse NNLS 분석', 'REFERENCE는 기준 스펙트럼, TEST는 분해할 시료입니다. '
        'REFERENCE의 비음수 조합으로 TEST를 설명합니다. 계수와 기여율은 농도나 검출 확률을 직접 의미하지 않습니다.')
    pool = st.session_state.get('ml_pool')
    pooled = _data_mode('nnls', pool)
    if pooled:
        if not _pool_ready(pool):
            _pipeline_context('nnls', pooled, pool, None, None, None, {}, blocked=True)
            return
        ref_rows, ref_labels, test_rows, _ = split_ui.render('nnls', pool)
        refs = _labeled_refs(nnls_from_subset(pool, ref_rows), ref_labels['labels'])
        tests = nnls_from_subset(pool, test_rows)
    else:
        a, b = st.columns(2)
        with a:
            refs = inputs('nnls', 'refs', 'REFERENCE CSV', nnls_core.load_paths)
        with b:
            tests = inputs('nnls', 'test', 'TEST CSV', nnls_core.load_paths)
    section_header('Reference fitting', '사용할 기준 스펙트럼과 설정을 선택하고 fitting을 실행하세요. '
        '재구성과 잔차를 함께 확인하면 기준 스펙트럼으로 설명되지 않는 부분을 볼 수 있습니다.')
    with st.expander('NNLS 설정 · 후보 reference', expanded=True):
        section_header('Fitting 파라미터',
            '- **α**: 희소성 정규화 강도입니다. 0은 일반 NNLS, 커질수록 적은 reference를 사용하는 방향으로 유도합니다.\n'
            '- **Reference 구성**: Mapping을 파일별 평균 기준으로 쓸지, 각 지점을 별도 기준으로 쓸지 선택합니다. 자동은 Mapping만 파일별로 평균합니다.\n'
            '- **동일 파수축만 허용**: 제외 구간이 있는 modified BLaPE에는 이 옵션을 사용하세요. 해제하면 연속된 축만 보간합니다.\n'
            '- **후보 reference**: 이번 fitting에 사용할 기준 스펙트럼을 선택합니다.')
        a, b, c = st.columns([1, 2, 1.4])
        alpha = a.number_input('α (0=일반 NNLS)', min_value=0., value=.01, step=.005,
                               format='%.5f', key='nnls_alpha')
        policy = b.selectbox('Reference 구성', ['자동 (mapping만 파일별 평균)', '파일별 평균', '각 spectrum'], key='nnls_policy')
        strict = c.checkbox('동일 파수축만 허용', True, key='nnls_strict')
        selected = []
        if refs:
            try:
                names = _nnls_reference_names(refs, policy)
                selected = st.multiselect('후보 reference', range(len(names)), default=list(range(len(names))),
                    format_func=lambda i: names[i], key='nnls_candidates_' + signature([(n, b'') for n in names])[:12])
            except Exception as exc:
                st.error(str(exc))
        if not strict:
            st.caption('파수축 보간 모드')
    context = _pipeline_context('nnls', pooled, pool, refs, tests, None,
        dict(alpha=float(alpha), policy=policy, strict_axis=bool(strict), selected=list(selected)))
    if st.button('NNLS fitting 실행', type='primary', disabled=refs is None or tests is None or not selected, key='nnls_fit'):
        try:
            with st.spinner('Reference fitting 중…'):
                result = analysis.fit_nnls(refs['data'], tests['data'], float(alpha), policy, selected, strict)
            _reference_plot_defaults(result,refs)
            result['prediction_view_id'] = uuid.uuid4().hex
            result['pipeline_snapshot'] = dict(context)
            result['report_snapshot'] = report_capture.capture_nnls(refs, tests, context)
            st.session_state.nnls_result = result
        except Exception as exc:
            clear_results(st.session_state, 'nnls')
            st.error(str(exc))
    result = st.session_state.get('nnls_result')
    if result is None:
        return
    _reference_plot_defaults(result,refs)
    section_header('성분 기여도 · 선형 조합',
        '막대는 정규화된 NNLS 계수의 상대 기여율입니다. 농도나 함량이 아닙니다. '
        '가로축은 이번 fitting에 사용한 모든 reference의 원래 순서로 고정하며, TEST를 바꿔도 순서와 색이 유지됩니다.\n\n'
        '**표시 기여율 하한** 이상인 성분에서 **최대 표시 성분 수**만 보여줍니다. 0개는 개수 제한 없음입니다. '
        '기본 5%/3개는 보기 위한 시작값입니다. 생략 후 합계를 100%로 다시 맞추지 않습니다.\n\n'
        '이 설정은 fitting 계수를 바꾸지 않습니다. α는 계산 단계의 희소성 조건이며 최대 성분 수를 보장하지 않습니다. '
        '재구성/잔차와 원본 CSV는 모든 fitting 성분을 사용하고, 성분별 곡선은 표시된 항목만 보여줍니다.')
    a, b = st.columns(2)
    cutoff = float(a.number_input('표시 기여율 하한 (%)', min_value=0., max_value=100., value=5., step=1., key='nnls_view_min_pct'))
    limit = int(b.number_input('최대 표시 성분 수 (0=전체)', min_value=0, value=3, step=1, key='nnls_view_max_components'))
    display_config = dict(min_contribution_pct=cutoff, max_components=limit)
    result['contribution_display'] = dict(display_config)
    rows = []
    for i, spectrum in enumerate(result['tests']):
        rel, rmse, status = result['metrics'][i]
        view = nnls_visualization.contribution_view(result, i, cutoff, limit)
        components = '; '.join(f'{result["names"][j]}: {view["percentages"][j]:.1f}%' for j in view['indices'])
        rows.append(dict(sample=spectrum.name, source=spectrum.source, relative_residual=rel,
            RMSE=rmse, status=status, displayed_components=components or '(표시 기준 충족 없음)',
            omitted_contribution_pct=view['omitted_total']))
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch', height=min(300, 38+35*len(rows)))
    st.caption(f'결과 설정 α={result["alpha"]:g} · {result["policy"]} · 동일 축={result["strict_axis"]}')
    if 'prediction_view_id' not in result: result['prediction_view_id'] = uuid.uuid4().hex
    index = int(st.selectbox('확인할 TEST spectrum', range(len(rows)),
        format_func=lambda i: f'{i+1} · {result["tests"][i].source} · {result["tests"][i].name}',
        key='nnls_plot_index_'+result['prediction_view_id']))
    view = nnls_visualization.contribution_view(result, index, cutoff, limit)
    st.caption(f'표시 {len(view["indices"])}개 / {view["shown_total"]:.1f}% · '
               f'생략 {view["omitted_count"]}개 / {view["omitted_total"]:.1f}% · 모든 reference 축 고정')
    if not view['indices']: st.caption('표시 기준을 충족한 성분이 없습니다. 전체 재구성과 잔차는 아래에 유지됩니다.')
    aliases = _plot_name_editor(result, 'nnls')
    reference_names, test_name = aliases['references'], aliases['tests'][index]
    token = (result['prediction_view_id'], index, cutoff, limit, tuple(reference_names), test_name)
    plot_png = cached_png('nnls_contribution', token,
        lambda: _nnls_figure(result, index, cutoff, limit, reference_names, test_name))
    reconstruction_png = cached_png('nnls_reconstruction', token,
        lambda: nnls_visualization.reconstruction_figure(result, index, cutoff, limit, reference_names, test_name))
    st.image(plot_png, width='stretch')
    st.download_button('기여도 막대그래프 PNG 저장 · 300 dpi', data=plot_png,
        file_name=f'NNLS_contribution_{index+1}_300dpi.png', mime='image/png', key='nnls_contribution_png', on_click='ignore')
    st.image(reconstruction_png, width='stretch')
    st.download_button('재구성·잔차 PNG 저장 · 300 dpi', data=reconstruction_png,
        file_name=f'NNLS_reconstruction_residual_{index+1}_300dpi.png', mime='image/png', key='nnls_reconstruction_png', on_click='ignore')
    with st.expander('고정 reference 순서 · 전체 기여율'):
        st.dataframe(pd.DataFrame([dict(component=j+1, reference=name,
            coefficient=result['coeff'][index, j], contribution_pct=view['percentages'][j],
            displayed=bool(view['visible'][j])) for j, name in enumerate(result['names'])]),
            hide_index=True, width='stretch', height=min(260, 38+35*len(result['names'])))
    if result['similar_pairs']:
        with st.expander('유사한 reference 확인'):
            section_header('유사도 해석', 'Cosine > 0.98인 기준 스펙트럼 쌍입니다. 서로 비슷한 reference는 계수가 나뉠 수 있으므로 '
                '기여율만으로 혼합 여부를 판단하지 말고 fitting과 잔차를 함께 확인하세요.')
            st.dataframe(pd.DataFrame(result['similar_pairs'], columns=['Reference A', 'Reference B', 'Cosine']), hide_index=True)
    st.download_button('NNLS 결과 ZIP 다운로드', data=lambda cfg=dict(display_config), png=plot_png, recon=reconstruction_png, names={k:list(v) for k,v in aliases.items()}, row=index: _nnls_zip(result, row, cfg, png, recon, names),
        file_name='RSLab_NNLS_results.zip', mime='application/zip', key='nnls_download', on_click='ignore')
    _analysis_report_download('nnls', result)
