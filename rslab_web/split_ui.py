"""One selection table, one label field, and explicit TRAIN/TEST destinations."""
from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from .common import csv_bytes
from .ui_helpers import section_header
from .row_selection import selection_table

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
from .workflow import (apply_selection, assignment_packets, assignment_rows,
                       clear_results, import_assignments, new_assignments, copy_assignments)


def _selection_rows(event):
    if isinstance(event, dict):
        return event.get('selection', {}).get('rows', [])
    return list(event.selection.rows) if event is not None else []


def _apply_table_edits(pool, state, visible, changes, train_name='TRAIN'):
    """Commit only edited cells, atomically, across files or individual spectra."""
    size = len(pool.data.X)
    if (state.get('pool_signature') != pool.signature or len(state['roles']) != size
            or len(state['labels']) != size or not isinstance(changes, list)):
        raise ValueError('현재 데이터와 표 편집 내용이 일치하지 않습니다.')
    roles, labels = list(state['roles']), list(state['labels'])
    seen, touched = set(), set()
    for change in changes:
        if not isinstance(change, dict) or set(change)-{'row', 'label', 'set'}:
            raise ValueError('수정할 수 없는 표 항목입니다.')
        row = change.get('row')
        if type(row) is not int or not 0 <= row < len(visible) or row in seen:
            raise ValueError('표의 행 번호가 유효하지 않거나 중복되었습니다.')
        seen.add(row)
        if any(not isinstance(change[field], str) for field in ('label', 'set') if field in change):
            raise ValueError('물질명과 배정은 문자열이어야 합니다.')
        destination = change.get('set')
        if destination == 'REFERENCE':
            if train_name != 'REFERENCE':
                raise ValueError('REFERENCE는 NNLS에서 사용하세요.')
            destination = 'TRAIN'
        if destination is not None and destination not in ('TRAIN', 'TEST', '미지정', '제외'):
            raise ValueError('배정은 TRAIN/REFERENCE, TEST, 미지정, 제외 중 선택하세요.')
        for i in visible[row]['_indices']:
            if type(i) is not int or not 0 <= i < size:
                raise ValueError('원본 spectrum 인덱스가 유효하지 않습니다.')
            if destination is not None:
                roles[i] = destination
            if 'label' in change:
                labels[i] = change['label'].strip()
            touched.add(i)
    changed = sum(roles[i] != state['roles'][i] or labels[i] != state['labels'][i] for i in touched)
    if changed:
        state['roles'], state['labels'] = roles, labels
        state['revision'] += 1
    return changed


def _csv_settings(tool, pool, state, train_name):
    with st.expander('Labeling 설정 저장 · 불러오기'):
        section_header('Labeling 설정',
            'Labeling CSV에는 sample_id(식별자), set(배정), label(물질명)만 저장됩니다. '
            '스펙트럼 값은 포함하지 않습니다. 다른 분류 탭의 Labeling을 복사할 수도 있습니다.',
            key=f'{tool}_labeling_csv_help')
        left, right = st.columns(2)
        with left:
            snapshot = (tuple(pool.data.sample_ids),
                tuple(train_name if r == 'TRAIN' else r for r in state['roles']), tuple(state['labels']))
            st.download_button('Labeling CSV 저장', data=lambda rows=snapshot: csv_bytes(
                ['sample_id', 'set', 'label'], zip(*rows)),
                file_name=f'{tool}_labeling.csv', mime='text/csv', key=f'{tool}_labeling_download',
                on_click='ignore')
        with right:
            uploaded = st.file_uploader('Labeling CSV', type=['csv'], key=f'{tool}_labeling_upload')
            if st.button('Labeling 불러오기', disabled=uploaded is None, key=f'{tool}_labeling_import'):
                try:
                    payload = uploaded.getvalue()
                    try:
                        text = payload.decode('utf-8-sig')
                    except UnicodeDecodeError:
                        text = payload.decode('cp949')
                    # Older files may contain group; user-edited grouping is no longer used.
                    rows = [{k: v for k, v in row.items() if k in ('sample_id', 'set', 'label')}
                            for row in csv.DictReader(io.StringIO(text))]
                    import_assignments(pool, state, rows)
                    clear_results(st.session_state, tool)
                    st.rerun()
                except (ValueError, UnicodeError, csv.Error, AttributeError) as exc:
                    st.error(str(exc))


def _copy_from_model(tool, pool, state):
    names = {'svm':'SVM','knn':'k-NN','nnls':'NNLS'}
    available = [other for other in names if other != tool
        and st.session_state.get(f'{other}_pool_assignments',{}).get('pool_signature') == pool.signature]
    with st.expander('다른 모델의 Label · 배정 가져오기'):
        st.caption('선택한 모델의 현재 Label과 배정을 복사합니다. TRAIN ↔ NNLS REFERENCE, TEST ↔ TEST로 대응합니다. '
            '버튼을 누를 때만 적용하며, 복사 후 각 모델에서 따로 수정할 수 있습니다. 학습 모델이나 예측 결과는 복사하지 않습니다.')
        if not available:
            st.caption('다른 모델에서 같은 공용 데이터에 Label/배정을 저장하면 가져올 수 있습니다.')
            return
        a,b,c = st.columns([1,1.5,1])
        source = a.selectbox('가져올 모델',available,format_func=lambda v:names[v],key=f'{tool}_copy_source')
        only_empty = b.checkbox('현재 미지정 항목만 채우기',False,key=f'{tool}_copy_unassigned')
        if c.button('현재 모델에 복사',key=f'{tool}_copy_labeling'):
            try:
                previous_train = [(i,label) for i,(role,label) in enumerate(zip(state['roles'],state['labels'])) if role == 'TRAIN']
                changed = copy_assignments(pool,st.session_state[f'{source}_pool_assignments'],state,only_empty)
                if changed:
                    clear_results(st.session_state,tool)
                    current_train = [(i,label) for i,(role,label) in enumerate(zip(state['roles'],state['labels'])) if role == 'TRAIN']
                    if current_train != previous_train: st.session_state.pop(f'{tool}_bundle',None)
                st.session_state[f'{tool}_assign_notice'] = f'{names[source]} → {names[tool]} · {changed:,} spectra의 Label/배정을 복사했습니다.'
                st.rerun()
            except ValueError as exc: st.error(str(exc))


def render(tool, pool):
    train_name = 'REFERENCE' if tool == 'nnls' else 'TRAIN'
    if st.session_state.pop(f'{tool}_clear_assign_label', False):
        # Clear only before the widget is created on the next run.
        st.session_state[f'{tool}_assign_label'] = ''
    state_key = f'{tool}_pool_assignments'
    if state_key not in st.session_state or st.session_state[state_key]['pool_signature'] != pool.signature:
        st.session_state[state_key] = new_assignments(pool)
        clear_results(st.session_state, tool)
    state = st.session_state[state_key]
    _copy_from_model(tool,pool,state)
    section_header('1 · 데이터 선택 · Labeling', '표의 **물질명(Label)**과 **배정**을 여러 행에 직접 입력한 뒤 '
        '**표 변경사항 한 번에 적용**을 한 번 누르세요. 입력 중에는 서버에 적용하지 않습니다. '
        '파일 단위의 Label은 그 파일의 모든 spectrum에 적용하고, Spectrum 단위는 해당 지점만 바꿉니다. '
        '수정하지 않은 칸은 유지하며 Label을 지워 적용하면 기존 Label도 지웁니다. '
        '다른 페이지·검색·필터로 이동하기 전에 적용하세요.\n\n'
        '체크박스 또는 파일명·행을 클릭해 선택하거나 해제하세요. '
        '클릭을 반복하면 여러 행이 유지되며 Ctrl/Command 클릭도 같습니다. Shift 클릭은 연속 범위를 선택합니다. '
        '같은 Label이나 배정을 일괄 적용하려면 아래 선택 항목 일괄 배정을 사용할 수도 있습니다.\n\n'
        '- **선택 단위**: 같은 물질의 파일을 함께 배정하려면 파일, Mapping 지점별로 다르게 배정하려면 Spectrum을 선택하세요. 파일 선택은 해당 파일의 모든 지점에 적용됩니다.\n'
        '- **배정 상태 필터**: 표에 표시할 데이터만 거릅니다. 필터만 바꿔서는 배정이 바뀌지 않습니다.\n'
        '- **파일명 · 물질명 검색**: 파일명이나 기존 물질명의 일부로 검색합니다. 한 페이지는 최대 500행입니다.',
        key=f'{tool}_selection_help')
    a, b, c, d = st.columns([1, 1, 2, .9])
    unit = a.selectbox('선택 단위', ['파일', 'Spectrum'], key=f'{tool}_assign_unit')
    display_roles = ['전체', '미지정', train_name, 'TEST', '제외']
    view_role = b.selectbox('배정 상태 필터', display_roles, key=f'{tool}_assign_filter')
    role = 'TRAIN' if view_role == 'REFERENCE' else view_role
    query = c.text_input('파일명 · 물질명 검색', '', key=f'{tool}_assign_query')
    cache_token = (pool.signature, state['revision'], unit, role, query)
    cached = st.session_state.get(f'{tool}_assignment_rows_cache')
    if cached is None or cached[0] != cache_token:
        rows = assignment_rows(pool, state, unit, role, query)
        st.session_state[f'{tool}_assignment_rows_cache'] = (cache_token, rows)
    else:
        rows = cached[1]
    token = hashlib.sha256(repr((pool.signature, unit, role, query, state['revision'])).encode()).hexdigest()[:16]
    pages = max(1, (len(rows) + 499) // 500)
    page = int(d.number_input('페이지', min_value=1, max_value=pages, value=1,
                              step=1, key=f'{tool}_assign_page_{token}'))
    visible = rows[(page-1)*500:page*500]
    columns = ['file', 'spectra', 'set', 'label'] if unit == '파일' else ['file', 'spectrum', 'set', 'label']
    frame = pd.DataFrame([{name: row[name] for name in columns} for row in visible], columns=columns)
    frame['set'] = frame['set'].replace({'TRAIN': train_name})
    table_key = f'{tool}_assign_table_{token}_{page}'
    previous_commit = st.session_state.get(f'{tool}_table_commit_applied')
    acknowledged_nonce = previous_commit[2] if previous_commit and previous_commit[0] == table_key else 0
    event = selection_table(frame, height=min(350, 38+35*max(1, len(frame))),
        column_config={'file': '파일', 'spectra': 'Spectrum 수', 'spectrum': 'Spectrum',
                       'set': '현재 배정', 'label': '물질명 (Label)'},
        key=table_key, editable=True, role_options=display_roles[1:], acknowledged_nonce=acknowledged_nonce)
    commit = (event or {}).get('edit_commit')
    if commit:
        receipt = (table_key, commit['identity'], commit['nonce'])
        if previous_commit is None or previous_commit[1:] != receipt[1:]:
            try:
                changed = _apply_table_edits(pool, state, visible, commit['changes'], train_name)
                st.session_state[f'{tool}_table_commit_applied'] = receipt
                if changed:
                    clear_results(st.session_state, tool)
                    st.session_state[f'{tool}_assign_notice'] = f'{changed:,} spectra · 표의 Label/배정을 한 번에 저장했습니다.'
                # A no-op (e.g. trimmed whitespace) still acknowledges the UI
                # without changing assignments, models or their revision.
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    selected_count = len(_selection_rows(event))
    st.caption(f'검색 결과 {len(rows):,} {unit} · {page}/{pages} 페이지 · 선택 {selected_count:,}행')
    st.caption('범위 선택: 첫 파일 클릭 → Shift를 누른 채 마지막 파일 클릭 → 아래 TRAIN / TEST / REFERENCE 일괄 배정. 선택 범위는 현재 페이지입니다.')
    section_header('2 · 선택 항목 일괄 배정',
        ('REFERENCE는 기준 스펙트럼, TEST는 분해할 시료입니다. ' if tool == 'nnls' else
         'TRAIN은 물질명이 알려진 학습 데이터, TEST는 예측할 데이터입니다. ')
        + 'TEST 정답 물질명은 평가할 때만 필요하므로 비워 두어도 됩니다.\n\n'
          '- **적용 범위**: 선택한 행은 현재 페이지에서 고른 행입니다. 검색 결과 전체는 다른 페이지를 포함한 모든 검색 결과에 적용합니다.\n'
          '- **물질명 (Label)**: 적용 대상 전체에 같은 물질명을 지정합니다. 빈칸이면 기존 값을 유지합니다. 서로 다른 물질명은 위 표에 직접 입력하고 한 번에 적용하세요.\n'
          '- **배정 버튼**: 물질명과 배정을 함께 저장합니다. 배정 해제와 제외는 기존 Label을 유지합니다. 제외는 현재 모델의 학습/예측 대상에서 빼며 원본 데이터는 삭제하지 않습니다.',
        key=f'{tool}_assignment_help')
    a, b = st.columns([1, 2])
    scope = a.radio('적용 범위', ['선택한 행', '검색 결과 전체'], horizontal=True,
                     key=f'{tool}_assign_scope')
    label = b.text_input('물질명 (Label)', '', placeholder='예: alizarin · 빈칸이면 기존 값 유지',
                          key=f'{tool}_assign_label')
    selected = _selection_rows(event)
    chosen_rows = rows if scope == '검색 결과 전체' else [visible[i] for i in selected if 0 <= i < len(visible)]
    indices = [i for row in chosen_rows for i in row['_indices']]
    st.caption(f'적용 대상: {len(chosen_rows):,} {unit} / {len(indices):,} spectra'
               + (' · 모든 페이지 포함' if scope == '검색 결과 전체' else ''))
    missing_labels = (sum(not str(state['labels'][i]).strip() for i in indices)
                      if not label.strip() and tool != 'nnls' else 0)
    if missing_labels:
        st.info(f'TRAIN으로 먼저 배정할 수 있습니다. 학습 전 물질명을 입력하세요 · Label 미지정 {missing_labels:,}개.')
    a, b, c, d = st.columns(4)
    for column, name, destination in [(a, 'REFERENCE로 배정' if tool == 'nnls' else 'TRAIN으로 배정', 'TRAIN'),
                                      (b, 'TEST로 배정', 'TEST'), (c, '배정 해제', '미지정'),
                                      (d, '선택 항목 제외', '제외')]:
        if column.button(name, key=f'{tool}_assign_{destination}',
                disabled=not indices, width='stretch'):
            try:
                excluded_training = destination == '제외' and any(state['roles'][i] == 'TRAIN' for i in indices)
                count = apply_selection(pool, state, indices, destination, '' if destination in ('미지정','제외') else label)
                clear_results(st.session_state, tool)
                if excluded_training: st.session_state.pop(f'{tool}_bundle',None)
                st.session_state[f'{tool}_clear_assign_label'] = True
                st.session_state[f'{tool}_assign_notice'] = f'{count:,} spectra → {train_name if destination == "TRAIN" else destination}'
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    if st.session_state.get(f'{tool}_assign_notice'):
        st.success(st.session_state.pop(f'{tool}_assign_notice'))
    _csv_settings(tool, pool, state, train_name)

    # The committed result is deliberately placed below all editing controls.
    counts = Counter(state['roles'])
    section_header('3 · 배정 결과', '버튼으로 저장된 배정 현황입니다. '
        + ('REFERENCE는 기준 스펙트럼으로 사용됩니다. 아래에서 fitting을 실행하세요.' if tool == 'nnls' else
           'TRAIN에는 모든 물질명이 필요합니다. 배정 후 아래에서 학습·예측을 실행하세요.'),
        key=f'{tool}_assignment_result_help')
    st.caption(f'{train_name} {counts["TRAIN"]:,} · TEST {counts["TEST"]:,} · '
               f'미지정 {counts["미지정"]:,} · 제외 {counts["제외"]:,} spectra')
    summaries = Counter((label or '(Label 없음)', role) for label, role in zip(state['labels'], state['roles'])
                        if role in ('TRAIN', 'TEST'))
    if summaries:
        labels = sorted({label for label, _ in summaries})
        summary = pd.DataFrame([{'Label': label, train_name: summaries[(label, 'TRAIN')],
                                'TEST': summaries[(label, 'TEST')]} for label in labels])
        st.dataframe(summary, hide_index=True, width='stretch', height=min(210, 38+35*len(summary)))
    train_packet, train_labels, test_packet, test_labels = assignment_packets(pool, state)
    missing = sum(not label for label in train_labels['labels'])
    if missing and tool != 'nnls':
        st.warning(f'TRAIN {missing:,}개에 Label이 없습니다. 위에서 물질명을 입력해 배정하세요.')
    shared_files = ({pool.data.sources[i] for i, r in enumerate(state['roles']) if r == 'TRAIN'} &
                    {pool.data.sources[i] for i, r in enumerate(state['roles']) if r == 'TEST'})
    if shared_files:
        section_header('평가 데이터 분할', '같은 매핑의 지점을 나누어 사용할 수 있습니다. 독립 시편에 대한 성능을 평가하려면 '
            '서로 다른 시편 또는 측정 파일을 TRAIN과 TEST에 배정하세요.', key=f'{tool}_evaluation_split_help')
        st.caption(f'같은 파일의 {train_name}/TEST 분할: {len(shared_files)}개 파일')
    return train_packet, train_labels, test_packet, test_labels
