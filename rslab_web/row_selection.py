"""Packaged checkbox table whose filenames and rows also toggle selection."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import streamlit as st

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOADED_ASSET_SHA256 = {
    name: hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()
          if (Path(__file__).resolve().parent/name).is_file() else ''
    for name in ('row_selection_frontend/index.html', 'row_selection_frontend/selection.js')
}
_component = None


def _get_component():
    global _component
    if _component is None:
        if not all(LOADED_ASSET_SHA256.values()):
            raise ValueError('파일 선택 화면의 구성 파일이 없습니다. row_selection_frontend 폴더의 index.html과 selection.js를 함께 업로드하세요.')
        from streamlit.components.v1 import declare_component
        # Distinct asset paths prevent an older frontend surviving a code update.
        fingerprint = hashlib.sha256(repr(sorted(LOADED_ASSET_SHA256.items())).encode()).hexdigest()[:12]
        _component = declare_component('rslab_row_selection_' + fingerprint,
            path=str(Path(__file__).resolve().parent / 'row_selection_frontend'))
    return _component


def _selection(value, identity, count):
    """Accept only indices tied to this exact page, never a previous view."""
    if not isinstance(value, dict) or value.get('identity') != identity:
        return [], 0
    rows = value.get('rows')
    if not isinstance(rows, list):
        return [], 0
    indices = sorted({i for i in rows if type(i) is int and 0 <= i < count})
    revision = value.get('revision', 0)
    if type(revision) is not int or not 0 <= revision <= 2**53-1:
        revision = 0
    return indices, revision


def _anchor(value, identity, count):
    if not isinstance(value, dict) or value.get('identity') != identity: return None
    anchor = value.get('anchor')
    return anchor if type(anchor) is int and 0 <= anchor < count else None


def _edit_commit(value, identity, count, role_options):
    if not isinstance(value, dict) or value.get('identity') != identity:
        return None
    commit = value.get('edit_commit')
    if not isinstance(commit, dict) or commit.get('identity') != identity:
        return None
    nonce = commit.get('nonce')
    changes = commit.get('changes')
    if type(nonce) is not int or not 1 <= nonce <= 2**53-1 or not isinstance(changes, list):
        return None
    if len(changes) > count:
        return None
    cleaned, seen = [], set()
    for change in changes:
        if not isinstance(change, dict):
            return None
        if not set(change).issubset({'row', 'label', 'set'}):
            return None
        row = change.get('row')
        if type(row) is not int or not 0 <= row < count or row in seen:
            return None
        seen.add(row)
        item = {'row': row}
        for field in ('label', 'set'):
            if field in change:
                if not isinstance(change[field], str):
                    return None
                if field == 'set' and change[field] not in role_options:
                    return None
                item[field] = change[field]
        if len(item) > 1:
            cleaned.append(item)
    return dict(identity=identity, nonce=nonce, changes=cleaned)


def selection_table(frame, *, key, column_config, height=285, editable=False, role_options=None,
                    acknowledged_nonce=0):
    columns = list(map(str, frame.columns))
    records = frame.fillna('').to_dict('records')
    role_options = list(role_options or [])
    payload = json.dumps([key, columns, records, bool(editable), role_options], ensure_ascii=False, sort_keys=True,
                         separators=(',', ':'))
    identity = hashlib.sha256(payload.encode()).hexdigest()
    selected, revision = _selection(st.session_state.get(key), identity, len(records))
    if type(acknowledged_nonce) is not int or not 0 <= acknowledged_nonce <= 2**53-1:
        acknowledged_nonce = 0
    value = _get_component()(rows=records, columns=columns,
        column_labels={name: str(column_config.get(name, name)) for name in columns},
        identity=identity, selected_rows=selected, revision=revision,
        anchor_row=_anchor(st.session_state.get(key), identity, len(records)),
        editable=bool(editable), role_options=role_options,
        acknowledged_nonce=acknowledged_nonce,
        height=max(76, min(int(height), 600)), key=key,
        default=dict(identity=identity, rows=[], revision=0))
    selected, _ = _selection(value, identity, len(records))
    event = {'selection': {'rows': selected}}
    commit = _edit_commit(value, identity, len(records), role_options) if editable else None
    if commit is not None:
        event['edit_commit'] = commit
    return event
