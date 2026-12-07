"""SVM review rules and exports; never alter classifier predictions or spectra."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .common import csv_bytes, zip_bytes
from .svm_core import match_axis

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DEFAULTS = dict(enabled=True, probability=.80, gap=.15, use_pearson=False, pearson=.80)


def pearson_scores(result):
    if '_review_pearson' in result:
        return result['_review_pearson']
    values = np.full(len(result['predicted']), np.nan)
    templates = result.get('comparison_templates')
    if templates is not None:
        match_axis(result['data'].axis, templates['axis'])
        for c, label in enumerate(templates['classes']):
            indices = np.flatnonzero(np.asarray(result['predicted'], dtype=str) == str(label))
            ref = np.asarray(templates['unit_means'][c], dtype=float)
            ref = ref-ref.mean()
            norm = np.linalg.norm(ref)
            if norm <= np.finfo(float).eps:
                continue
            for start in range(0, len(indices), 256):
                take = indices[start:start+256]
                block = np.array(result['data'].X[take], dtype=float, copy=True)
                block -= block.mean(axis=1, keepdims=True)
                norms = np.linalg.norm(block, axis=1)
                good = np.isfinite(block).all(axis=1) & (norms > np.finfo(float).eps)
                values[take[good]] = np.clip((block[good] @ ref)/(norms[good]*norm), -1., 1.)
    result['_review_pearson'] = values
    return values


def review_rows(result, config, decisions):
    for key in ('probability', 'gap', 'pearson'):
        value = float(config[key])
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('검토 기준은 0–1 범위여야 합니다.')
    probs, ranks = result['probabilities'], result['ranks']
    pearson = pearson_scores(result)
    rows = []
    for i, sid in enumerate(result['data'].sample_ids):
        top = float(probs[i, ranks[i, 0]])
        second = float(probs[i, ranks[i, 1]]) if probs.shape[1] > 1 else 0.
        reasons = []
        if result['zero'][i]: reasons.append('0 신호')
        if not np.isfinite(top) or top < config['probability']: reasons.append('Top-1 확률 미달')
        if not np.isfinite(top-second) or top-second < config['gap']: reasons.append('1·2위 확률 차이 미달')
        if config['use_pearson'] and (not np.isfinite(pearson[i]) or pearson[i] < config['pearson']):
            reasons.append('Pearson 미달/계산 불가')
        suggested = str(result['predicted'][i])
        candidate = bool(reasons) and config['enabled']
        status = '보류' if candidate else '자동 통과'
        final = '' if candidate else suggested
        decision = decisions.get(i)
        if not config['enabled']:
            status = '검토 OFF'
        elif decision is not None:
            if decision == '': status, final = '보류 유지', ''
            elif decision in set(map(str, result['classes'])): status, final = '실험자 확정', decision
            else: raise ValueError('수동 확정 클래스가 현재 모델에 없습니다.')
        rows.append(dict(sample_id=sid, source=result['data'].sources[i],
            spectrum=result['data'].names[i], true_label=result['labels'][i],
            svm_prediction=suggested, top1_probability=top, probability_gap=top-second,
            top1_train_pearson=float(pearson[i]) if np.isfinite(pearson[i]) else None,
            review_candidate=candidate, reason='; '.join(reasons) if config['enabled'] else '',
            review_status=status, final_label=final))
    return rows


def review_zip(result, config, rows):
    columns = list(rows[0])
    files = {'review_decisions.csv': csv_bytes(columns, ([r[k] for k in columns] for r in rows)),
        'review_settings.json': json.dumps(dict(config=config,
            note='Thresholds are review starting values, not validated unknown-detection cutoffs. '
                 'Original SVM predictions and metrics are unchanged; blank final_label means held.'),
            ensure_ascii=False, indent=2).encode('utf-8')}
    for name, indices in [('held', [i for i, r in enumerate(rows) if not r['final_label']]),
                          ('accepted', [i for i, r in enumerate(rows) if r['final_label']])]:
        if indices:
            files[name+'_spectra.csv'] = csv_bytes(['Raman shift (cm^-1)']+
                [result['data'].sample_ids[i] for i in indices],
                ([x]+[result['data'].X[i, j] for i in indices] for j, x in enumerate(result['data'].axis)))
    return zip_bytes(files)
