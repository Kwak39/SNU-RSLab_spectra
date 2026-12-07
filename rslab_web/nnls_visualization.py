"""Fixed-reference NNLS views; thresholds never alter a fitted solution."""
from __future__ import annotations

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from .common import broken_line

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def contribution_view(result, index, min_pct=5., max_components=3):
    if not np.isfinite(min_pct) or not 0 <= min_pct <= 100:
        raise ValueError('표시 기여율 하한은 0–100%여야 합니다.')
    if type(max_components) is not int or max_components < 0:
        raise ValueError('최대 표시 성분 수는 0 이상의 정수여야 합니다.')
    if type(index) is not int or not 0 <= index < len(result['tests']):
        raise ValueError('유효한 TEST를 선택하세요.')
    coefficients = np.array(result['coeff'][index], dtype=float, copy=True)
    if np.any(coefficients < 0) or not np.isfinite(coefficients).all():
        raise ValueError('NNLS 계수는 유한한 비음수여야 합니다.')
    total = coefficients.sum()
    percentages = 100*coefficients/total if total > 1e-12 else np.zeros_like(coefficients)
    eligible = np.flatnonzero((percentages >= min_pct) & (percentages > 0))
    ranked = eligible[np.argsort(-percentages[eligible], kind='stable')]
    chosen = ranked[:max_components] if max_components else ranked
    visible = np.zeros(len(coefficients), dtype=bool)
    visible[chosen] = True
    shown = np.where(visible, percentages, 0.)
    return dict(names=list(result['names']), percentages=percentages, visible=visible,
        shown_percentages=shown, indices=np.flatnonzero(visible).tolist(),
        shown_total=float(shown.sum()), omitted_total=float(max(0., percentages.sum()-shown.sum())),
        omitted_count=int(np.sum((percentages > 0) & ~visible)),
        min_contribution_pct=float(min_pct), max_components=max_components)


def linear_combination(result, index, view):
    axis = result['grid']
    spectrum = result['tests'][index]
    observed = np.interp(axis, spectrum.axis, spectrum.y)
    coefficients = result['coeff'][index]
    norm = result['norms'][index]
    fit = norm*(result['A'] @ coefficients)
    components = [(j, norm*result['A'][:, j]*coefficients[j]) for j in view['indices']]
    return observed, fit, observed-fit, components


def contribution_figure(result, index, min_pct=5., max_components=3):
    view = contribution_view(result, index, min_pct, max_components)
    observed, fit, residual, components = linear_combination(result, index, view)
    count = len(view['names'])
    # Keep every reference in its fitted order, including suppressed/zero bars.
    figure = plt.figure(figsize=(max(11., min(18., count*.65)), 7.4), dpi=300)
    layout = figure.add_gridspec(2, 2, height_ratios=[1, 1.3], hspace=.65, wspace=.23)
    bars = figure.add_subplot(layout[0, :])
    spectrum_ax = figure.add_subplot(layout[1, 0])
    residual_ax = figure.add_subplot(layout[1, 1])
    colors = [plt.get_cmap('tab20')((i % 10)*2 + (i//10) % 2) for i in range(count)]
    positions = np.arange(count)
    bars.bar(positions, view['shown_percentages'], color=colors, width=.65)
    for j in view['indices']:
        bars.annotate(f'{view["percentages"][j]:.1f}%', (j, view['percentages'][j]),
                      ha='center', va='bottom', fontsize=8, xytext=(0, 3), textcoords='offset points')
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next((name for name in ('Noto Sans CJK KR', 'Noto Sans CJK JP', 'NanumGothic',
                                'Malgun Gothic', 'AppleGothic', 'Noto Serif CJK JP') if name in fonts), None)
    labels = []
    for i, name in enumerate(view['names']):
        text = str(name)
        if not cjk and any('\u3040' <= char <= '\u9fff' or '\uac00' <= char <= '\ud7af' for char in text):
            text = f'Reference {i+1:02d}'
        labels.append(text if len(text) <= 42 else text[:39]+'…')
    bars.set_xticks(positions, labels, rotation=30, ha='right', fontsize=8)
    for label in bars.get_xticklabels():
        label.set_parse_math(False)
        if cjk: label.set_fontfamily(cjk)
    bars.set(xlim=(-.6, count-.4), ylim=(0, 110), ylabel='Relative coefficient contribution (%)',
        title=f'Reference contributions | shown {view["shown_total"]:.1f}% | omitted {view["omitted_total"]:.1f}%')
    bars.grid(axis='y', alpha=.15)
    bars.set_axisbelow(True)
    spectrum_ax.plot(*broken_line(result['grid'], observed), color='#243947', lw=1.3, label='TEST')
    spectrum_ax.plot(*broken_line(result['grid'], fit), color='#111111', ls='--', lw=1.2, label='Full reconstruction')
    for j, component in components:
        spectrum_ax.plot(*broken_line(result['grid'], component), color=colors[j], lw=.9,
            alpha=.8, label=f'Component {j+1:02d} ({view["percentages"][j]:.1f}%)')
    spectrum_ax.set_title('TEST + reconstruction + displayed weighted references', fontsize=9)
    spectrum_ax.set_ylabel('Intensity')
    spectrum_ax.legend(fontsize=7)
    residual_ax.plot(*broken_line(result['grid'], residual), color='#ae4a56', lw=1.)
    residual_ax.axhline(0, color='gray', lw=.6, alpha=.5)
    residual_ax.set_title('Residual of the full fitted solution', fontsize=9)
    residual_ax.set_ylabel('TEST − full reconstruction')
    for ax in (spectrum_ax, residual_ax): ax.set_xlabel('Raman shift (cm$^{-1}$)')
    figure.subplots_adjust(bottom=.1, top=.94)
    return figure
