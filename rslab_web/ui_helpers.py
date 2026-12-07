"""Compact contextual help and bounded session-local plot rendering."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

APP_VERSION = '2.8.0'
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def help_button(body):
    """Opening help is a frontend popover, without a script rerun."""
    with st.popover('?', help='도움말 열기', width='content'):
        st.markdown(body)


def section_header(title, help_text):
    title_column, help_column = st.columns([20, 1], vertical_alignment='center')
    title_column.markdown(f'**{title}**')
    with help_column:
        help_button(help_text)


def cached_png(cache_name, token, builder, max_entries=2):
    """Reuse 300dpi PNGs only within this browser session.

    Callers supply result IDs/timestamps and selected rows, not whole arrays.
    Each namespace retains at most two plots and at most 8 MiB. Plot values
    never enter Streamlit's shared process cache, and figures always close.
    """
    caches = st.session_state.setdefault('_rslab_plot_cache', {})
    cache = caches.setdefault(cache_name, {})
    if token in cache:
        payload = cache.pop(token)
        cache[token] = payload
        return payload
    figure = builder()
    try:
        buffer = io.BytesIO()
        figure.savefig(buffer, format='png', dpi=300)
        payload = buffer.getvalue()
    finally:
        plt.close(figure)
    limit = 8*1024*1024
    if len(payload) <= limit:
        cache[token] = payload
    while len(cache) > max_entries or sum(map(len, cache.values())) > limit:
        cache.pop(next(iter(cache)))
    return payload
