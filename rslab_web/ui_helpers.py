"""Compact contextual help and bounded session-local plot rendering."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from . import font_support

APP_VERSION = '2.8.11'
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


HELP_CSS = '''
[class*="st-key-rslab_help_"] [data-testid="stPopoverButton"] {
    width:30px !important; min-width:30px !important; max-width:30px !important;
    height:30px !important; min-height:30px !important;
    padding:0 !important; border-radius:50% !important;
    flex:0 0 30px !important; opacity:0.85;
}
[class*="st-key-rslab_help_"] [data-testid="stPopoverButton"]:hover {opacity:1;}
[class*="st-key-rslab_help_"] [data-testid="stPopoverButton"] > div {
    margin-right:0 !important; gap:0 !important; justify-content:center;
}
[class*="st-key-rslab_help_"] [data-testid="stPopoverButton"] [data-testid="stIconMaterial"] {
    display:none !important;
}
[class*="st-key-rslab_help_"] [data-testid="stPopoverButton"] p {
    margin:0 !important; font-weight:600; font-size:15px; line-height:1;
}
'''


def help_button(body, *, key=None):
    """One clickable help control; explicit keys namespace repeated tool panels.

    The fixed-width container keeps the question mark readable inside narrow
    columns. Only this container's trigger is styled, leaving dialogs and
    unrelated buttons untouched. Opening it does not rerun the script.
    """
    identity = hashlib.sha256(str(key if key is not None else body).encode()).hexdigest()[:16]
    with st.container(key='rslab_help_' + identity, width=30):
        with st.popover('?', width=30):
            st.markdown(body)


def section_header(title, help_text, *, key=None):
    with st.container(horizontal=True, vertical_alignment='center', gap='small'):
        st.markdown(f'**{title}**', width='content')
        help_button(help_text, key=key)


def cached_png(cache_name, token, builder, max_entries=2):
    """Reuse 300dpi PNGs only within this browser session.

    Callers supply result IDs/timestamps and selected rows, not whole arrays.
    Each namespace retains at most two plots and at most 8 MiB. Plot values
    never enter Streamlit's shared process cache, and figures always close.
    """
    token = (APP_VERSION, token)
    caches = st.session_state.setdefault('_rslab_plot_cache', {})
    cache = caches.setdefault(cache_name, {})
    if token in cache:
        payload = cache.pop(token)
        cache[token] = payload
        return payload
    figure = builder()
    try:
        font_support.apply_figure(figure)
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
