"""Keep scientific labels free of browser spelling marks within this app."""
from __future__ import annotations

import hashlib
from pathlib import Path

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

# These highlight rules are a cosmetic fallback in supporting browsers. The
# standard HTML attributes below disable the checks in native text controls.
TEXT_INPUT_CSS = '''
[data-testid="stApp"]::spelling-error,
[data-testid="stApp"] *::spelling-error,
#portal[data-testid="portal"] *::spelling-error,
#stFloatingOverlayPortal[data-st-overlay-root="true"] *::spelling-error {text-decoration:none !important;}
[data-testid="stApp"]::grammar-error,
[data-testid="stApp"] *::grammar-error,
#portal[data-testid="portal"] *::grammar-error,
#stFloatingOverlayPortal[data-st-overlay-root="true"] *::grammar-error {text-decoration:none !important;}
[data-testid="stElementContainer"]:has(> iframe[data-rslab-text-input-guard="true"]) {
    display:none !important;
}
'''

_SCRIPT_TEMPLATE = r'''
(function () {
  'use strict';
  const VERSION = '__REVISION__';
  const SLOT = '__rslabTextInputGuard';
  // Official Streamlit data-editor/popover hosts may be siblings of stApp.
  const PORTALS = '#portal[data-testid="portal"],#stFloatingOverlayPortal[data-st-overlay-root="true"]';
  const SELECTOR = 'input:not([type]),input[type="text"],input[type="search"],input[type="url"],input[type="email"],textarea,[contenteditable="true"],[contenteditable=""],[contenteditable="plaintext-only"]';
  let parentWindow, doc;
  // components.v1.html uses a trusted same-origin srcdoc iframe. Respect any
  // tighter embedding policy: no attempt is made to cross an origin boundary.
  try { parentWindow=window.parent; doc=parentWindow.document; }
  catch (_) { return; }
  const app=doc.querySelector('[data-testid="stApp"]') || doc.querySelector('.stApp');
  if (!app) return;
  function quiet(node) {
    if (!node || !node.matches || !node.matches(SELECTOR)) return;
    for (const [name,value] of [['spellcheck','false'],['autocorrect','off'],['autocapitalize','off']]) {
      if (node.getAttribute(name)!==value) node.setAttribute(name,value);
    }
  }
  function scan(node) {
    quiet(node);
    if (node && node.querySelectorAll) node.querySelectorAll(SELECTOR).forEach(quiet);
  }
  const old=parentWindow[SLOT];
  if (old && old.version===VERSION && old.app===app) {
    old.refresh();
  } else {
    if (old && old.cleanup) old.cleanup();
    const roots=new Set([app]);
    const options={subtree:true,childList:true,attributes:true,
      attributeFilter:['spellcheck','autocorrect','autocapitalize','contenteditable']};
    function discoverPortals() {
      doc.querySelectorAll(PORTALS).forEach(host => {
        if (!roots.has(host)) {roots.add(host);scan(host);observer.observe(host,options);}
      });
    }
    const observer=new parentWindow.MutationObserver(records => {
      for (const record of records) {
        if (record.type==='attributes') quiet(record.target);
        else if ([...roots].some(host => host===record.target || host.contains(record.target))) {
          for (const node of record.addedNodes || []) scan(node);
        }
      }
      // Observe only direct body additions to discover known overlay hosts;
      // ordinary controls outside the app/these exact hosts remain untouched.
      discoverPortals();
    });
    function refresh() {discoverPortals();roots.forEach(scan);}
    observer.observe(app,options);
    if (doc.body) observer.observe(doc.body,{childList:true});
    refresh();
    function cleanup() {
      observer.disconnect();
      parentWindow.removeEventListener('pagehide',cleanup);
      if (parentWindow[SLOT] && parentWindow[SLOT].observer===observer) delete parentWindow[SLOT];
    }
    parentWindow[SLOT]={version:VERSION,app,refresh,observer,cleanup};
    parentWindow.addEventListener('pagehide',cleanup,{once:true});
  }
  // Hide only this helper's own iframe and leaf wrapper, never a data editor.
  const frame=window.frameElement;
  if (frame) {
    frame.setAttribute('data-rslab-text-input-guard','true');
    frame.setAttribute('aria-hidden','true');
    frame.style.display='none';
    const wrapper=frame.closest('[data-testid="stElementContainer"]');
    if (wrapper && wrapper.children.length===1 && wrapper.children[0]===frame) wrapper.style.display='none';
  }
})();
'''

SCRIPT = _SCRIPT_TEMPLATE.replace('__REVISION__', hashlib.sha256(_SCRIPT_TEMPLATE.encode()).hexdigest()[:16])
HTML = '<!doctype html><html><head><meta charset="utf-8"></head><body><script>' + SCRIPT + '</script></body></html>'


def install():
    """Install once per app render; the browser keeps one observer across reruns.

    This sets only browser text-check hints. It neither reads typed values nor
    changes keyboard, input, composition, focus, validation or browser settings.
    The HTML is static application code, with no uploaded/user-generated text.
    """
    import streamlit as st
    from streamlit.components.v1 import html

    from .font_support import web_css
    st.markdown('<style id="rslab-font-style">' + web_css() + '</style>', unsafe_allow_html=True)
    st.markdown('<style>' + TEXT_INPUT_CSS + '</style>', unsafe_allow_html=True)
    html(HTML, width=0, height=0, scrolling=False, tab_index=-1)
