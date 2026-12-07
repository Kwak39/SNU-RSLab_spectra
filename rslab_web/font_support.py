"""Bundled Korean fonts and an unmodified Microsoft core-fonts installer.

Only the CAB data in the pinned installer is read; no executable is launched.
The original distribution and its EULA are retained in fonts/.
"""
from __future__ import annotations
import ctypes
import ctypes.util
from functools import lru_cache
import hashlib
from pathlib import Path
import tempfile

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.text import Text

FONT_DIR = Path(__file__).resolve().parent/'fonts'
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
LOADED_ASSET_SHA256 = {'fonts/'+p.name: hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(FONT_DIR.iterdir()) if p.is_file()}
ARIAL_INSTALLER_SHA256 = '85297a4d146e9c87ac6f74822734bdee5f4b2a722d7eaa584b7f2cbf76f478f6'
FONT_FAMILIES = ['Arial', 'Freesentation']
WEB_FONT_FAMILY = 'Arial, RSLabFreesentation, sans-serif'
_font_temp = None


def _core_arial_fonts(destination):
    """Read only four allowlisted TTFs from the trusted CAB via libarchive."""
    data = (FONT_DIR/'arial32.exe').read_bytes()
    if hashlib.sha256(data).hexdigest() != ARIAL_INSTALLER_SHA256:
        raise RuntimeError('Arial 글꼴 패키지가 일치하지 않습니다. fonts/arial32.exe를 다시 업로드하세요.')
    library = ctypes.util.find_library('archive')
    if not library:
        raise RuntimeError('Arial 글꼴 설치에 필요한 라이브러리가 없습니다. packages.txt도 함께 업로드하세요.')
    lib = ctypes.CDLL(library)
    signatures = {
        'archive_read_new': ([], ctypes.c_void_p),
        'archive_read_support_format_cab': ([ctypes.c_void_p], ctypes.c_int),
        'archive_read_open_memory': ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
        'archive_read_next_header': ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], ctypes.c_int),
        'archive_entry_pathname': ([ctypes.c_void_p], ctypes.c_char_p),
        'archive_entry_size': ([ctypes.c_void_p], ctypes.c_int64),
        'archive_read_data': ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_ssize_t),
        'archive_read_free': ([ctypes.c_void_p], ctypes.c_int)}
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, name); function.argtypes = arguments; function.restype = result
    reader = lib.archive_read_new()
    if not reader: raise RuntimeError('Arial 글꼴을 읽을 수 없습니다.')
    allowed = {'arial.ttf', 'arialbd.ttf', 'ariali.ttf', 'arialbi.ttf'}
    paths = []
    # The CAB offset belongs to this exact, SHA256-verified original package.
    cabinet = data[67104:]
    memory = ctypes.create_string_buffer(cabinet)
    try:
        lib.archive_read_support_format_cab(reader)
        if lib.archive_read_open_memory(reader, memory, len(cabinet)) != 0:
            raise RuntimeError('Arial 글꼴 압축 데이터를 읽을 수 없습니다.')
        entry = ctypes.c_void_p()
        while True:
            status = lib.archive_read_next_header(reader, ctypes.byref(entry))
            if status == 1: break  # ARCHIVE_EOF
            if status != 0: raise RuntimeError('Arial 글꼴 목록이 손상되었습니다.')
            name = lib.archive_entry_pathname(entry).decode('ascii').lower()
            if name not in allowed: continue
            size = lib.archive_entry_size(entry)
            if not 0 < size < 2_000_000: raise RuntimeError('Arial 글꼴 크기가 올바르지 않습니다.')
            buffer = ctypes.create_string_buffer(size)
            offset = 0
            while offset < size:
                received = lib.archive_read_data(reader, ctypes.byref(buffer, offset), size-offset)
                if received <= 0: raise RuntimeError('Arial 글꼴 데이터가 불완전합니다.')
                offset += received
            path = destination/name
            path.write_bytes(buffer.raw)
            paths.append(path)
        if {p.name for p in paths} != allowed: raise RuntimeError('Arial 글꼴 일부가 없습니다.')
        return paths
    finally:
        lib.archive_read_free(reader)


@lru_cache(maxsize=1)
def configure():
    """Register real fonts once per Python process, before any plots are built."""
    global _font_temp
    for name in ('Freesentation-4Regular.ttf', 'Freesentation-7Bold.ttf'):
        font_manager.fontManager.addfont(FONT_DIR/name)
    # Prefer installed Arial (Windows/macOS). Cloud uses the bundled package.
    present = {(entry.name, entry.style, entry.weight) for entry in font_manager.fontManager.ttflist}
    has_regular = any(n == 'Arial' and s == 'normal' and w in (400, 'normal') for n,s,w in present)
    has_bold = any(n == 'Arial' and s == 'normal' and w in (700, 'bold') for n,s,w in present)
    if not (has_regular and has_bold):
        _font_temp = tempfile.TemporaryDirectory(prefix='rslab_arial_')
        for path in _core_arial_fonts(Path(_font_temp.name)):
            font_manager.fontManager.addfont(path)
    mpl.rcParams.update({'font.family': FONT_FAMILIES, 'font.sans-serif': FONT_FAMILIES,
        'axes.unicode_minus': False, 'mathtext.fontset': 'custom',
        'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
        'mathtext.sf': 'Arial', 'mathtext.cal': 'Arial', 'mathtext.tt': 'Arial', 'mathtext.fallback': 'stix'})
    return tuple(FONT_FAMILIES)


def apply_figure(figure):
    """Preserve sizes and weights, replacing prior per-artist font overrides."""
    configure()
    for artist in figure.findobj(match=Text): artist.set_fontfamily(FONT_FAMILIES)
    return figure


@lru_cache(maxsize=1)
def _web_font_base():
    # Register a static asset directory with Streamlit's existing component server.
    # No iframe or executable is launched. This performs no external request.
    from streamlit.components.v1 import declare_component
    fingerprint = hashlib.sha256(repr(sorted(LOADED_ASSET_SHA256.items())).encode()).hexdigest()[:12]
    component = declare_component('rslab_fonts_'+fingerprint, path=str(FONT_DIR))
    return './component/'+component.name+'/'


@lru_cache(maxsize=1)
def web_css():
    """Small stylesheet; browser requests/caches fonts as ordinary app assets."""
    base = _web_font_base()
    faces = []
    for weight, name in [(400, 'Freesentation-4Regular.woff'), (700, 'Freesentation-7Bold.woff')]:
        faces.append('@font-face{font-family:RSLabFreesentation;font-style:normal;font-weight:'+str(weight)+
            ';font-display:swap;src:url("'+base+name+'") format("woff");}')
    return ''.join(faces)+'''
:root, .stApp {--font:Arial, RSLabFreesentation, sans-serif;
  --st-font:Arial, RSLabFreesentation, sans-serif;}
.stApp, .stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
.stApp label, .stApp button, .stApp input, .stApp textarea, .stApp select,
.stApp [data-baseweb="select"], .stApp [data-testid="stMarkdownContainer"],
[data-baseweb="popover"], [role="tooltip"], [role="dialog"] {
  font-family:Arial, RSLabFreesentation, sans-serif !important;
}
'''
