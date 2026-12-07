"""Bundled Korean fonts and an unmodified Microsoft core-fonts installer.

Only the CAB data in the pinned installer is read; no executable is launched.
The original distribution and its EULA are retained in fonts/.
"""
from __future__ import annotations
import ctypes
import ctypes.util
from functools import lru_cache
import hashlib
import math
import re
from pathlib import Path
import tempfile
import threading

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
_ARIAL_FILES = {}
_FONT_LOCK = threading.RLock()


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


def _set_math_fonts(paths):
    # Mathtext also gets explicit file patterns rather than family-name lookup.
    pattern = lambda bold=False,italic=False: font_manager.FontProperties(fname=paths[(bold,italic)]).get_fontconfig_pattern()
    mpl.rcParams.update({'font.family': FONT_FAMILIES, 'font.sans-serif': FONT_FAMILIES,
        'axes.unicode_minus':False, 'mathtext.fontset':'custom',
        'mathtext.rm':pattern(), 'mathtext.it':pattern(italic=True), 'mathtext.bf':pattern(bold=True),
        'mathtext.sf':pattern(), 'mathtext.cal':pattern(), 'mathtext.tt':pattern(), 'mathtext.fallback':'stix'})


def _ensure_arial_paths():
    """Keep actual files, ignore stale registry entries, and repair deleted paths."""
    global _ARIAL_FILES
    with _FONT_LOCK:
        if len(_ARIAL_FILES) == 4 and all(Path(p).is_file() for p in set(_ARIAL_FILES.values())):
            return _ARIAL_FILES
        found = {}
        # Do not call module-level findfont: it may be bound to an earlier
        # FontManager and may contain paths from a previous Streamlit import.
        for entry in font_manager.fontManager.ttflist:
            if entry.name != 'Arial' or not Path(entry.fname).is_file(): continue
            weight = entry.weight if isinstance(entry.weight,(int,float)) else font_manager.weight_dict.get(entry.weight,400)
            found.setdefault((weight>=600,entry.style in ('italic','oblique')),str(Path(entry.fname).resolve()))
        if (False,False) not in found or (True,False) not in found:
            # A plain private directory intentionally survives module reloads.
            # TemporaryDirectory used here before could delete registered fonts
            # as soon as the old module object was replaced.
            directory = Path(tempfile.mkdtemp(prefix='rslab_arial_files_'))
            names = {'arial.ttf':(False,False),'arialbd.ttf':(True,False),
                     'ariali.ttf':(False,True),'arialbi.ttf':(True,True)}
            found = {}
            for path in _core_arial_fonts(directory):
                font_manager.fontManager.addfont(path)
                found[names[path.name.lower()]] = str(path.resolve())
        # A local machine with just regular/bold Arial can still display all
        # spectra; prefer real italic files whenever they are available.
        found.setdefault((False,True),found[(False,False)])
        found.setdefault((True,True),found[(True,False)])
        _ARIAL_FILES = found
        _set_math_fonts(found)
        return _ARIAL_FILES


@lru_cache(maxsize=1)
def configure():
    """Register Korean files and retain concrete Arial paths once per import."""
    for name in ('Freesentation-4Regular.ttf','Freesentation-7Bold.ttf'):
        font_manager.fontManager.addfont(FONT_DIR/name)
    _ensure_arial_paths()
    return tuple(FONT_FAMILIES)


_KOREAN = re.compile(r'[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff]')
_RUNS = re.compile(r'[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff]+|[^\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\uac00-\ud7ff]+')


def _arial_path(bold=False, italic=False):
    key = (bool(bold),bool(italic))
    path = _ARIAL_FILES.get(key)
    if path is None or not Path(path).is_file(): path = _ensure_arial_paths()[key]
    return path


def _explicit_runs(text, properties):
    weight = properties.get_weight()
    bold = (weight if isinstance(weight, (int, float)) else font_manager.weight_dict.get(weight,400)) >= 600
    for run in _RUNS.findall(text):
        prop = properties.copy()
        if _KOREAN.search(run):
            prop.set_file(FONT_DIR/('Freesentation-7Bold.ttf' if bold else 'Freesentation-4Regular.ttf'))
        else:
            prop.set_file(_arial_path(bold, properties.get_style() in ('italic','oblique')))
        yield run, prop


def _install_explicit_renderer(figure):
    """Render Korean/Latin runs from exact TTF files, without family fallback.

    Measurement and drawing use the same runs so rotated ticks and mixed labels
    retain their alignment. The adapter is local to this figure's Agg renderer.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    if not isinstance(figure.canvas, FigureCanvasAgg): FigureCanvasAgg(figure)
    renderer = figure.canvas.get_renderer()
    if getattr(renderer, '_rslab_explicit_fonts', False): return renderer
    measure = renderer.get_text_width_height_descent
    draw = renderer.draw_text
    def metrics(text, prop, ismath):
        if ismath or not _KOREAN.search(text): return measure(text, prop, ismath)
        values = [measure(run, font, False) for run,font in _explicit_runs(text, prop)]
        descent = max((v[2] for v in values), default=0)
        return sum(v[0] for v in values), max((v[1]-v[2] for v in values),default=0)+descent, descent
    def draw_text(gc, x, y, text, prop, angle, ismath=False, mtext=None):
        if ismath or not _KOREAN.search(text):
            return draw(gc,x,y,text,prop,angle,ismath=ismath,mtext=mtext)
        advance = 0.
        radians = math.radians(angle)
        for run,font in _explicit_runs(text,prop):
            draw(gc,x+advance*math.cos(radians),y-advance*math.sin(radians),run,font,angle,ismath=False,mtext=None)
            advance += measure(run,font,False)[0]
    renderer.get_text_width_height_descent = metrics
    renderer.draw_text = draw_text
    renderer._rslab_explicit_fonts = True
    return renderer


def apply_figure(figure):
    """Export-safe exact TTF rendering, including Korean/English in one label."""
    configure()
    figure.set_dpi(300)
    korean = False
    for artist in figure.findobj(match=Text):
        artist.set_fontfamily(FONT_FAMILIES)
        # Explicit Latin path also makes this cache key differ from old metrics.
        weight = artist.get_fontweight()
        bold = (weight if isinstance(weight,(int,float)) else font_manager.weight_dict.get(weight,400)) >= 600
        properties = artist.get_fontproperties().copy()
        properties.set_file(_arial_path(bold,artist.get_fontstyle() in ('italic','oblique')))
        artist.set_fontproperties(properties)
        if _KOREAN.search(artist.get_text()):
            artist.set_parse_math(False)
            korean = True
    _install_explicit_renderer(figure)
    if korean:
        # Recalculate margins using the exact-font measurements before saving.
        figure.tight_layout()
    return figure


def diagnostic_figure():
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(8,2.2),dpi=300)
    axis.axis('off')
    axis.text(.02,.72,'한글 정상 출력 · Freesentation 4 / Arial 123',fontsize=14)
    axis.text(.02,.34,'굵은 한글 확인 · Freesentation 7 / Arial Bold',fontsize=14,fontweight='bold')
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
