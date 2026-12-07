"""RSLab Spectra Web Suite: preprocessing, SVM, k-NN, Sparse NNLS."""
import hashlib
from pathlib import Path

__version__ = "2.8.10"
LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

from . import font_support
font_support.configure()
