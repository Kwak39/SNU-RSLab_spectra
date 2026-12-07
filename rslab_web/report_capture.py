"""Small, frozen analysis provenance; no intensity arrays or current UI guesses."""
from __future__ import annotations

from collections import Counter
import copy
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import platform
import uuid

import numpy as np

from .ui_helpers import APP_VERSION

LOADED_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _name(value):
    return str(value).replace('\\', '/').rsplit('/', 1)[-1]


def axis_summary(axis):
    values = np.asarray(axis, dtype=float)
    if not len(values):
        return dict(points=0, lower=None, upper=None, median_step=None, uniform=None, contains_gaps=None)
    delta = np.diff(values)
    step = float(np.median(delta)) if len(delta) else None
    return dict(points=len(values), lower=float(values[0]), upper=float(values[-1]), median_step=step,
        uniform=bool(np.allclose(delta, step, rtol=1e-6, atol=1e-9)) if len(delta) else None,
        contains_gaps=bool(np.any(delta > 5*step)) if step is not None else False)


def _provenance(value):
    provenance = copy.deepcopy(value) if value is not None else None
    if provenance is not None:
        # Instrument headers can contain operator identifiers or arbitrary text.
        for item in provenance.get('inputs', []):
            item.pop('leading_metadata', None)
            if 'file' in item: item['file'] = _name(item['file'])
        provenance['parameter_units'] = dict(
            blape_sigma='original data points, not cm^-1',
            blape_edge_trim='points removed at each outer edge',
            blape_exclude_ranges_and_exclusion_margin='cm^-1',
            sg_window_length='odd number of data points; polyorder is polynomial degree',
            final_lower_upper_step='cm^-1',
            target_points_none='native trusted coordinates; no output-point resampling',
            internal_exclusion_guard='max(edge_trim, optional SG half-window + int(4*sigma+0.5) + 4) points')
    return provenance


def packet_summary(packet, labels=None, selected_ids=None):
    if packet is None:
        return None
    data = packet['data']
    values = labels.get('labels', []) if isinstance(labels, dict) else labels
    if isinstance(data, list):
        sources = packet.get('original_sources', [s.source for s in data])
        ids = [str(i) for i in range(len(data))]
        values = list(values) if values is not None else [s.name for s in data]
        axes = [s.axis for s in data]
    else:
        sources, ids = data.sources, data.sample_ids
        values = list(values) if values is not None else ['']*len(ids)
        axes = [data.axis]
    supplied, used, label_counts = Counter(), Counter(), {}
    selected = set(selected_ids) if selected_ids is not None else None
    for i, source in enumerate(sources):
        source = _name(source)
        supplied[source] += 1
        if selected is not None and ids[i] in selected: used[source] += 1
        label_counts.setdefault(source, Counter())[str(values[i]) if i < len(values) else ''] += 1
    files = [dict(source=name, supplied_spectra=count, label_counts=dict(label_counts[name]),
                  **(dict(used_spectra=used[name]) if selected is not None else {}))
             for name, count in supplied.items()]
    unique_axes, seen = [], set()
    for axis in axes:
        if id(axis) not in seen:
            description = axis_summary(axis)
            if description not in unique_axes: unique_axes.append(description)
            seen.add(id(axis))
    summary = dict(signature=packet.get('signature'), file_hashes=list(packet.get('hashes', [])),
        files=files, spectra_count=len(ids), axis=unique_axes[0] if len(unique_axes) == 1 else None,
        axis_variants=unique_axes, provenance=_provenance(packet.get('provenance')))
    if selected is not None: summary['used_spectra_count'] = sum(used.values())
    return summary


def runtime_versions():
    result = {'python': platform.python_version()}
    for package in ('numpy', 'scipy', 'scikit-learn', 'streamlit', 'pandas'):
        try: result[package] = version(package)
        except PackageNotFoundError: result[package] = None
    return result


def _plain(value):
    if isinstance(value, np.generic): return _plain(value.item())
    if value is None or isinstance(value, (str, int, float, bool)): return value
    if isinstance(value, dict): return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [_plain(v) for v in value]
    return type(value).__name__


def model_execution(bundle):
    """Read actual estimator settings without serializing fitted feature arrays."""
    model = bundle.get('model')
    if model is None: return None
    details = dict(estimator_class=type(model).__name__)
    pipeline = model
    calibrated = getattr(model, 'calibrated_classifiers_', None)
    if calibrated:
        details['calibration'] = dict(method=model.method, ensemble=model.ensemble,
            n_jobs=model.n_jobs, folds=len(model.cv) if isinstance(model.cv, list) else model.cv)
        pipeline = calibrated[0].estimator
    steps = getattr(pipeline, 'named_steps', None)
    if steps is not None:
        details['steps'] = {}
        for name, estimator in steps.items():
            params = _plain(estimator.get_params(deep=False))
            if hasattr(estimator, '_gamma'): params['fitted_gamma'] = float(estimator._gamma)
            details['steps'][name] = dict(estimator_class=type(estimator).__name__, parameters=params)
    elif hasattr(model, 'get_params'):
        details['parameters'] = _plain(model.get_params(deep=False))
    return details


def _base(tool, context):
    return dict(schema_version=1, tool=tool, run_id=uuid.uuid4().hex,
        predicted_at_utc=datetime.now(timezone.utc).isoformat(), app_version=APP_VERSION,
        input_mode=context.get('input_mode'), prediction_context=copy.deepcopy(context),
        runtime_versions=runtime_versions())


def capture_classifier(tool, bundle, test_packet, test_labels, context):
    result = _base(tool, context)
    metadata = copy.deepcopy(bundle.get('metadata', {}))
    # Detailed training IDs/labels are summarized per file instead of duplicated.
    for key in ('selected_training_ids', 'training_labels', 'training_groups'):
        metadata.pop(key, None)
    metadata.pop('app_version', None)  # obsolete internal engine identifier
    if 'spectral_preprocessing' in metadata:
        metadata['spectral_preprocessing'] = _provenance(metadata['spectral_preprocessing'])
    metadata['execution_parameters'] = copy.deepcopy(bundle.get('report_execution_parameters')) or model_execution(bundle)
    result.update(training=copy.deepcopy(bundle.get('report_training_snapshot')),
        test=packet_summary(test_packet, test_labels), model=metadata,
        training_data_available=bundle.get('report_training_snapshot') is not None)
    return result


def capture_nnls(refs, tests, context):
    result = _base('nnls', context)
    result.update(training=packet_summary(refs), test=packet_summary(tests),
        training_data_available=refs is not None,
        model=dict(config=copy.deepcopy(context['config']),
            normalization='Reference columns and each TEST use L2 normalization on the fitted common grid.',
            solver=dict(active_solver='scipy.optimize.nnls' if context['config']['alpha'] == 0 else 'L-BFGS-B',
                objective='0.5*||A*c-b||^2 + alpha*sum(c), c>=0',
                sparse_method='L-BFGS-B', maxiter=3000, ftol=1e-13, gtol=1e-8,
                kkt_tolerance=1e-5, active_coefficient_tolerance=1e-8,
                ordinary_nnls_maxiter='max(300, 10 * number_of_selected_references)')))
    return result
