"""Opt-in capture of actual public core calls; never changes calculation results.

No tracing, estimator reimplementation, automatic execution or dependency installs.
The recorder is session-local; wrappers remain inert outside a capture context.
"""
from contextvars import ContextVar
from functools import wraps
import dataclasses
import hashlib
import importlib
import importlib.metadata
import inspect
import io
import json
import math
import re
import subprocess
from functools import lru_cache
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

_ACTIVE = ContextVar('reproducible_capture', default=None)
_BUSY = ContextVar('reproducible_busy', default=False)
ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_ONLY = frozenset({
    'fingerprint', 'data_type', 'prepare', 'prepare_polytomous', 'prepare_data',
    'validate', 'validate_inputs', 'validate_analysis_inputs', 'screen_items',
    'structure', 'specification', 'support_matrix', 'group_candidates', 'category_mapping',
    'independent_person_scope',  # eligibility only; never a new fitted/scored result
})


class Unsupported(ValueError):
    """A value cannot be faithfully represented by the portable codec."""


def encode(value, references=None):
    """Lossless JSON representation; no pickle, repr/eval or lossy float CSV."""
    references = references or {}
    if id(value) in references:
        reference = references[id(value)]
        if isinstance(reference, dict):
            snapshot = encode(value)
            # In-place data edits invalidate the producer reference, even when
            # the object's identity, columns and shape are unchanged.
            if snapshot != reference['snapshot']:
                return snapshot
            return {'@': 'ref', 'path': reference['path']}
        return {'@': 'ref', 'path': reference}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if value is pd.NA:
        return {'@': 'NA'}
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else {'@': 'float', 'value': str(float(value))}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return {'@': 'timestamp', 'value': value.isoformat()}
    if isinstance(value, pd.MultiIndex):
        raise Unsupported('MultiIndex requires a dedicated mapping')
    if isinstance(value, pd.Index):
        return {'@': 'index', 'values': encode(value.tolist()), 'name': encode(value.name), 'dtype': str(value.dtype)}
    if isinstance(value, pd.DataFrame):
        if value.size > 250_000:
            raise Unsupported('Portable input exceeds 250000 cells; analysis remains unchanged')
        if any(isinstance(t, pd.CategoricalDtype) for t in value.dtypes):
            raise Unsupported('Categorical dtype requires explicit category/order metadata')
        return {'@': 'frame', 'columns': encode(value.columns), 'index': encode(value.index),
                'dtypes': [str(t) for t in value.dtypes], 'values': encode(value.to_numpy(dtype=object).tolist())}
    if isinstance(value, pd.Series):
        if isinstance(value.dtype, pd.CategoricalDtype):
            raise Unsupported('Categorical dtype requires explicit category/order metadata')
        return {'@': 'series', 'name': encode(value.name), 'index': encode(value.index),
                'dtype': str(value.dtype), 'values': encode(value.tolist())}
    if isinstance(value, np.ndarray):
        if value.size > 250_000:
            raise Unsupported('Portable array exceeds 250000 cells; analysis remains unchanged')
        if value.dtype.kind not in 'biufUSO':
            raise Unsupported(f'Array dtype {value.dtype}')
        return {'@': 'array', 'dtype': str(value.dtype), 'shape': list(value.shape), 'values': encode(value.tolist())}
    if isinstance(value, (list, tuple)):
        return {'@': 'tuple' if isinstance(value, tuple) else 'list', 'values': [encode(v, references) for v in value]}
    if isinstance(value, dict):
        return {'@': 'dict', 'values': [[encode(k), encode(v, references)] for k, v in value.items()]}
    raise Unsupported(f'{type(value).__module__}.{type(value).__name__}: no faithful public serialization')


def decode(value, results=()):
    if not isinstance(value, dict) or '@' not in value:
        return value
    tag = value['@']
    if tag == 'ref':
        result = results[value['path'][0]]
        for key in value['path'][1:]:
            # {"@attr": name} steps into a field of a result container (e.g. PythonMirtResult.fit).
            result = getattr(result, key['@attr']) if isinstance(key, dict) else result[key]
        return result
    if tag == 'NA':
        return pd.NA
    if tag == 'float':
        return float(value['value'])
    if tag == 'timestamp':
        return pd.Timestamp(value['value'])
    if tag in ('list', 'tuple'):
        items = [decode(v, results) for v in value['values']]
        return tuple(items) if tag == 'tuple' else items
    if tag == 'dict':
        return {decode(k, results): decode(v, results) for k, v in value['values']}
    if tag == 'index':
        return pd.Index(decode(value['values']), dtype=value['dtype'], name=decode(value['name']))
    if tag == 'frame':
        out = pd.DataFrame(decode(value['values']), index=decode(value['index']), columns=decode(value['columns']))
        for i, dtype in enumerate(value['dtypes']):
            out.isetitem(i, out.iloc[:, i].astype(dtype))
        return out
    if tag == 'series':
        return pd.Series(decode(value['values']), index=decode(value['index']), name=decode(value['name']), dtype=value['dtype'])
    if tag == 'array':
        return np.asarray(decode(value['values']), dtype=value['dtype']).reshape(value['shape'])
    raise Unsupported(f'Unknown wire tag: {tag}')


def _has_data(value):
    if isinstance(value, (pd.DataFrame, pd.Series, np.ndarray)):
        return True
    if isinstance(value, dict):
        return any(_has_data(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_data(v) for v in value)
    return False


def _remember(value, path, refs, keep):
    if isinstance(value, (pd.DataFrame, pd.Series, np.ndarray)):
        try:
            snapshot = encode(value)
        except (Unsupported, TypeError, ValueError, RecursionError, OverflowError):
            return
        refs[id(value)] = {'path': path, 'snapshot': snapshot}
        keep.append(value)
        return
    if id(value) in refs:
        return
    # Keep object references alive: Python may otherwise reuse their identities.
    if isinstance(value, (dict, list, tuple, pd.DataFrame, pd.Series, np.ndarray)) or not isinstance(value, (str, int, float, bool, type(None), np.generic)):
        refs[id(value)] = path
        keep.append(value)
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, (str, int)):
                _remember(item, path + [key], refs, keep)
    elif isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            _remember(item, path + [i], refs, keep)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Result containers: a later page run may pass one field (outcome.fit) to another public call.
        for field in dataclasses.fields(value):
            _remember(getattr(value, field.name), path + [{'@attr': field.name}], refs, keep)


def _reference_path(value, references):
    entry = references.get(id(value))
    if isinstance(entry, dict):
        try:
            if encode(value) != entry['snapshot']:
                return None
        except (Unsupported, TypeError, ValueError, RecursionError, OverflowError):
            return None
        return entry['path']
    return entry


class Recorder:
    def __init__(self, page, previous=None, others=()):
        self.page, self.calls, self.errors = page, [], []
        self.previous = previous if previous is not None and previous.page == page else None
        # Latest recordings of other pages: a page may reuse a result produced there (model comparison).
        self.others = tuple(o for o in others if o is not None and o.page != page)
        self.imported = {}
        self.references, self.keep = {}, []
        self.on_record = None
        self.finished = False
        self.input_context = None
        self.recovered_inputs = {}
        self.call_inputs = {}

    def _source(self, value):
        # A Streamlit rerun may interrupt a page before finish(). Search those
        # real unfinished recorders too; never synthesize a producer.
        pending = list(((self.previous,) if self.previous is not None else ()) + self.others)
        seen = set()
        while pending:
            source = pending.pop(0)
            if id(source) in seen:
                continue
            seen.add(id(source))
            if id(value) in source.references:
                return source
            if source.previous is not None:
                pending.append(source.previous)
            pending.extend(source.others)
        return None

    def _import_dependencies(self, value):
        if isinstance(value, (pd.DataFrame, pd.Series, np.ndarray)):
            return
        source = self._source(value)
        if source is not None and id(value) not in self.references:
            old_path = source.references[id(value)]
            new_index = self._import_call(old_path[0], source)
            _remember(value, [new_index] + old_path[1:], self.references, self.keep)
        elif isinstance(value, dict):
            for item in value.values():
                self._import_dependencies(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                self._import_dependencies(item)

    def _import_call(self, old_index, source=None):
        source = source or self.previous
        key = (id(source), old_index)
        if key in self.imported:
            return self.imported[key]
        def remap(value):
            if isinstance(value, dict):
                if value.get('@') == 'ref':
                    path = value['path']
                    # The same actual fitted object can be reached through two
                    # recorder histories (e.g. WLE -> MAP -> cached WLE). Reuse
                    # its genuine current producer, not another calibration.
                    for actual in source.keep:
                        entry = source.references.get(id(actual))
                        old_path = entry.get('path') if isinstance(entry, dict) else entry
                        if old_path != path:
                            continue
                        current = _reference_path(actual, self.references)
                        if (current and 0 <= current[0] < len(self.calls) and
                                _reference_path(actual, source.references) == path):
                            return {'@': 'ref', 'path': current}
                    return {'@': 'ref', 'path': [self._import_call(path[0], source)] + path[1:]}
                return {k: remap(v) for k, v in value.items()}
            if isinstance(value, list):
                return [remap(v) for v in value]
            return value
        call = remap(source.calls[old_index])
        index = len(self.calls)
        self.calls.append(call)
        self.imported[key] = index
        # Transfer only genuine, still-valid recorded paths. A display-only
        # cache handoff must retain opaque parents without re-snapshotting
        # edited child arrays or traversing arbitrary model internals.
        for actual in source.keep:
            entry = source.references.get(id(actual))
            path = entry.get('path') if isinstance(entry, dict) else entry
            if (not path or path[0] != old_index or
                    _reference_path(actual, source.references) != path or
                    _reference_path(actual, self.references) is not None):
                continue
            translated = [index] + path[1:]
            self.references[id(actual)] = (
                {'path': translated, 'snapshot': entry['snapshot']}
                if isinstance(entry, dict) else translated)
            self.keep.append(actual)
        context = getattr(source, 'recovered_inputs', {}).get(old_index)
        if (context is None and not getattr(source, 'finished', True) and
                old_index not in source.imported.values()):
            context = getattr(source, 'call_inputs', {}).get(old_index)
        if context is not None:
            self.recovered_inputs[index] = {
                'page': context['page'], 'data_key': context['data_key'],
                'widgets': dict(context['widgets'])}
        return index

    def invoke(self, function, args, kwargs, identity=None):
        token = _BUSY.set(True)
        try:
            payload, error, relevant = None, None, True
            call_context = None
            try:
                bound = inspect.signature(function).bind(*args, **kwargs)
                bound.apply_defaults()
                self._import_dependencies(bound.arguments)
                relevant = _has_data(bound.arguments) or any(id(v) in self.references for v in bound.arguments.values())
                if relevant:
                    payload = {"arguments": encode(dict(bound.arguments), self.references)}
                    if self.input_context is not None:
                        call_context = {
                            'page': self.input_context['page'],
                            'data_key': self.input_context['data_key'],
                            'widgets': dict(self.input_context['widgets'])}
            except (Unsupported, TypeError, ValueError, RecursionError, OverflowError) as exc:
                error = str(exc)
            result = function(*args, **kwargs)  # Return/exception semantics are unchanged.
            if relevant:
                if error:
                    self.errors.append(f'{function.__module__}.{function.__name__}: {error}')
                else:
                    i = len(self.calls)
                    module, name = identity or (function.__module__, function.__name__)
                    self.calls.append({'module': module, 'function': name, **payload})
                    _remember(result, [i], self.references, self.keep)
                    if call_context is not None:
                        self.call_inputs[i] = call_context
                    if self.on_record is not None:
                        self.on_record(self)
            return result
        finally:
            _BUSY.reset(token)

    def manifest(self):
        versions = {}
        requirements = (ROOT / 'requirements.txt').read_text().splitlines()
        packages = [re.split(r'[<>=!~\[; ]', line.strip())[0] for line in requirements
                    if line.strip() and not line.lstrip().startswith('#')]
        for package in packages:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = 'NOT INSTALLED'
        completed = any(call['function'] not in PREFLIGHT_ONLY for call in self.calls)
        errors = list(self.errors)
        if any(call['module'] == 'core.irt_dif34_bootstrap' for call in self.calls):
            errors.append('UNSUPPORTED: bootstrap DIF inference is gated by the UI; a raw-core replay must not expose suppressed p-values.')
        if not completed:
            errors.append('No completed calculation: preflight-only calls cannot export an analysis recipe.')
        return {'schema': 1, 'page': self.page, 'source_commit': source_commit(), 'runtime_sha256': runtime_hashes(self.calls),
                'python': sys.version.split()[0], 'packages': versions, 'calls': self.calls,
                'unsupported': errors,
                'preparation_history': 'UNAVAILABLE: exact post-preparation inputs are preserved; raw preprocessing steps are not guessed.',
                'input_stage': 'Exact inputs at public computation API boundary, after any UI filtering/recoding. Do not reapply preprocessing.',
                'seed': 'Only explicit seed/random_state arguments below; no invented seed or prior.',
                'status': 'GENERATED / UNVERIFIED' if completed and not errors else 'UNSUPPORTED'}


def recorded(function):
    if getattr(function, '__repro_recorded__', False):
        return function
    @wraps(function)
    def wrapper(*args, **kwargs):
        recorder = _ACTIVE.get()
        if recorder is None or _BUSY.get():
            return function(*args, **kwargs)
        return recorder.invoke(function, args, kwargs)
    wrapper.__repro_recorded__ = True
    return wrapper


def instrument(namespace=None):
    """Wrap existing public callables/aliases without changing any core source."""
    spaces = [namespace] if namespace is not None else []
    spaces += [vars(m) for name, m in list(sys.modules.items()) if m is not None and (name.startswith('core.') or name.startswith('ui.')) and name != __name__]
    for space in spaces:
        for name, function in list(space.items()):
            if inspect.isfunction(function) and function.__module__.startswith('core.') and function.__module__ != __name__ and not function.__name__.startswith('_'):
                space[name] = recorded(function)


# Reporting-layer instrumentation registered by ui.reproducible_capture (charts, reports.*).
# A late import must apply the same full instrumentation as begin(); otherwise a report
# module first imported inside the first click run is unrecorded until a second run.
EXTENSIONS = []


class _LateImportHook:
    """Instrument core/ui/reports modules first imported while a recorder is active (lazy imports inside a click
    handler), so the click run itself records every downstream public call; no second rerun is needed."""
    def find_spec(self, fullname, path=None, target=None):
        if _ACTIVE.get() is None or not fullname.startswith(('core.', 'ui.', 'reports.')) or fullname == __name__:
            return None
        import importlib.machinery
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None or not hasattr(spec.loader, 'exec_module'):
            return spec
        loader = spec.loader
        original = loader.exec_module
        def exec_module(module):
            original(module)
            if _ACTIVE.get() is not None:
                instrument()
                for extend in EXTENSIONS:
                    extend()
        loader.exec_module = exec_module
        return spec


if not any(isinstance(f, _LateImportHook) for f in sys.meta_path):
    sys.meta_path.insert(0, _LateImportHook())


def capture_view(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if _ACTIVE.get() is not None:
            instrument()
        return function(*args, **kwargs)
    return wrapper


def begin(page, namespace=None, previous=None, others=()):
    recorder = Recorder(page, previous, others)
    _ACTIVE.set(recorder)
    instrument(namespace)
    return recorder


def public_call(module, name, *args, **kwargs):
    """Record an existing library operation used inline, without reimplementing it."""
    function = importlib.import_module(module)
    for part in name.split('.'):
        function = getattr(function, part)
    recorder = _ACTIVE.get()
    if recorder is None or _BUSY.get():
        return function(*args, **kwargs)
    return recorder.invoke(function, args, kwargs, identity=(module, name))


def displayed(*values):
    """A page shows a cached result without passing it to another public call: link it to its producer.

    Only results whose producer was recorded on this page or in another page's latest run are imported; a mutable
    array/frame must still equal its recorded snapshot, so an edited or stale value is never attributed.
    """
    recorder = _ACTIVE.get()
    if recorder is None:
        return
    for value in values:
        source = recorder._source(value)
        if source is None or id(value) in recorder.references:
            continue
        entry = source.references[id(value)]
        if isinstance(entry, dict):
            try:
                if encode(value) != entry['snapshot']:
                    continue
            except (Unsupported, TypeError, ValueError, RecursionError, OverflowError):
                continue
            path = entry['path']
        else:
            path = entry
        index = recorder._import_call(path[0], source)
        _remember(value, [index] + path[1:], recorder.references, recorder.keep)


def restore_cached_producer(value, source=None):
    """Restore only an actual recorded producer; never import historical errors.

    Cache owners may retain the recorder which produced a derived value. A
    missing or changed snapshot returns False so the owner can recompute that
    postprocessing from its genuine dependencies. Existing current-run errors
    are untouched.
    """
    recorder = _ACTIVE.get()
    if recorder is None:
        return False
    others = recorder.others
    try:
        if source is not None and source is not recorder:
            recorder.others = (*others, source)
        displayed(value)
        entry = recorder.references.get(id(value))
        if entry is None:
            return False
        if isinstance(entry, dict):
            if encode(value) != entry['snapshot']:
                return False
            path = entry['path']
        else:
            path = entry
        return bool(path and isinstance(path[0], int) and
                    0 <= path[0] < len(recorder.calls))
    except (Unsupported, TypeError, ValueError, RecursionError, OverflowError):
        return False
    finally:
        recorder.others = others


def finish():
    recorder = _ACTIVE.get()
    _ACTIVE.set(None)
    if recorder is not None:
        recorder.finished = True
        recorder.previous, recorder.others = None, ()
    return recorder


@lru_cache(maxsize=1)
def source_commit():
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True, timeout=3).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 'UNKNOWN; see exact runtime_sha256'


def runtime_hashes(calls=()):
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('core', 'reports') for p in sorted((ROOT / folder).glob('*.py'))
            if not p.name.startswith('reproducible')}
    for path in _runtime_assets(calls):
        hashes[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


# Non-.py files read at runtime by called calculation modules (registry, evidence gates, R scripts). Without them a
# replay silently differs from the app (import failure, or evidence-gated outputs failing closed).
_MODULE_ASSETS = (
    ('core.frequency_qualified_intervals', ("validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_EVIDENCE.json","validation/global_output_closure/MASTER_FREQUENCY_PILOT_EVIDENCE.json","validation/global_output_closure/MASTER_FREQUENCY_PROTOCOL.json","validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_START.json")),
    ('core.binary_qualified_intervals', ('core/binary_observed_information.py','validation/global_output_closure/MASTER_BINWALD_AMENDED_EVIDENCE.json','validation/global_output_closure/MASTER_BINWALD_PILOT_EVIDENCE.json','validation/global_output_closure/MASTER_BINWALD_PROTOCOL.json','validation/global_output_closure/BINWALD_CONFIRMATION_START.json','validation/global_output_closure/BINWALD_COMPLETION_AMENDMENT.json','validation/global_output_closure/MASTER_BINWALD_CONFIRMATION_EVIDENCE.json','validation/global_output_closure/BINWALD_KERNEL_LOCK.json')),
    ('core.pcm_qualified_intervals', ('core/pcm_observed_information.py','validation/global_output_closure/MASTER_FOURTH_PCM_COVERAGE_EVIDENCE.json','validation/global_output_closure/MASTER_FOURTH_PCM_PILOT_EVIDENCE.json','validation/global_output_closure/MASTER_FOURTH_PCM_WALD_PROTOCOL.json','validation/global_output_closure/MASTER_FOURTH_PCM_CONFIRMATION_START.json','validation/global_output_closure/MASTER_FOURTH_PCM_KERNEL_LOCK.json')),
    ('core.mfrm_interaction_joint', ('validation/global_output_closure/MASTER_THIRD_INTERACTION_COMPLETE_PROOF.json','validation/global_output_closure/MASTER_THIRD_INTERACTION_MISSING_PROOF.json','validation/global_output_closure/MASTER_THIRD_INTERACTION_PROTOCOL.json','validation/global_output_closure/MASTER_THIRD_TAM_INTERACTION_DESIGN.json')),
    ('core.mfrm_native_uniform', ('validation/global_output_closure/MASTER_THIRD_MFRM_COMPLETE_PROOF.json','validation/global_output_closure/MASTER_THIRD_MFRM_MISSING_PROOF.json','validation/global_output_closure/MASTER_THIRD_MFRM_UNIFORM_PROTOCOL.json','validation/global_output_closure/MASTER_THIRD_MFRM_EXPANSION_PROTOCOL.json')),
    ('core.irt_rsm_person_methods', ('validation/global_output_batch2/RSM_EVIDENCE.json', 'validation/global_output_closure/MASTER_RSM_EVIDENCE.json', 'core/irt_observed_total.py')),
    ('core.generalizability_boundary', ('validation/global_output_closure/MASTER_GT_BOUNDARY_EVIDENCE.json',)),
    ('core.generalizability_advanced', ('core/generalizability_boundary.py', 'validation/global_output_closure/MASTER_GT_BOUNDARY_EVIDENCE.json')),
    ('core.irt_mirt_weighted', ('validation/global_output_closure/MASTER_M255_ITEM_POINT.json', 'validation/global_output_closure/MASTER_WLE_EVIDENCE.json', 'validation/global_output_batch2/mirt_wle_kernel.py', 'validation/global_output_closure/MASTER_EFA_ITEM_POINT.json', 'validation/global_output_closure/MASTER_CANONICAL_ROOT_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_WLE_SOURCE_GUARDS.json')),
    ('core.equating_intervals', ('validation/global_output_closure/MASTER_EG_COVERAGE_EVIDENCE.json','validation/equating/fixtures/ctt_eg.csv','validation/equating/fixtures/ctt_eg_unequal.csv')),
    ('ui.equating_view', ('validation/global_output_closure/MASTER_EG_COVERAGE_EVIDENCE.json','validation/equating/fixtures/ctt_eg.csv','validation/equating/fixtures/ctt_eg_unequal.csv','validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_EVIDENCE.json','validation/global_output_closure/MASTER_FREQUENCY_PILOT_EVIDENCE.json','validation/global_output_closure/MASTER_FREQUENCY_PROTOCOL.json','validation/global_output_closure/MASTER_FREQUENCY_CONFIRMATION_START.json')),
    ('core.reliability', ('validation/global_output_closure/MASTER_FELDT_EVIDENCE.json',)),
    ('core.irt_nominal_total', ('validation/global_output_closure/MASTER_SECOND_NRM_TOTAL_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_NRM_ITEM_POINT.json','validation/global_output_closure/MASTER_SECOND_NRM_KERNEL_LOCK.json')),
    ('core.equating_link_uncertainty', ('validation/global_output_closure/MASTER_PCM_LINK_EVIDENCE.json','validation/global_output_closure/LINK3PL_INSTANCE_EVIDENCE.json','validation/global_output_closure/MASTER_PCM_X_ITEM_POINT.json','validation/global_output_closure/MASTER_PCM_Y_ITEM_POINT.json','validation/global_output_closure/MASTER_SECOND_PCM_CURVE_EVIDENCE.json','validation/global_output_closure/master_pcm_curve.py','validation/global_output_closure/MASTER_SECOND_GRM_LINK_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_GPCM_LINK_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_POLY_KERNEL_LOCK.json')),
    ('core.rater_reliability', ('core/rater_methods.json', 'validation/rater_reliability/evidence.json')),
    ('core.mfrm_zstd', ('validation/global_output_closure/MASTER_THIRD_ZSTD_EVIDENCE.json','validation/global_output_closure/MASTER_THIRD_ZSTD_PROTOCOL.json')),
    ('core.mfrm_native_gh', ('validation/global_output_closure/MASTER_SECOND_MFRM_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_MFRM_BOUNDED_NEWTON_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_MFRM_SCORING_EVIDENCE.json','validation/global_output_closure/MASTER_SECOND_MFRM_KERNEL_LOCK.json')),
    ('core.mfrm_archived', ('validation/global_output_closure/MASTER_MFRM_ARCHIVED_EVIDENCE.json','examples/mfrm/four_facet.csv')),
    ('core.mfrm', ('scripts/mfrm_tam.R', 'validation/mfrm/evidence.json')),
    ('core.raschpy_mfrm', ('validation/raschpy_mfrm/evidence.json', 'validation/raschpy_mfrm/simulation.json',
                           'validation/raschpy_mfrm/simulation_v12.json', 'validation/raschpy_mfrm/simulation_v14.json')),
    ('core.dif', ('validation/lord_rasch_free_scale/results/report.json', 'tests/fixtures/irt_b10/data_dif1pl_uniform.csv')),
    ('core.irt', ('validation/evidence/binary_certification/CERTIFICATION.json',)),
)


def _runtime_assets(calls):
    path = ROOT / 'scripts' / 'gtheory_reml.R'
    needed = any(c.get('module')=='core.generalizability_advanced' and c.get('function')=='analyze' for c in calls)
    assets=[path] if needed and path.is_file() else []
    modules={str(c.get('module','')) for c in calls}
    for prefix, files in _MODULE_ASSETS:
        if any(m == prefix or m.startswith(prefix + '.') or (prefix in ('core.dif', 'core.irt') and m.startswith(prefix)) for m in modules):
            assets += [ROOT / f for f in files if (ROOT / f).is_file() and ROOT / f not in assets]
    for prefixes,files in (
        (('core.irt_masked_joint_information','core.irt_mirt_production'),('validation/mirt_missing/EVIDENCE.json','validation/mega_scientific_closure/B_EVIDENCE.json','validation/mega_scientific_closure/PROTOCOL.json','validation/mega_scientific_closure/joint_kernel.py','validation/mega_scientific_closure/information.py','validation/global_output_batch5/joint_kernel.py')),
        (('core.equating_shared_uncertainty','ui.equating_view'),('validation/mega_scientific_closure/A_EVIDENCE.json','validation/mega_scientific_closure/PROTOCOL.json','validation/mega_scientific_closure/see_kernel.py'))):
        if modules.intersection(prefixes):
            for relative in files:
                asset=ROOT/relative
                if asset.is_file() and asset not in assets:assets.append(asset)
    if modules.intersection({'core.irt_masked_univariate','core.polytomous_observed_uncertainty'}):
        proof=ROOT/'validation/poly_recovery/routes.json'
        if proof.is_file():assets.append(proof)
    if 'core.irt_masked_univariate' in modules:
        for relative in ('validation/global_output_closure/MAP4PL_INFORMATION_EVIDENCE.json','core/map4pl_observed_information.py','validation/global_output_closure/MAP3PL_INFORMATION_EVIDENCE.json','validation/global_output_closure/RECOVERY3PL_INFORMATION_EVIDENCE.json','validation/mega_scientific_closure_iii/GPCM_INFORMATION.json','core/irt_gpcm_joint_refinement.py','validation/mega_scientific_closure_ii/GRM_INFORMATION.json','validation/mega_scientific_closure_ii/GRM_EAP.json','validation/mega_scientific_closure/U_EVIDENCE.json','validation/mega_scientific_closure/PARTIAL_EAP_EVIDENCE.json','validation/mega_scientific_closure/univariate_kernel.py','validation/global_output_batch5/joint_kernel.py','validation/binary_methods/EVIDENCE.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if modules.intersection({'core.equating_link_uncertainty','ui.equating_view'}):
        for relative in ('validation/mega_scientific_closure/L_EVIDENCE.json','validation/mega_scientific_closure/U_EVIDENCE.json','validation/mega_scientific_closure/link_kernel.py','validation/mega_scientific_closure/univariate_kernel.py','validation/global_output_batch5/joint_kernel.py'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    person_needed=any(c.get('module') in ('core.irt_binary_persons','core.irt_binary_patterns') for c in calls)
    person_proof=ROOT/'validation'/'evidence'/'irt_closure'/'P2_CERTIFICATION.json'
    if person_needed and person_proof.is_file():assets.append(person_proof)
    p3_needed=any(c.get('module') in ('core.irt_sx2_scoped','core.irt_4pl_itemfit','core.irt_library_diagnostics') for c in calls)
    if p3_needed:
        for relative in ('validation/p3_empirical/constrained.py','validation/p3_empirical/kernel.py',
                         'validation/p3_sx2_analytic/kernel.py','validation/evidence/p3_empirical/CERTIFICATION.json',
                         'validation/evidence/p3_4pl_closure/CERTIFICATION.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module')=='core.irt_global_fit' for c in calls):
        global_proof=ROOT/'validation/evidence/binary_global_fit/CERTIFICATION.json'
        frozen=tuple(json.loads(global_proof.read_text()).get('scientific_source_blobs',{})) if global_proof.is_file() else ()
        for relative in frozen+('validation/binary_global_fit/kernel.py','validation/binary_global_fit/analysis.py',
                         'validation/p3_empirical/constrained.py','validation/p3_empirical/kernel.py',
                         'validation/p3_sx2_analytic/kernel.py','validation/evidence/binary_global_fit/CERTIFICATION.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module') in ('core.polytomous_inference','core.polytomous_certification','core.polytomous_observed_uncertainty','core.irt_masked_univariate') for c in calls):
        for relative in ('validation/evidence/p4_confirm/REPORT.json','validation/p4_confirm/PROTOCOL.json','validation/p4_confirm/RUN.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module') in ('core.polytomous_observed_uncertainty','core.polytomous_inference','core.irt_masked_univariate') for c in calls):
        for relative in ('validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json','validation/global_output_batch3/ITEM_COVARIANCE_PROTOCOL.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module') in ('core.irt_mirt_3d_information','core.irt_mirt_3d_nominal_information','core.irt_mirt_production') for c in calls):
        for relative in ('validation/mega_scientific_closure_ii/NOMINAL_INFORMATION.json','validation/mega_scientific_closure_ii/PROTOCOL.json','validation/mega_scientific_closure_ii/joint_kernel.py','validation/global_output_batch8/EVIDENCE.json','validation/global_output_batch8/PROTOCOL.json','validation/global_output_batch7/EVIDENCE.json','validation/global_output_batch7/PROTOCOL.json','validation/global_output_batch7/joint_kernel.py','validation/global_output_batch5/joint_kernel.py'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module') in ('core.irt_mirt_categorical_information','core.irt_mirt_production') for c in calls):
        for relative in ('validation/global_output_batch6/EVIDENCE.json','validation/global_output_batch6/PROTOCOL.json','validation/global_output_batch6/joint_kernel.py','validation/global_output_batch5/joint_kernel.py'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module') in ('core.irt_mirt_joint_information','core.irt_mirt_production') for c in calls):
        for relative in ('validation/global_output_batch5/EVIDENCE.json','validation/global_output_batch5/PROTOCOL.json','validation/global_output_batch5/M2PL_EXTENSION.json','validation/global_output_batch5/joint_kernel.py'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module') in ('core.equating_kernel_uncertainty','core.irt_binary_map_curvature','core.irt_nominal_fit','reports.irt_2pl_academic_docx') for c in calls):
        for relative in ('validation/global_output_batch4/EVIDENCE.json','validation/global_output_batch4/PROTOCOL.json','validation/global_output_batch4/POSTERIOR_REFERENCE_AMENDMENT.json','validation/global_output_batch5/EVIDENCE.json','validation/global_output_batch5/PROTOCOL.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if any(c.get('module')=='core.equating_uncertainty' for c in calls):
        asset=ROOT/'validation/global_output_batch3/SEE_EVIDENCE.json'
        if asset.is_file() and asset not in assets:assets.append(asset)
    if any(str(c.get('module','')).startswith('core.irt_mirt_') for c in calls):
        for relative in ('validation/mirt_stage1/criteria.json','validation/mirt_stage1/phase1_evidence.json',
                         'validation/mirt_stage1/expansion_original_evidence.json','validation/SCIENTIFIC_CERTIFICATION_POLICY.md',
                         'validation/mirt_core_production/NRM_COLD_REFERENCE.json','validation/mirt_core_production/NRM_COLD_RAW.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    if modules.intersection({'core.irt_global_fit', 'core.irt_python_mirt_adapter', 'core.frequency_qualified_intervals', 'core.equating_shared_uncertainty', 'core.equating_ctt', 'ui.equating_view'}):
        for relative in ('validation/source_reversal.py', 'validation/SOURCE_REVERSALS.json',
                         'validation/source_pins.py', 'validation/SOURCE_AMENDMENTS.json',
                         'validation/performance/PRODUCTION_AMENDMENT.json'):
            asset=ROOT/relative
            if asset.is_file() and asset not in assets:assets.append(asset)
    return assets


def python_code(manifest):
    """Standalone script with embedded exact inputs and optional JSON data path."""
    if manifest['status'] == 'UNSUPPORTED':
        return None
    # Embed the small codec, not an estimator. Runtime core is shipped in the ZIP.
    codec = '\n\n'.join(inspect.getsource(f) for f in (Unsupported, decode))
    data = json.dumps(manifest, ensure_ascii=False, allow_nan=False)
    return f'''# PsikoAnaliz reproducible analysis — GENERATED / UNVERIFIED
# Scientific equivalence/certification is not implied by code generation.
# Offline: extract ZIP; install requirements-repro.txt; run python analysis.py
# Without ZIP the pinned public calculation sources are fetched once (never your data).
# Input is the exact post-preparation analysis input. Original labels/settings are in JSON.
# Optional replacement: python analysis.py /path/to/analysis-input.json
import hashlib, importlib, inspect, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

{codec}

MANIFEST = json.loads({data!r})
if len(sys.argv) > 1:
    MANIFEST = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
# The adjacent runtime contains the pinned existing project calculation APIs.
RUNTIME = Path(__file__).resolve().parent / "runtime"
if not (RUNTIME / "core").is_dir():
    import io, tempfile, urllib.request, zipfile
    commit = MANIFEST["source_commit"]
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise SystemExit("No pinned source commit: extract the accompanying offline ZIP.")
    url = "https://codeload.github.com/Tatung40/psikoanaliz/zip/" + commit
    RUNTIME = Path(tempfile.mkdtemp(prefix="psikoanaliz-runtime-"))
    # Stream to disk. Materialize only manifest members verified below.
    with tempfile.TemporaryFile() as source:
        with urllib.request.urlopen(url, timeout=90) as response:
            while chunk := response.read(1024 * 1024):
                if source.tell() + len(chunk) > 256 * 1024**2:
                    raise SystemExit("Source archive exceeds 256 MiB. Use the offline ZIP.")
                source.write(chunk)
        with zipfile.ZipFile(source) as archive:
            prefix = "psikoanaliz-" + commit + "/"
            remaining = 256 * 1024**2
            for name in MANIFEST["runtime_sha256"]:
                relative = Path(name)
                if relative.anchor or ".." in relative.parts:
                    raise SystemExit("Invalid runtime path")
                item = archive.getinfo(prefix + relative.as_posix())
                remaining -= item.file_size
                if remaining < 0:
                    raise SystemExit("Expanded source limit exceeded")
                target = RUNTIME / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(item))
for relative, expected in MANIFEST["runtime_sha256"].items():
    if hashlib.sha256((RUNTIME / relative).read_bytes()).hexdigest() != expected:
        raise SystemExit("Calculation source hash mismatch: " + relative)
results = []

def _replay_call(call):
    function = importlib.import_module(call["module"])
    for part in call["function"].split("."):
        function = getattr(function, part)
    bound = inspect.signature(function).bind_partial()
    bound.arguments.update(decode(call["arguments"], results))
    result = function(*bound.args, **bound.kwargs)
    results.append(result)
    print("\\n", call["module"] + "." + call["function"])
    print(result)

_saved_path = sys.path[:]
try:
    sys.path.insert(0, str(RUNTIME))
    for call in MANIFEST["calls"]:
        _replay_call(call)
finally:
    sys.path[:] = _saved_path
print("Execution complete; numerical verification requires comparison to original outputs.")
'''


def bundle(manifest, python):
    """Offline calculation sources + exact inputs. Never uploads user data."""
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('analysis.py', python)
        archive.writestr('analysis-input.json', json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2))
        requirements = (ROOT / 'requirements.txt').read_text()
        pinned = '\n'.join(f'{k}=={v}' for k, v in manifest['packages'].items() if v != 'NOT INSTALLED')
        archive.writestr('requirements-repro.txt', requirements + '\n# Captured runtime versions\n' + pinned + '\n')
        # Existing local calculation modules, not an invented equivalent engine.
        for directory in ('core', 'reports'):
            for path in sorted((ROOT / directory).glob('*.py')):
                archive.write(path, 'runtime/' + path.relative_to(ROOT).as_posix())
        present = set(archive.namelist())
        for path in _runtime_assets(manifest.get('calls',())):
            name = 'runtime/' + path.relative_to(ROOT).as_posix()
            if name not in present:
                archive.write(path, name)
                present.add(name)
        # Licence, attribution and citation notices conveyed with the project sources (no licence is inferred).
        for notice in ['LICENSE', 'COPYRIGHT_NOTICE.md', 'THIRD_PARTY_LICENSES.md', 'REFERENCES.md', 'CITATION.cff',
                       *sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'licenses' / 'upstream').glob('*'))]:
            if (ROOT / notice).is_file() and notice not in present:
                archive.write(ROOT / notice, notice)
                present.add(notice)
        archive.writestr('README.txt', 'Licence, copyright and citation notices: see COPYRIGHT_NOTICE.md and THIRD_PARTY_LICENSES.md.\n'
                         'Exact prepared inputs are embedded in analysis.py and analysis-input.json.\n'
                         'Do not reapply category coding, filtering or missing-value preprocessing.\n'
                         'Install requirements-repro.txt in a virtual environment. No packages are installed automatically.\n'
                         'Python reuses the bundled PsikoAnaliz engine; this is not an independent reference.\n'
                         'Only REML G-theory calls additionally require R, lme4 2.1-0 and jsonlite; no auto-install.\n'
                         'TAM-based MFRM calls additionally require R and TAM; Python reproduction of R-backed steps is UNVERIFIED here.\n'
                         'Code generation is not scientific validation.\n')
    return output.getvalue()
