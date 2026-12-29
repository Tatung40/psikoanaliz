"""Reporting-only extension of the existing recorder; estimation sources stay frozen."""
import inspect
import sys
import hashlib
import io
import zipfile
from pathlib import Path
from core import reproducible as base

# Only existing public computations, never export/UI/RAG functions indiscriminately.
REPORT_COMPUTATIONS={
    'reports.irt_b14_report':{'category_frequencies','quality_report','summary_metadata','report_tables'},
    'reports.irt_b14_narrative':{'guided_report'},
    'reports.irt_b14_audit':{'interpretation_audit'},
}


def instrument(namespace=None):
    base.instrument(namespace)
    _report_layer(namespace)


def _report_layer(namespace=None):
    raw={}  # unwrapped function -> recorded wrapper, to rebind aliases imported before wrapping
    charts=sys.modules.get('ui.charts')
    if charts is not None:
        for name,function in list(vars(charts).items()):
            if name.startswith('plot_') and inspect.isfunction(function) and function.__module__=='ui.charts':
                wrapped=base.recorded(function);setattr(charts,name,wrapped)
                if wrapped is not function:raw[function]=wrapped
                if namespace is not None and name in namespace:namespace[name]=wrapped
    for module_name,module in list(sys.modules.items()):
        if module is None or not module_name.startswith('reports.'):continue
        for name,function in list(vars(module).items()):
            if not inspect.isfunction(function):continue
            core_alias=(function.__module__.startswith('core.') and
                        function.__module__ not in ('core.reproducible',__name__) and
                        not function.__name__.startswith('_'))
            if core_alias or name in REPORT_COMPUTATIONS.get(module_name,()):
                wrapped=base.recorded(function);setattr(module,name,wrapped)
                if wrapped is not function:raw[function]=wrapped
    if not raw:return
    # `from reports.x import f` / `from ui.charts import plot_f` in views (and app.py) captured the raw function.
    spaces=[vars(m) for n,m in list(sys.modules.items()) if m is not None and (n.startswith('ui.') or n.startswith('reports.'))]
    if namespace is not None:spaces.append(namespace)
    for space in spaces:
        for name,value in list(space.items()):
            if inspect.isfunction(value) and value in raw:space[name]=raw[value]


if _report_layer not in base.EXTENSIONS:base.EXTENSIONS.append(_report_layer)


def begin(page,namespace=None,previous=None,others=()):
    recorder=base.begin(page,namespace,previous,others)
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is not None:
        import streamlit as st
        pages=st.session_state.setdefault("_repro_pages",{})
        # Capture the session-local dictionary once. Publishing a completed call
        # must not invoke a Streamlit yield point before its result is cached.
        recorder.on_record=lambda completed: pages.__setitem__(completed.page,completed)
    instrument(namespace)
    return recorder


def replay_manifest(recorder):
    manifest=recorder.manifest()
    modules={c['module'] for c in manifest['calls']}
    if 'ui.charts' in modules:
        for relative in ('ui/charts.py',):
            manifest['runtime_sha256'][relative]=hashlib.sha256((base.ROOT/relative).read_bytes()).hexdigest()
    if 'core.irt_rasch_wright' in modules:   # wright_figure lazily imports the shared Wright map builder
        for relative in ('ui/__init__.py', 'ui/presentation.py', 'ui/i18n.py', 'ui/locales/messages.json', 'ui/locales/release.json', 'ui/wright_map.py'):
            manifest['runtime_sha256'][relative]=hashlib.sha256((base.ROOT/relative).read_bytes()).hexdigest()
    if 'ui.equating_view' in modules:
        for relative in ('ui/__init__.py', 'ui/presentation.py', 'ui/i18n.py', 'ui/locales/messages.json', 'ui/locales/release.json', 'ui/equating_view.py', 'core/reproducible.py'):
            manifest['runtime_sha256'][relative]=hashlib.sha256((base.ROOT/relative).read_bytes()).hexdigest()
    if any((c["module"],c["function"]) in {
        ("core.polytomous_observed_uncertainty","review"),
        ("core.irt_masked_univariate","curvature"),
        ("core.irt_masked_univariate","observed_EAP")
    } for c in manifest["calls"]):
        for relative in ("validation/poly_recovery/routes.json",
                         "validation/evidence/p4_confirm/REPORT.json",
                         "validation/p4_confirm/PROTOCOL.json","validation/p4_confirm/RUN.json",
                         "validation/global_output_batch3/ITEM_COVARIANCE_EVIDENCE.json",
                         "validation/global_output_batch3/ITEM_COVARIANCE_PROTOCOL.json"):
            path=base.ROOT/relative
            if path.is_file():
                manifest["runtime_sha256"][relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    # A raw-core replay must carry the very same reference gate as the UI.
    if modules & {'core.dif_center','core.dif_lord_rasch'}:
        for relative in ('validation/lord_rasch_free_scale/results/report.json',
                         'tests/fixtures/irt_b10/data_dif1pl_uniform.csv'):
            path=base.ROOT/relative
            if path.is_file():manifest['runtime_sha256'][relative]=hashlib.sha256(path.read_bytes()).hexdigest()
    return manifest


def python_code(manifest):
    code=base.python_code(manifest)
    if code is None:return None
    # Windows redirected stdout may use a code page that cannot print θ.
    # Only the standalone script changes its own stream, never the host app.
    if "validation/poly_recovery/routes.json" in manifest["runtime_sha256"]:
        code=code.replace("MANIFEST = json.loads(", """if __name__ == "__main__" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
MANIFEST = json.loads(""",1)
    # Same existing pinned source fallback, with an exact manifest allowlist.
    old='if not parts or parts[0] not in ("core", "reports") or ".." in parts or not item.filename.endswith(".py"):'
    new='if not parts or ".." in parts or "/".join(parts) not in MANIFEST["runtime_sha256"]:'
    return code.replace(old,new)


def bundle(manifest,python):
    payload=io.BytesIO(base.bundle(manifest,python))
    with zipfile.ZipFile(payload,'a',zipfile.ZIP_DEFLATED) as archive:
        present=set(archive.namelist())
        for relative in manifest['runtime_sha256']:
            name='runtime/'+relative
            if name not in present:archive.write(base.ROOT/relative,name)
    return payload.getvalue()
