"""Table and file exports of the recorded R lme4 analyses (validation evidence); the page is ui/gtheory_view.py."""
import json

from core import generalizability as gt
from core import generalizability_advanced as ga
from core.generalizability_boundary import fingerprint as _legacy_fingerprint
from ui.i18n import current as locale, export_bytes, translate
from ui.dimensionality_localfit_view import _safe, _xlsx, _zip, _png_lines  # noqa: F401  (_zip: used by callers)


def boundary_fingerprint():
    import hashlib
    return _legacy_fingerprint() + tuple(hashlib.sha256((ga.ROOT / p).read_bytes()).hexdigest()
                                         for p in ("core/generalizability_face.py", "scripts/gtheory_reml.R"))


PAGE = 'Genellenebilirlik Kuramı (G ve D Çalışmaları)'


def exports(result, target, tables=None):
    tables = gt.report_tables(result, target) if tables is None else tables
    tables = {**tables, **{name:result[name] for name in ('diagnostics','random_effects','profile_ci') if name in result}}
    method = result["method"]
    if method.startswith(ga.METHOD):
        method = translate(ga.METHOD) + translate(method[len(ga.METHOD):])
    else:
        method = translate(method)
    report = (translate(PAGE) + translate("\nDurum: ") + result["status"] + "\n" + method +
              translate("\n\nBirey katsayıları:\n") + result['g'].to_string(na_rep="—") +
              translate("\nHata varyansları ve SEM:\n") + result['errors'].to_string(na_rep="—") +
              (translate("\nHata bütçesi (σ²/n′, sıfıra kırpılmış bileşenler):\n") + result['budget'].to_string() if 'budget' in result else '') +
              translate(f'\nHedef: {target:.3f}; D senaryoları:\n') + tables['d'].to_string(index=False))
    files = {f'{k}.csv': _safe(v).to_csv(index=True).encode('utf-8-sig') for k, v in tables.items()}
    files['G_D.xlsx'] = _xlsx(tables)
    files['RAPOR.txt'] = report.encode('utf-8')
    files['settings.json'] = json.dumps(result['settings'], ensure_ascii=False, indent=2).encode()
    files['engine.log'] = result['log'].encode()
    files['variance.png'] = _png_lines(list(range(len(result['variance']))),
        {translate('Ham varyans'): result['variance'].Variance.to_numpy(),
         translate('Katsayılarda kullanılan'): result['variance'].coefficient_variance.to_numpy()},
        translate('Varyans bileşenleri (CSV sırası)'), translate('Bileşen'), translate('Varyans'))
    files['D.png'] = _png_lines(list(range(1, len(result['d']) + 1)),
        {'Eρ²': result['d']['rho^2'], 'Φ': result['d']['phi^2']},
        translate('D çalışması'), translate('Senaryo'), translate('Katsayı'))
    if locale() == "en":
        files = {k: export_bytes(v, k, locale="en") for k, v in files.items()}
    return tables, files, report
