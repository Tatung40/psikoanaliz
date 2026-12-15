"""Resolved Python dependency/license inventory with strict SPDX evaluation and fail-closed policy.

usage: python tools/license_inventory.py [--write] [--check | --release]
For every installed distribution reachable from requirements.txt (transitively):
  * declared licence = wheel License-Expression, else a License field that parses as a strict SPDX
    expression, else a manual SPDX determination in licenses/policy.json that is pinned to the exact
    version and to the SHA-256 of the reviewed licence file (any change invalidates it);
  * bundled components = every "License: <...>" line inside the wheel's licence files (e.g. GCC
    runtime libraries in NumPy/SciPy wheels), AND-ed with the declared licence; free-text lines must be
    mapped to SPDX ids (or LicenseRef-*) in policy bundled_text_map for the exact version, else UNKNOWN;
  * the expression is parsed strictly with the SPDX licence list (license-expression); unknown ids fail.
An expression is ALLOWED only if it evaluates to true when every permissive id is true (OR = any, AND =
all; "X WITH exception" counts as X). Otherwise it must be RECORDED for the exact version (facts only)
and, for --release, APPROVED by an owner/legal record. --check fails on UNKNOWN or unrecorded terms;
--release additionally fails on RECORDED-but-unapproved terms. No status is a legal clearance.
"""
import hashlib, json, re, sys
from importlib import metadata
from pathlib import Path
from license_expression import get_spdx_licensing, LicenseSymbol, LicenseWithExceptionSymbol

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / 'licenses' / 'policy.json').read_text())
OUT = ROOT / 'licenses' / 'python_inventory.json'
SPDX = get_spdx_licensing()


def _name(req):
    return re.split(r'[\s<>=!~;\[(]', req.strip(), maxsplit=1)[0].lower().replace('_', '-')


def _marker_ok(req):
    if ';' not in req:
        return True
    from packaging.requirements import Requirement
    r = Requirement(req)
    return r.marker is None or r.marker.evaluate({'extra': ''})


def closure():
    roots = [_name(l) for l in (ROOT / 'requirements.txt').read_text().splitlines() if l.strip() and not l.strip().startswith('#')]
    seen, todo = {}, list(roots)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        try:
            seen[n] = metadata.distribution(n)
        except metadata.PackageNotFoundError:
            seen[n] = None
            continue
        todo += [_name(r) for r in (seen[n].requires or []) if _marker_ok(r)]
    return roots, seen


def strict(expr):
    """SPDX-list ids only, plus LicenseRef-* ids explicitly declared in policy license_refs."""
    try:
        parsed = SPDX.parse(expr, strict=True)
        unknown = SPDX.unknown_license_keys(parsed)
    except Exception:
        return None
    return parsed if all(k in POLICY['license_refs'] for k in unknown) else None


def permissive(node):
    if isinstance(node, LicenseWithExceptionSymbol):
        return node.license_symbol.key in POLICY['permissive_spdx']
    if isinstance(node, LicenseSymbol):
        return node.key in POLICY['permissive_spdx']
    values = [permissive(a) for a in node.args]
    return any(values) if node.operator.strip() == 'OR' else all(values)


def describe(n, d):
    m = d.metadata
    files = sorted({str(f) for f in (d.files or []) if re.search(r'(LICEN[CS]E|COPYING|NOTICE)', f.name, re.I)})
    bundled = []
    for f in files:
        p = Path(d.locate_file(f))
        if p.is_file():
            bundled += re.findall(r'^License:\s*(.+?)\s*$', p.read_text(errors='ignore'), re.M)
    declared, basis = (m.get('License-Expression') or '').strip(), 'License-Expression'
    if not declared and strict((m.get('License') or '').strip()):
        declared, basis = m.get('License').strip(), 'License field (strict SPDX)'
    manual = POLICY['manual_spdx'].get(n)
    if not declared and manual and manual['version'] == d.version:
        p = Path(d.locate_file(manual['license_file']))
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == manual['sha256']:
            declared, basis = manual['spdx'], 'manual SPDX (pinned version + licence-file hash)'
    bmap = POLICY['bundled_text_map'].get(n, {})
    bundled = [bmap['map'].get(t, t) if bmap.get('version') == d.version else t for t in bundled]
    terms = [t for t in [declared] + sorted(set(bundled)) if t]
    expr = ' AND '.join(f'({t})' for t in terms) if terms else None
    parsed = strict(expr) if expr else None
    if not declared or parsed is None:
        status = 'UNKNOWN'
    elif permissive(parsed):
        status = 'ALLOWED'
    elif POLICY['approved'].get(n, {}).get('version') == d.version:
        status = 'APPROVED'
    elif POLICY['recorded'].get(n, {}).get('version') == d.version:
        status = 'RECORDED (not approved)'
    else:
        status = 'UNRECORDED NON-PERMISSIVE'
    return {'version': d.version, 'declared': declared or None, 'declared_basis': basis if declared else None,
            'bundled_component_licenses': sorted(set(bundled)), 'effective_expression': str(parsed) if parsed is not None else expr,
            'license_files': files, 'status': status}


def main():
    roots, seen = closure()
    inv = {n: ({'status': 'NOT INSTALLED'} if d is None else {**describe(n, d), 'direct': n in roots}) for n, d in sorted(seen.items())}
    if '--write' in sys.argv:
        OUT.write_text(json.dumps({'environment': {'python': sys.version.split()[0], 'platform': sys.platform}, 'packages': inv}, indent=1, ensure_ascii=False) + '\n')
    fail = {'UNKNOWN', 'UNRECORDED NON-PERMISSIVE', 'NOT INSTALLED'} | ({'RECORDED (not approved)'} if '--release' in sys.argv else set())
    counts = {}
    for v in inv.values():
        counts[v['status']] = counts.get(v['status'], 0) + 1
    print(len(inv), 'distributions', counts)
    for n, v in inv.items():
        if v['status'] not in ('ALLOWED',):
            print(f"  {n} {v.get('version', '')}: {v['status']} :: {v.get('effective_expression')}")
    if ('--check' in sys.argv or '--release' in sys.argv) and any(v['status'] in fail for v in inv.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
