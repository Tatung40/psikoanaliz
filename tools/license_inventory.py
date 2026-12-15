"""Resolved Python dependency/license inventory with fail-closed policy check (no network, no legal conclusions).

usage: python tools/license_inventory.py [--write] [--check]
Walks the installed distributions reachable from requirements.txt (transitively, including active
environment markers), reads License-Expression / License / Trove classifiers / license files from the
installed metadata, and classifies each package with licenses/policy.json. --check exits non-zero
for any package whose license cannot be determined or is neither allow-listed nor explicitly
recorded as a reviewed exception for that exact version.
"""
import json, re, sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / 'licenses' / 'policy.json').read_text())
OUT = ROOT / 'licenses' / 'python_inventory.json'


def _name(req):
    return re.split(r'[\s<>=!~;\[(]', req.strip(), maxsplit=1)[0].lower().replace('_', '-')


def _marker_ok(req):
    if ';' not in req:
        return True
    try:
        from packaging.requirements import Requirement
        r = Requirement(req)
        return r.marker is None or r.marker.evaluate({'extra': ''})
    except Exception:
        return True


def closure():
    roots = [_name(l) for l in (ROOT / 'requirements.txt').read_text().splitlines() if l.strip() and not l.strip().startswith('#')]
    seen, todo = {}, list(roots)
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        try:
            d = metadata.distribution(n)
        except metadata.PackageNotFoundError:
            seen[n] = None
            continue
        seen[n] = d
        todo += [_name(r) for r in (d.requires or []) if _marker_ok(r)]
    return roots, seen


def describe(d):
    m = d.metadata
    classifiers = [c.split(' :: ', 2)[-1] for c in m.get_all('Classifier') or [] if c.startswith('License ::')]
    files = sorted({str(f) for f in (d.files or []) if re.search(r'(LICEN[CS]E|COPYING|NOTICE|AUTHORS)', f.name, re.I)})
    field = (m.get('License') or '').strip()
    expr = (m.get('License-Expression') or '').strip()
    return {'version': d.version, 'license_expression': expr or None,
            'license_field': field[:200] if field and field.upper() != 'UNKNOWN' and len(field) < 2000 else (('<full text in metadata>' if field else None)),
            'classifiers': classifiers, 'license_files': files}


def classify(name, info):
    exc = POLICY['reviewed_exceptions'].get(name)
    if exc and exc['version'] == info['version']:
        return 'EXCEPTION: ' + exc['status']
    text = ' '.join(filter(None, [info['license_expression'], info['license_field'] if info['license_field'] != '<full text in metadata>' else None] + info['classifiers']))
    if not text:
        return 'UNKNOWN'
    if re.search(POLICY['copyleft_pattern'], text, re.I):
        return 'COPYLEFT: REVIEW REQUIRED'
    if re.search(POLICY['allow_pattern'], text, re.I):
        return 'ALLOWED'
    return 'UNCLASSIFIED'


def main():
    roots, seen = closure()
    inv = {}
    for n, d in sorted(seen.items()):
        if d is None:
            inv[n] = {'status': 'NOT INSTALLED'}
            continue
        info = describe(d)
        info['direct'] = n in roots
        info['status'] = classify(n, info)
        inv[n] = info
    env = {'python': sys.version.split()[0], 'platform': sys.platform}
    if '--write' in sys.argv:
        OUT.write_text(json.dumps({'environment': env, 'packages': inv}, indent=1, ensure_ascii=False) + '\n')
    bad = {n: v['status'] for n, v in inv.items() if not v['status'].startswith(('ALLOWED', 'EXCEPTION'))}
    print(f"{len(inv)} distributions; {len(bad)} unresolved")
    for n, s in sorted(bad.items()):
        print(f"  {n} {inv[n].get('version', '')}: {s}")
    if '--check' in sys.argv and bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
