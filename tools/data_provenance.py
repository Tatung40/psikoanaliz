"""Group the RIGHTS-UNVERIFIED datasets/assets of licenses/provenance_register.csv by evidenced origin.

Evidence tiers (no provenance is inferred from names alone):
  GENERATED: a tracked code file writes this exact file name (write call on the same line, or a writer whose
             output directory is the file's directory and whose text names the file);
  EXTERNAL-NAMED: path or a referencing comment names a known external dataset (rights must be confirmed);
  GENERATED-GROUP: a seeded/simulating script names the file's directory and writes files;
  COMMIT-GENERATOR: the file's first commit also adds a script that writes files and names the file, its directory
             or its parent directory (the output was committed together with the code that produced it);
  PATTERN-GENERATOR: a script in the same validation project (or added, possibly later deleted, in the first commit,
             read from that commit) writes files and contains the file's name suffix of >=2 '_' parts or its full name
             (writers that build names with paste0/f-strings);
  UNRESOLVED: no evidence found.
Output: licenses/data_provenance.csv
"""
import csv, re, subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITE = re.compile(r'(to_csv|to_excel|write\.csv|write_csv|savefig|write_image|writeLines|writestr|write_text|write_bytes|open\([^)]*[\'"]w|saveRDS|fwrite|xlsx|cat\()', re.I)
EXTERNAL = re.compile(r'(lsat|sat_?act|bfi|wine|science|verbal|LSAT6|LSAT7|deAyala|mirt::|data\(|psych::|ltm::|TAM::data|kequate::|equate::|ACTmath|KBneat|dichotomous_data_set)', re.I)


def main():
    rows = [r for r in csv.DictReader(open(ROOT / 'licenses' / 'provenance_register.csv')) if r['origin_status'].startswith('RIGHTS')]
    code = {}
    for f in subprocess.run(['git', 'ls-files', '*.py', '*.R', '*.r', '*.sh', '*.yml'], capture_output=True, text=True, cwd=ROOT).stdout.split():
        try:
            code[f] = (ROOT / f).read_text(errors='ignore').splitlines()
        except OSError:
            pass
    tracked = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, cwd=ROOT).stdout.split()
    basecount = defaultdict(int)
    for t in tracked: basecount[Path(t).name] += 1
    out = []
    for r in rows:
        path = r['path']; base = Path(path).name; stem = Path(path).stem
        # A repeated file name is only matched together with its directory name (or full path).
        needle = base if basecount[base] == 1 else None
        parent = Path(path).parent.name
        gen, ext = [], []
        for f, lines in code.items():
            for i, line in enumerate(lines):
                hit = (path in line) or (needle and needle in line) or (needle is None and base in line and parent in ''.join(lines[max(0, i - 3):i + 4]))
                if hit:
                    if WRITE.search(line) or any(WRITE.search(l) for l in lines[max(0, i - 3):i + 4]):
                        gen.append(f'{f}:{i + 1}')
                    if EXTERNAL.search(line):
                        ext.append(f'{f}:{i + 1}')
        if EXTERNAL.search(path.replace('validation-output', '')):
            ext.append('path')
        tier = 'GENERATED' if gen and not ext else 'EXTERNAL-NAMED' if ext else 'UNRESOLVED'
        out.append([path, r['sha256'], r['kind'], r['first_commit'], tier, ' '.join(sorted(set(gen))[:3]), ' '.join(sorted(set(ext))[:3])])
    # Group-level pass: a tracked script that names the file's directory (last two components), writes files
    # and is seeded/simulating. Evidence is recorded; tier GENERATED-GROUP is weaker than file-level GENERATED.
    SIM = re.compile(r'(seed|simulat|rng|default_rng|set\.seed|synthetic|generate)', re.I)
    for o in out:
        if o[4] != 'UNRESOLVED':
            continue
        d = Path(o[0]).parent; key = '/'.join(d.parts[-2:]) if len(d.parts) > 1 else d.name
        hits = [f for f, lines in code.items() if not f.startswith('tests/test_') and
                any(key in l for l in lines) and any(WRITE.search(l) for l in lines) and any(SIM.search(l) for l in lines)]
        if hits:
            o[4] = 'GENERATED-GROUP'; o[5] = ' '.join(sorted(hits)[:3])
    # Commit-level pass (weaker than GENERATED, recorded separately).
    added = {}
    for o in out:
        if o[4] != 'UNRESOLVED':
            continue
        c = o[3]
        if c not in added:
            names = subprocess.run(['git', 'show', '--name-only', '--diff-filter=A', '--format=', c], capture_output=True, text=True, cwd=ROOT).stdout.split()
            added[c] = [n for n in names if re.search(r'\.(R|py|sh|js|mjs)$', n) and (ROOT / n).exists()]
        p = Path(o[0]); keys = {p.name, p.stem, p.parent.name, p.parent.parent.name} - {'', 'results', 'evidence', 'output'}
        hits = []
        for sc in added[c]:
            t = (ROOT / sc).read_text(errors='ignore')
            if WRITE.search(t) and any(k in t for k in keys):
                hits.append(sc)
        if hits:
            o[4] = 'COMMIT-GENERATOR'; o[5] = ' '.join(sorted(hits)[:3])
    def suffixes(name):
        parts = name.split('_'); return {name} | {'_'.join(parts[i:]) for i in range(1, len(parts) - 1)}
    cache = {}
    for o in out:
        if o[4] != 'UNRESOLVED':
            continue
        p = Path(o[0]); c = o[3]; proj = '/'.join(p.parts[:2]) + '/'
        cands = [(f, '\n'.join(l)) for f, l in code.items() if f.startswith(proj) and not f.startswith('tests/')]
        if c not in cache:
            names = subprocess.run(['git', 'show', '--name-only', '--format=', c], capture_output=True, text=True, cwd=ROOT).stdout.split()
            cache[c] = [(f'{n}@{c[:7]}', subprocess.run(['git', 'show', f'{c}:{n}'], capture_output=True, text=True, cwd=ROOT).stdout)
                        for n in names if re.search(r'\.(R|py|sh|js|mjs)$', n) and not n.startswith('tests/test_')]
        sfx = suffixes(p.name)
        hits = [f for f, t in cands + cache[c] if WRITE.search(t) and any(x in t for x in sfx) and (p.parent.name in t or p.parent.parent.name in t or proj.rstrip('/') in t or '@' in f)]
        if hits:
            o[4] = 'PATTERN-GENERATOR'; o[5] = ' '.join(sorted(set(hits))[:3])
    import json, fnmatch
    cur = json.loads((ROOT / 'licenses' / 'data_provenance_curated.json').read_text())['entries']
    for o in out:
        for e in cur:
            if o[4] != 'UNRESOLVED' and not (e.get('override') and o[4] == 'EXTERNAL-NAMED'):
                continue
            if fnmatch.fnmatch(o[0], e['glob']):
                o[4] = e['tier']; o[5] = e['evidence']; break
    subj = {}
    for o in out:
        if o[4] == 'UNRESOLVED' and o[3] not in subj:
            subj[o[3]] = subprocess.run(['git', 'log', '-1', '--format=%s', o[3]], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        o.append(subj.get(o[3], '') if o[4] == 'UNRESOLVED' else '')
    with open(ROOT / 'licenses' / 'data_provenance.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['path', 'sha256', 'kind', 'first_commit', 'tier', 'generator_evidence', 'external_evidence', 'first_commit_subject_if_unresolved']); w.writerows(out)
    c = defaultdict(int)
    for o in out: c[o[4]] += 1
    print(dict(c))


if __name__ == '__main__':
    main()
