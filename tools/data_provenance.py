"""Group the RIGHTS-UNVERIFIED datasets/assets of licenses/provenance_register.csv by evidenced origin.

Evidence tiers (no provenance is inferred from names alone):
  GENERATED: a tracked code file writes this exact file name (write call on the same line, or a writer whose
             output directory is the file's directory and whose text names the file);
  EXTERNAL-NAMED: path or a referencing comment names a known external dataset (rights must be confirmed);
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
