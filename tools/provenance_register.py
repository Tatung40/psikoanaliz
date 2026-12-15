"""File-level provenance register from git history and file contents (facts only; no originality finding).

usage: python tools/provenance_register.py  -> licenses/provenance_register.csv and a summary on stdout.
Requires full (unshallow) history. For every tracked file: SHA-256, kind, first commit, authors, AI-assistance
evidence from commit metadata (author 'Claude', Co-authored-by/Claude-Session trailers, messages naming
Codex/ChatGPT/Copilot), and third-party indicators in the file text (copyright lines, SPDX ids,
'adapted/copied/derived/ported from'). Absence of a marker is not evidence of human-only or original work.
"""
import csv, hashlib, re, subprocess, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AI = re.compile(r'(Co-authored-by:\s*Claude|Claude-Session:|\bCodex\b|ChatGPT|Copilot|Generated with)', re.I)
THIRD = re.compile(r'(Copyright\s*(\(c\)|©)\s*\d{4}|SPDX-License-Identifier|adapted from|copied from|derived from|ported from|based on .{0,40}(implementation|code))', re.I)


def kind(p):
    s = p.lower()
    if '/upstream_audit/' in s and s.endswith(('.diff', '.patch')): return 'upstream patch (third-party code modified)'
    if s.endswith(('.png', '.jpg', '.jpeg', '.gif', '.svg', '.ico', '.ttf', '.otf', '.woff', '.woff2', '.pdf')): return 'asset'
    if s.endswith(('.csv', '.tsv', '.xlsx', '.xls', '.sav', '.dat', '.rds', '.rda', '.parquet')): return 'dataset/table'
    if s.startswith('tests/') or '/tests/' in s: return 'test'
    if s.startswith('.github/'): return 'ci'
    if s.startswith('validation/') and s.endswith('.json'): return 'evidence/data (json)'
    if s.endswith(('.py', '.r', '.js', '.ts', '.java', '.rs', '.sh')): return 'code'
    if s.endswith(('.md', '.txt', '.rst', '.cff', '.tex')): return 'documentation'
    return 'other'


def main():
    if subprocess.run(['git', 'rev-parse', '--is-shallow-repository'], capture_output=True, text=True, cwd=ROOT).stdout.strip() == 'true':
        sys.exit('full history required (git fetch --unshallow)')
    log = subprocess.run(['git', 'log', '--reverse', '--name-only', '--format=%x00%H%x1f%an%x1f%aI%x1f%B%x1e', 'HEAD'],
                         capture_output=True, text=True, cwd=ROOT, errors='replace').stdout
    first, authors, ai = {}, defaultdict(set), defaultdict(set)
    for block in log.split('\x00')[1:]:
        head, _, names = block.partition('\x1e')
        h, an, date, body = (head.split('\x1f') + ['', '', '', ''])[:4]
        marked = an.strip().lower() == 'claude' or bool(AI.search(body))
        for f in filter(None, (x.strip() for x in names.splitlines())):
            first.setdefault(f, (h[:12], an, date[:10]))
            authors[f].add(an)
            if marked: ai[f].add(h[:12])
    files = subprocess.run(['git', 'ls-files'], capture_output=True, text=True, cwd=ROOT).stdout.splitlines()
    out = ROOT / 'licenses' / 'provenance_register.csv'
    counts = defaultdict(int)
    with out.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['path', 'sha256', 'kind', 'first_commit', 'first_author', 'first_date', 'authors', 'ai_assisted_commits', 'third_party_indicators', 'origin_status'])
        for f in files:
            p = ROOT / f
            if not p.is_file(): continue
            data = p.read_bytes(); k = kind(f)
            text = data[:200000].decode('utf-8', errors='ignore') if k not in ('asset',) else ''
            ind = sorted({m.group(0)[:40] for m in THIRD.finditer(text)})[:5]
            fc = first.get(f, ('', '', ''))
            status = ('THIRD-PARTY-DERIVED: upstream licence applies' if k.startswith('upstream patch') else
                      'RIGHTS UNVERIFIED: source/licence of data or asset required' if k in ('asset', 'dataset/table') else
                      'THIRD-PARTY INDICATOR: review' if ind else
                      'AI-ASSISTED (commit metadata); originality not established' if ai[f] else
                      'NO MARKER; originality not established')
            counts[status] += 1
            w.writerow([f, hashlib.sha256(data).hexdigest(), k, *fc, '; '.join(sorted(authors[f])), len(ai[f]), ' | '.join(ind), status])
    print(len(files), 'files'); [print(f'  {v:5d} {k}') for k, v in sorted(counts.items(), key=lambda x: -x[1])]


if __name__ == '__main__':
    main()
