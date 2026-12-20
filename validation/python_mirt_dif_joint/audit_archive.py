"""Verify pinned artifact bytes and historical outcomes without rerunning any fit."""
import hashlib
import json
import sys
from pathlib import Path


def main(folder):
    folder = Path(folder)
    expected = json.loads(Path(__file__).with_name('BASELINE_MANIFEST.json').read_text())
    for name, sha in expected['files'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != sha:
            raise ValueError('Historical artifact mismatch: '+name)
    if (folder/'r_versions.txt').read_text().splitlines() != ['R version 4.6.1 (2026-06-24)', 'mirt 1.48']:
        raise ValueError('Exact reference version mismatch')
    summary = json.loads((folder/'common_summary.json').read_text())
    failed = {m for m,v in summary.items() if v['v2_common_likelihood']!='PASS'}
    if failed != {'3PL','4PL','NRM'}: raise ValueError('Historical outcomes changed')
    print('Pinned artifact verified; historical 3PL/4PL/NRM failures retained. No current-fit or inferential certification.')


if __name__=='__main__':main(sys.argv[1])
