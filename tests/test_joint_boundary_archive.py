"""Immutable recovered LR arithmetic; no fits or stochastic observations."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from validation.boundary_cone.archive_arithmetic import calculate, source_hashes

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('model,raw,holm',[('3PL',10,9),('4PL',6,4)])
def test_recovered_archive_bound_counts(model,raw,holm):
    rows, summary = calculate()
    assert summary['counts'][model] == dict(eligible=24,raw=raw,holm=holm)
    assert len(rows) == 48


def test_pinned_r_arithmetic_and_input_hashes():
    record = json.loads((ROOT/'validation/evidence/joint_dif_pointwise/ARITHMETIC_CROSSCHECK.json').read_text())
    rows, summary = calculate()
    assert record['source_sha256'] == source_hashes()
    assert record['runtime_r'] == {'R':'4.6.1','mirt':'1.48'}
    assert record['counts'] == summary['counts']
    assert record['maximum_p_difference'] <= 1e-12
    assert record['maximum_holm_difference'] <= 1e-12
    assert record['maximum_critical_difference'] <= 1e-12
    for path,pin in record['script_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == pin
    for name in ('p','Holm'):
        assert np.max(np.abs(rows[name].to_numpy()-np.array(record['rows'][name]))) <= 1e-12
    for name in ('p_R','Holm_R'):
        assert np.max(np.abs(np.array(record['rows'][name])-np.array(record['rows'][name.replace('_R','')]))) <= 1e-12


def test_historical_699_inventory_bytes_unchanged():
    raw = (ROOT/'validation/mega_scientific_closure_iii/INVENTORY.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == '4aab5dc2e680a0e20895d921f2bb7b25fb8e61d574860749c18e16f310dcf913'
    inventory = json.loads(raw)
    assert inventory['total_cells'] == sum(inventory['counts_after'].values()) == 699
