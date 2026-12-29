"""Reject missing comparisons, missing references, and any change of case identity."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main(out):
    a = read(out/'EVIDENCE.json')
    b = read(out/'EVIDENCE_EXTRA.json')
    assert (a['cases'], a['comparisons'], a['unexplained']) == (206, 33343, 0)
    assert a['engine_sha256'] == read(HERE/'engine.json')['current']
    assert 'VCA 1.5.2' in a['versions'] and 'lme4 2.1.0' in a['versions']
    assert (b['comparisons'], b['failures']) == (1829, 0)
    assert 'gtheory 0.1.2' in b['versions'] and 'gtheoryr 0.2.0' in b['versions']
    assert a['failures'] == len(a['explained']) <= 1
    for issue in a['explained']:
        assert issue['case'][:5] == [152,'p x i x r x o','replicated','REML','components vs lme4']
        assert issue['engine_loglik'] > issue['lme4_loglik']
    rows = read(HERE/'inputs.json')
    assert len(rows)==206 and len({r[4] for r in rows})==166
    for index, (i,design,kind,seed,digest,balanced,method) in enumerate(rows):
        prefix = out/'cases'/str(i)
        c = read(prefix.with_suffix('.json'))
        assert i==index==c['id'] and (c['design'], c['kind'], c['balanced'])==(design,kind,balanced)
        assert c['estimates']['ANOVA']['method']==method and set(c['estimates'])=={'ANOVA','REML'}
        assert prefix.with_suffix('.ref').stat().st_size
        assert hashlib.sha256(prefix.with_suffix('.csv').read_bytes()).hexdigest()==digest, (i,design,kind,seed)
    print('Full replay', a['cases'], a['comparisons'], a['failures'], b['comparisons'], b['failures'])


if __name__=='__main__':
    main(Path(sys.argv[1]))
