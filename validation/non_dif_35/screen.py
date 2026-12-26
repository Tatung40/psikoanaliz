"""Single-use prospective parity screen. Never starts confirmation."""
import json
from .meter import OUT, check, run, spent


def record(name,key):
    p=OUT/name/(key+'.json')
    return json.loads(p.read_text()) if p.is_file() else {}


def calibration(name):
    r=record(name,'reference')
    if 'P' in r and 'cov' in r:
        if run(name,60,'compare'):
            return record(name,'gaps')['passed']
    return False


def profile(name):
    native=run(name,120)
    if (OUT/name/'atoms.txt').exists() and not run(name,20,'integral'):
        return False
    if not native or not record(name,'native').get('passed'):
        return False
    expanded=run(name,45,'counts')
    run(name,240 if name.startswith('C3') else 75,'R')
    parity=calibration(name)
    return parity and expanded and record(name,'counts').get('passed',False)


def main():
    check()
    case='B0_4PL_ML_tight'
    if 'charged' not in json.loads((OUT/case/'native.cost').read_text()) or (
            'exit' not in json.loads((OUT/case/'native.cost').read_text())):
        raise RuntimeError("unfinished B")
    if record(case,'native').get('passed'):
        if 'exit' not in json.loads((OUT/case/'R.cost').read_text()):
            raise RuntimeError("unfinished R")
        calibration(case)
    for idx in range(1,8):
        if idx==3:
            if profile('C3_3PL_ML_X') and profile('C3_3PL_ML_Y'):
                if run('C3_link',30,'link') and run('C3_link',75,'linkR'):
                    run('C3_link',20,'linkcheck')
        else:
            model='3PL' if idx<6 else '4PL'
            mode='ML' if idx<4 else 'MAP'
            profile(f'C{idx}_{model}_{mode}_tight')
        print(idx,spent(),flush=True)


if __name__=='__main__':
    main()
