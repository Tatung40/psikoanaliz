"""Derive all figures from the archived evidence without a new calibration."""
from collections import defaultdict
import json

import numpy as np

from .archive import read
from .meter import ROOT
from .coverage import admission


def summarize():
    groups=defaultdict(list)
    cases={}
    cpu=peak=0.
    for file in sorted((ROOT/'records').glob('*.json')):
        name=file.stem
        if name.startswith("C"):
            groups[name[:2]].append(name)
        data=read(file)
        def record(key):
            return json.loads(data.get(key,b'{}'))
        costs={s[:-5]:record(s) for s in data if s.endswith('.cost')}
        assert costs and all('exit' in z and 0<=z['cpu']<=z['cap'] for z in costs.values())
        cpu+=sum(z['charged'] for z in costs.values())
        peak=max(peak,*[z['peak_MiB'] for z in costs.values()])
        item=cases[name]=dict(resources=costs)
        for f in ('input','native','counts','gaps','reference','integral','pair/gaps'):
            raw=record(f+'.json')
            if raw:
                item[f]={k:v for k,v in raw.items() if f in ("counts","gaps") or k not in {
                    'P','cov','native_cov','Oakes_cov','information','covariance','atoms',
                    'em_center','R_point','trace','score','SE','center','optimizer'}}
                if f=='reference':
                    item[f]['center']=raw.get('center')
                    item[f]['optimizer_code']=raw.get('optimizer',{}).get('code')
                if raw.get('trace'):
                    item[f]['last_step']=raw['trace'][-1]
                    item[f]['steps']=len(raw['trace'])-1
        item['timeouts']=[s for s,c in costs.items() if c['timeout']]
        item['errors']={s:data[s+'.log'].decode('utf8','replace')[-480:]
                        for s,c in costs.items() if c['exit'] and not c['timeout']}
    def start(key):
        return np.array(json.loads(read(ROOT/'records'/f'A_3PL_ML_{key}.json')['native.json'])['center'])
    gap=float(max(abs(start('loose')-start('tight'))))
    forecast={}
    for key,names in groups.items():
        seconds=sum(cases[n]['resources'].get('native',{}).get('charged',0.) for n in names)
        # Native charge alone suffices to exclude unaffordable profiles.
        # Do not add setup, link or R costs to this lower projection.
        projection,fits=admission(seconds,3600-cpu)
        forecast[key]=dict(native_charged=seconds,projected_CPU=projection,
                           affordable=fits,incomplete_native=any(
                               'native' in cases[n]['resources'] and not cases[n].get('native',{}).get('passed')
                               for n in names))
    assert cpu<=3600
    return dict(cpu=cpu,peak_MiB=peak,remaining=3600-cpu,start_gap_3ML=gap,
                forecast=forecast,cases=cases)


if __name__=='__main__':
    with (ROOT/'summary.json').open('x',encoding='utf8',newline='\n') as out:
        json.dump(summarize(),out,indent=2,allow_nan=False)
        out.write('\n')
