"""Archive after home path redaction. Lossless transfer of single-use results. No estimation or random numbers."""
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .meter import OUT, ROOT, spent


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encode(raw):
    return base64.b64encode(gzip.compress(raw,mtime=0)).decode('ascii')


def decode(s):
    return gzip.decompress(base64.b64decode(s,validate=True))


def pack(path):
    data=path.read_bytes()
    # Preserve the unredacted digest locally and in the index.
    original=digest(data)
    if path.suffix=='.log':
        data=data.replace(str(Path.home()).encode(),b'<HOME>')
    if path.name=='data.csv':
        x=np.loadtxt(path,delimiter=',')
        header=json.loads((path.parent/'input.json').read_text())
        assert digest(x.tobytes())==header['data_sha256']
        bits=np.packbits(np.stack((x==1,np.isnan(x)))).tobytes()
        record=dict(shape=list(x.shape),binary=encode(bits))
    else:
        record=dict(raw=encode(data))
    record['sha256']=digest(data)
    if original!=record['sha256']:
        record['original_before_home_redaction']=original
    assert unpack(record)==data
    return record


def unpack(rec):
    if 'raw' in rec:
        data=decode(rec['raw'])
    else:
        import io
        shape=tuple(rec['shape'])
        bits=np.unpackbits(np.frombuffer(decode(rec['binary']),np.uint8),count=2*int(np.prod(shape)))
        y,mask=bits.reshape((2,)+shape)
        buf=io.StringIO(newline='')
        np.savetxt(buf,np.where(mask,np.nan,y),delimiter=',',fmt='%.0f')
        data=buf.getvalue().encode()
        if digest(data)!=rec['sha256']:
            data=data.replace(b'\n',b'\r\n')
    if digest(data)!=rec['sha256']:
        raise ValueError("archive digest")
    return data


def read(case):
    return {key:unpack(rec) for key,rec in json.loads(case.read_text()).items()}


if __name__=='__main__':
    evidence=ROOT/'records'
    evidence.mkdir(exist_ok=False)
    assert spent()<=3600
    for d in sorted(OUT.iterdir()):
        if not d.is_dir():
            continue
        raw={f.relative_to(d).as_posix():pack(f) for f in sorted(d.rglob('*')) if f.is_file()}
        with (evidence/(d.name+'.json')).open('x',encoding='utf8',newline='\n') as out:
            json.dump(raw,out,indent=1)
            out.write('\n')
