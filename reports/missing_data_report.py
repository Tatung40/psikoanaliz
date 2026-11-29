"""Shared missing-data exports: actual results only, no estimation."""
import hashlib,io,json,zipfile
import numpy as np
import pandas as pd
from reports.irt_b14_report import safe_frame

def _json(value):
 if isinstance(value,np.ndarray):return value.tolist()
 if isinstance(value,np.generic):return value.item()
 return str(value)

def fingerprint(payload):
 h=hashlib.sha256(json.dumps(payload['metadata'],sort_keys=True,ensure_ascii=False,default=_json).encode())
 for name,frame in list(payload['tables'].items())+([('Data',payload['data'])] if payload.get('data') is not None else []):
  h.update(str((name,tuple(frame.columns),tuple(map(str,frame.dtypes)),frame.index.names)).encode())
  h.update(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes())
 return h.hexdigest()

def downloads(payload):
 meta=payload['metadata'];tables={k:v.copy() for k,v in payload['tables'].items()}
 tables['BilimselKapsam']=pd.DataFrame([(k,json.dumps(v,ensure_ascii=False,default=_json) if not isinstance(v,str) else v) for k,v in meta.items()],columns=['Alan','Değer'])
 data=payload.get('data')
 csv=safe_frame(data if data is not None else tables['Özet']).to_csv(index=data is not None).encode('utf-8-sig')
 xb=io.BytesIO()
 with pd.ExcelWriter(xb,engine='openpyxl') as writer:
  for name,frame in tables.items():safe_frame(frame).to_excel(writer,sheet_name=name[:31],index=False)
  if data is not None:safe_frame(data).to_excel(writer,sheet_name='İşlenmişVeri',index=True)
 note='Kayıp veri analizi — yöntem, varsayımlar ve sınırlılıklar\n\n'+json.dumps(meta,ensure_ascii=False,indent=2,default=_json)
 zb=io.BytesIO()
 with zipfile.ZipFile(zb,'w',zipfile.ZIP_DEFLATED) as archive:
  archive.writestr('sonuc.csv',csv);archive.writestr('sonuclar.xlsx',xb.getvalue())
  archive.writestr('metadata.json',json.dumps(meta,ensure_ascii=False,indent=2,default=_json))
  archive.writestr('yontem_ve_sinirlar.txt',note)
  for name,frame in tables.items():archive.writestr(name+'.csv',safe_frame(frame).to_csv(index=False).encode('utf-8-sig'))
 return dict(csv=csv,xlsx=xb.getvalue(),zip=zb.getvalue(),report=note.encode('utf-8'))
