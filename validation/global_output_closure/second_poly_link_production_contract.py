"""Actual saved full ML packets and coefficients, new outputs only, no repeated item fitting/information."""
import copy,io,json,os,subprocess,sys,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
ROOT=Path(__file__).resolve().parents[2]
@pytest.mark.parametrize("model",["GRM","GPCM"])
@pytest.mark.parametrize("method,key",[("haebara","HB"),("stocking-lord","SL")])
def test_actual_full_ML_link_producer_exports_replay_no_refit(model,method,key,tmp_path,monkeypatch):
 import mirt
 from core import reproducible as cap
 import core.equating_link_uncertainty as L
 from validation.mega_scientific_closure import univariate_kernel as U
 from ui import equating_view as UI
 from ui.reproducible_capture import replay_manifest,python_code,bundle
 def forbidden(*a,**k):raise AssertionError("Completed calibration/information must be reused exactly")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden);monkeypatch.setattr(U,"information",forbidden)
 proof=L._poly_proof(model);rec=cap.Recorder("Test Eşitleme: MTK Bağlantılama (ML belirsizliği)");token=cap._ACTIVE.set(rec);packets=[]
 try:
  for form in("X","Y"):
   point=proof["forms"][form]["fit"]["parameters"]
   outcome=cap.public_call("core.equating_link_uncertainty","archived_poly_form",model,form,item_parameters={k:np.asarray(v)for k,v in point.items()})
   x=pd.read_csv(ROOT/"validation-output/master/pcm_link"/form/"data.csv")
   packet=cap.public_call("core.equating_link_uncertainty","sampling_packet",outcome,x.to_numpy(float),list(x))
   assert packet["model"]==model and "identical archived point"in packet["source_note"]
   V=np.asarray(packet["covariance"]);assert np.max(abs(V-np.diag(np.diag(V))))>1e-6
   packets.append(packet)
  result=cap.public_call("core.equating_link_uncertainty","link",*map(UI._numeric_packet,packets),method,independent_forms_declared=True)
 finally:cap._ACTIVE.reset(token)
 assert len(rec.calls)==5 and not rec.errors,rec.errors
 ref=proof["R_methods"][key];table=result["tables"]["Bağlantılama belirsizliği"];C=result["tables"]["AB kovaryansı"][["A","B"]].to_numpy()
 np.testing.assert_allclose(table[["A","B"]].iloc[0],ref["AB"],atol=1e-5,rtol=0)
 S=np.array(ref["SE"]);assert np.all(abs(table[["SE_A","SE_B"]].iloc[0].to_numpy()-S)<=1e-5+.001*S)
 assert np.max(abs(C-ref["covariance"])/np.outer(S,S))<=.001
 assert not any("CI"in c or c.startswith("p_")or"SEE"in c for c in table)
 entry=dict(key=model+method,result=result,bundle=None);UI._exports(model+key,model+" bağlantılama",entry,"tcc");b=entry["bundle"];UI._exports(model+key,model+" bağlantılama",entry,"tcc");assert entry["bundle"]is b
 cols=["A","B","SE_A","SE_B","Cov_AB"]
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Bağlantılama belirsizliği")[cols],table[cols],rtol=0,atol=1e-12)
 assert b"SE_A"in b["csv"]
 with zipfile.ZipFile(io.BytesIO(b["docx"]))as z:assert "SE_A"in z.read("word/document.xml").decode()
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as z:assert {"sonuclar.csv","sonuclar.xlsx","akademik_rapor.docx","grafik.png","manifest.json"}<=set(z.namelist())
 manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"];code=python_code(manifest)
 with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:
  assert z.namelist().count("runtime/"+L.POLY_ASSETS[2])==1and"runtime/"+L.POLY_ASSETS[0 if model=="GRM"else 1]in z.namelist();z.extractall(tmp_path)
 (tmp_path/"analysis.py").write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path(__file__).parent/\'runtime\'))\nimport mirt\ndef forbidden(*a,**k):raise RuntimeError('no item refit')\nmirt.fit_mirt=forbidden\nfrom validation.mega_scientific_closure import univariate_kernel as U\nU.information=forbidden\n"+code+"\nresults[4]['tables']['Bağlantılama belirsizliği'].to_csv('actual.csv',index=False)\n")
 done=subprocess.run([sys.executable,"analysis.py"],cwd=tmp_path,env=dict(os.environ,PYTHONPATH=""),capture_output=True,text=True,timeout=60)
 assert done.returncode==0,done.stderr[-2000:]
 np.testing.assert_allclose(pd.read_csv(tmp_path/"actual.csv")[cols],table[cols],rtol=0,atol=1e-8)
 for field,value in(("estimation","MAP"),("N",499),("score_per_person",1.01e-5),("stability",.00101),("n_categories",3)):
  bad=copy.deepcopy(packets[0]);bad[field]=value;bad["sha256"]=L._digest(bad)
  with pytest.raises(ValueError):L.link(bad,packets[1],method,independent_forms_declared=True)
 with pytest.raises(ValueError):L.link(*packets,method)
 with pytest.raises(ValueError):L.link(packets[0],packets[0],method,independent_forms_declared=True)
 print("SECOND_POLY_PRODUCTION="+json.dumps(dict(model=model,method=method,new_itemfits=0,new_information=0,R=0,replay=True,full_covariance=True)))
