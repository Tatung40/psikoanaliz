"""Saved scalar ML/MAP and full ML linking; actual first-click/replay, no R."""
import base64,hashlib,io,json,zlib,zipfile
from pathlib import Path
import numpy as np,pandas as pd,pytest
from validation.mega_scientific_closure.production_contract import ROOT,HERE,raw

def u_raw(profile,file):
 if profile in("partial_PCM_ML","partial_NRM_ML"):
  root=json.loads((HERE/"U_RECOVERED_RAW.json").read_text());key=profile+"/"+file
 else:
  root=json.loads((HERE/"U_ORIGINAL_RAW.json").read_text())["profiles"][profile];key=file
 r=root["files"][key];b=zlib.decompress(base64.b64decode(r["zlib_base64"]));assert hashlib.sha256(b).hexdigest()==r["sha256"];return b
def u_archived(profile):
 from mirt.results.fit_result import FitResult
 from core.irt_python_mirt_adapter import PythonMirtResult
 from core.irt_b14 import prepare_polytomous
 cfg=json.loads(u_raw(profile,"CONFIG.json"));fit=FitResult.from_dict(json.loads(u_raw(profile,"NATIVE_FIT.json")));data=pd.read_csv(ROOT/cfg["source"])
 if cfg["design"]=="link":
  if cfg["case"]=="2PL":data=data.loc[data.Grup==cfg["form"]].drop(columns="Grup")
  else:
   cut=len(data)//2;data=data.iloc[:cut]if cfg["form"]=="A"else data.iloc[cut:]
 if cfg["case"]in("PCM","NRM"):data,_=prepare_polytomous(data,"GPCM"if cfg["case"]=="PCM"else"NRM",categories=tuple(cfg["labels"])if cfg["case"]=="NRM"else None)
 data=pd.DataFrame(data).reset_index(drop=True).astype(float).mask(np.asarray(cfg["mask"],bool))
 model="1PL"if cfg["case"].startswith("1PL")else cfg["case"];C=None if model in("1PL","2PL","3PL")else cfg["n_categories"]
 out=PythonMirtResult("python_mirt",model,len(data),data.shape[1],C,fit,estimation=cfg["estimation"],solver_settings=cfg["settings"])
 if cfg["design"]=="partial":out.masked_profile=cfg
 return data,out,cfg
U_CASES=tuple("partial_"+case+"_"+est for case in("1PL_fixed","1PL_common","2PL")for est in("ML","MAP"))+("partial_PCM_ML","partial_NRM_ML")
@pytest.mark.parametrize("profile",U_CASES)
def test_scalar_actual_curvature_full_covariance_and_export(profile,monkeypatch):
 import mirt
 from core.irt_masked_univariate import curvature,observed_EAP
 from reports.irt_masked_report import exports
 from core.irt_python_mirt_report import build_report
 def forbidden(*a,**kw):raise AssertionError("Archived scientific fit must be reused")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 x,out,cfg=u_archived(profile);old={k:np.asarray(v).copy()for k,v in out.fit.model.parameters.items()};z=curvature(out,x.to_numpy(),list(x));R=json.loads(u_raw(profile,"R_INFORMATION.json"));V=np.asarray(R["covariance"]);C=z["tables"]["Ortak_Kovaryans"].iloc[:,1:].to_numpy(float);s=np.sqrt(np.diag(V));assert C.shape==V.shape
 assert np.max(abs(C-V)/(s[:,None]*s[None,:]))<=.001
 assert np.all(abs(np.sqrt(np.diag(C))-s)<=1e-5+.001*abs(s))
 report=build_report(out,model=out.model,items=list(x),labels=tuple(cfg["labels"])if out.n_categories else())
 assert not report.errors,report.errors
 people=observed_EAP(out,x.to_numpy(),[f"P{i}"for i in range(len(x))]);assert people.Birey.tolist()==[f"P{i}"for i in range(len(x))]
 b=exports(report,z,x,people,people.Birey.tolist());np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Ortak_Kovaryans").iloc[:,1:],C,atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(b["zip"]))as archive:
  np.testing.assert_allclose(pd.read_csv(archive.open("Ortak_Kovaryans.csv")).iloc[:,1:],C,atol=1e-12,rtol=0)
  np.testing.assert_array_equal(pd.read_csv(archive.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
  assert not any("Wald"in name or "CI95"in name for name in archive.namelist())
 for k,v in old.items():np.testing.assert_array_equal(v,out.fit.model.parameters[k])
 x.iloc[0,:]=np.nan;people=observed_EAP(out,x.to_numpy(),list(range(len(x))));assert people.loc[0,["Yetenek (θ)","SH (θ)"]].isna().all()
def link_packet(case,form):
 from core.equating_link_uncertainty import sampling_packet
 x,out,_=u_archived("link_"+case+"_ML_"+form)
 return sampling_packet(out,x.to_numpy(),list(x))
@pytest.mark.parametrize("case,method",(("1PL_fixed","mean (A=1)"),("2PL","haebara"),("2PL","stocking-lord")))
def test_actual_full_ML_packets_R_varAB_exports_no_refit(case,method,monkeypatch):
 import mirt
 from core.equating_link_uncertainty import link
 def forbidden(*a,**kw):raise AssertionError("Linking cannot calibrate items")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 fs=("A","B")if case=="1PL_fixed"else("R","F");packets=[link_packet(case,f)for f in fs];result=link(*packets,method,independent_forms_declared=True)
 r=json.loads(raw("L_RAW",case+"/R_RAW.json"))["methods"][method];tab=result["tables"]["Bağlantılama belirsizliği"].iloc[0]
 assert max(abs(tab.A-r["A"]),abs(tab.B-r["B"]))<=1e-5
 np.testing.assert_allclose([tab.SE_A,tab.SE_B],r["SE"],atol=1e-5,rtol=.001)
 s=np.asarray(r["SE"]);active=np.flatnonzero(s>0);P=result["tables"]["AB kovaryansı"].iloc[:,1:].to_numpy(float);V=np.asarray(r["covariance"]);assert np.max(abs(P-V)[np.ix_(active,active)]/(s[active,None]*s[None,active]))<=.001
 with pytest.raises(ValueError):link(*packets,method,independent_forms_declared=False)
 broken=json.loads(json.dumps(packets[0]));broken["covariance"][0][0]*=2
 with pytest.raises(ValueError):link(broken,packets[1],method,independent_forms_declared=True)
@pytest.mark.parametrize("model,profile",(("2PL","partial_2PL_ML"),("PCM","partial_PCM_ML")))
def test_scalar_first_click_downloads_numerical_replay_and_method_switch(model,profile,tmp_path,monkeypatch):
 import mirt
 from functools import wraps
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 from docx import Document
 x,_,cfg=u_archived(profile);items=list(x);frame=x.copy();ids=[f"MixedP{i:04}"for i in range(len(x))]
 if model=="PCM":frame+=1
 frame.insert(0,"PersonID",ids);calls=[];real=mirt.fit_mirt
 @wraps(real)
 def observed(*a,**kw):calls.append(model);return real(*a,**kw)
 monkeypatch.setattr(mirt,"fit_mirt",observed)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=180);page="MTK: Python mirt "+model
 state=dict(raw_df=frame,scored_df=None,item_cols=items,id_col="PersonID",group_col=None,nav_page=page,is_dichotomous=model=="2PL")
 for k,v in state.items():app.session_state[k]=v
 app.session_state["python_mirt_solver_advanced_"+model]=True
 for k,v in cfg["settings"].items():app.session_state["python_mirt_solver_"+model+"_"+k]=v
 app.run();app.button(key="python_mirt_start_"+model).click().run();assert not app.exception,[e.value for e in app.exception];assert calls==[model]
 saved=app.session_state["python_mirt_fit_"+model];result=saved["masked_curvature"]["result"];assert result["tables"]and saved["outcome"].masked_profile
 downloads={x.key for x in app.get("download_button")};assert {"masked_export_docx_"+model,"masked_export_xlsx_"+model,"masked_export_zip_"+model,"repro_py","repro_zip"}<=downloads
 payload=saved["masked_exports"];tab=result["tables"]["Madde_Egrilik_SS"];numeric=list(tab.select_dtypes(include="number"))
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(payload["xlsx"]),sheet_name="Madde_Egrilik_SS")[numeric],tab[numeric],atol=1e-12,rtol=0)
 with zipfile.ZipFile(io.BytesIO(payload["zip"]))as z:
  pd.testing.assert_series_equal(pd.read_csv(z.open("Kisi_Yetenekleri.csv")).Birey,pd.Series(ids,name="Birey"))
  np.testing.assert_array_equal(pd.read_csv(z.open("Eksik_Maskesi.csv")).iloc[:,1:].to_numpy(bool),x.isna())
  assert "Madde_Egrilik_SS.csv"in z.namelist()
 doc=Document(io.BytesIO(payload["docx"]));assert any("Parametre"in[c.text for c in t.rows[0].cells]for t in doc.tables)
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors;names=[c["function"]for c in rec.calls];assert names.count("fit_partial")==1
 idx=names.index("curvature");tail='import json\njson.dump(results['+str(idx)+']["tables"]["Madde_Egrilik_SS"].select_dtypes(include="number").to_numpy().tolist(),open("actual.json","w"))\n'
 replay(rec,tmp_path,tail);np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),tab[numeric],atol=1e-8,rtol=0)
 app.run();assert not app.exception and calls==[model]and app.session_state["python_mirt_fit_"+model]["masked_exports"]["docx"]is payload["docx"]
 app.radio(key="python_mirt_person_method_"+model).set_value("WLE").run();assert not app.exception and calls==[model]
 assert not app.session_state["_repro_pages"][page].errors

def test_link_first_click_real_downloads_and_offline_replay(tmp_path,monkeypatch):
 import streamlit as st,mirt
 from streamlit.testing.v1 import AppTest
 from tests.test_equating_replay_lifecycle import replay
 import ui.equating_view as V
 packets=[link_packet("2PL",f)for f in("R","F")];uploads={k:io.BytesIO(json.dumps(p).encode())for k,p in zip(("eq_sampling_2PLX","eq_sampling_2PLY"),packets)}
 for k,obj in uploads.items():obj.name=k+".json"
 original=st.file_uploader
 def uploader(*a,**kw):return uploads[kw["key"]]if kw.get("key")in uploads else original(*a,**kw)
 monkeypatch.setattr(st,"file_uploader",uploader)
 def forbidden(*a,**kw):raise AssertionError("Link route must not fit items")
 monkeypatch.setattr(mirt,"fit_mirt",forbidden)
 app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120);page="Test Eşitleme: MTK Bağlantılama";result_page=page+" (ML belirsizliği)"
 for k,v in dict(nav_page=page,eq_model_False="2PL",eq_sampling_2PL=True,eq_source_ml_2PL="upload").items():app.session_state[k]=v
 app.run();next(c for c in app.checkbox if c.key and c.key.startswith("eq_sampling_independent_")).check().run()
 app.button(key="eq_sampling_run").click().run();assert not app.exception,[e.value for e in app.exception]
 entry=app.session_state[V.KEY][result_page];table=entry["result"]["tables"]["Bağlantılama belirsizliği"];b=entry["bundle"]
 np.testing.assert_allclose(pd.read_excel(io.BytesIO(b["xlsx"]),sheet_name="Bağlama belirsizliği"),table,atol=1e-12,rtol=0)
 assert {"eq_dl_"+result_page+"_docx","repro_py","repro_zip"}<={d.key for d in app.get("download_button")}
 rec=app.session_state["_repro_pages"][page];assert not rec.errors,rec.errors
 names=[c["function"]for c in rec.calls];assert names.count("link")==1;idx=names.index("link")
 replay(rec,tmp_path,'import json\njson.dump(results['+str(idx)+']["tables"]["Bağlantılama belirsizliği"].to_numpy().tolist(),open("actual.json","w"))\n')
 np.testing.assert_allclose(json.loads((tmp_path/"actual.json").read_text()),table,atol=1e-8,rtol=0)
 app.run();assert not app.exception and app.session_state[V.KEY][result_page]["bundle"]["docx"]is b["docx"]
