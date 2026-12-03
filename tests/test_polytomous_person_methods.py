"""Actual native scoring against frozen independent R outputs; zero item fits."""
import io,json,zipfile,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,pytest
from core.irt_polytomous_methods import person_scores,supported_methods,_refine_gpcm
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"validation/global_output_closure"

def archive(model,*,python=False):
    from mirt.models import GradedResponseModel,PartialCreditModel,GeneralizedPartialCredit,NominalResponseModel
    from mirt.results.fit_result import FitResult
    from core.irt_python_mirt_adapter import PythonMirtResult
    files=json.loads((HERE/"ORIGINAL_EVIDENCE.json").read_text())["files"]
    data=pd.read_csv(io.StringIO(files[model+"/calibration_data.csv"]))
    case=next(c for c in json.loads((ROOT/"validation/evidence/r_polytomous.json").read_text())["cases"] if c["model"]==model)
    params={k:np.asarray(v,float) for k,v in case["python_parameters" if python else "R_parameters"].items()}
    cls=dict(GRM=GradedResponseModel,PCM=PartialCreditModel,GPCM=GeneralizedPartialCredit,NRM=NominalResponseModel)[model]
    obj=cls(n_items=data.shape[1],n_categories=4)
    if model=="PCM":assert np.array_equal(params.pop("discrimination"),np.ones(data.shape[1]))
    obj.set_parameters(**params);obj._is_fitted=True
    ll=case["logLik"]["python_native" if python else "R_native"]
    npar=data.shape[1]*(3 if model=="PCM" else 6 if model=="NRM" else 4)
    fit=FitResult(model=obj,log_likelihood=ll,n_iterations=0,converged=True,standard_errors={},
        aic=-2*ll+2*npar,bic=-2*ll+np.log(len(data))*npar,n_observations=len(data),n_parameters=npar)
    out=PythonMirtResult("Python mirt 1.2.0",model,len(data),data.shape[1],4,fit)
    x=pd.read_csv(io.StringIO(files[model+"/responses.csv"])).to_numpy(float)
    return data,out,x,files

CASES=[(m,k)for m in ("GRM","PCM","GPCM","NRM")for k in ("MAP","MLE","WLE")]+[(m,"EAPsum")for m in ("GRM","PCM","GPCM")]

@pytest.mark.parametrize("model,method",CASES)
def test_actual_production_scores_match_R_without_fitting(model,method,monkeypatch):
    import mirt
    def forbidden(*a,**k):raise AssertionError("Item recalibration is forbidden")
    monkeypatch.setattr(mirt,"fit_mirt",forbidden)
    _,out,x,original=archive(model)
    if method=="EAPsum":x=x[:34]
    snapshot=x.copy();parameters={k:v.copy()for k,v in out.fit.model.parameters.items()}
    ids=["P"+str(i)for i in range(len(x))]
    actual=person_scores(out,x,method=method,identifiers=ids)
    assert actual.Birey.tolist()==ids
    np.testing.assert_array_equal(x,snapshot)
    for k,v in parameters.items():np.testing.assert_array_equal(out.fit.model.parameters[k],v)
    if method=="EAPsum":
        evidence=json.loads((HERE/"EAPSUM_EVIDENCE.json").read_text())
        ref=pd.read_csv(io.StringIO(evidence["files"][model+"/R_EAPsum.csv"]));refused=[]
    else:
        api="ML" if method=="MLE" else method;evidence=json.loads((HERE/"EVIDENCE.json").read_text())
        ref=pd.read_csv(io.StringIO(original[model+"/R_"+api+".csv"]))
        if method!="MAP":ref["uncertainty"]=pd.read_csv(io.StringIO(evidence["files"][model+"/R_expected_"+api+".csv"])).uncertainty
        refused=evidence["report"]["models"][model][api]["refused_rows"]
    if model=="NRM" and method=="MLE":
        edge=json.loads((HERE/"NRM_EXTREME_MLE.json").read_text())["report"]
        assert edge["passed"] is True
        for record in edge["rows"]:
            expected=record["R"];pick=ref.row==record["row"]
            ref.loc[pick,"theta"]=expected["theta"];ref.loc[pick,"uncertainty"]=expected["uncertainty"]
            refused=[n for n in refused if n!=record["row"]]
    rows=ref.row.to_numpy(int)-1
    keep=~np.isin(rows+1,refused)
    got=actual.iloc[rows[keep]]
    assert got["Yetenek (θ)"].notna().all()
    np.testing.assert_allclose(got["Yetenek (θ)"],ref.theta.to_numpy()[keep],rtol=0,atol=1e-3)
    error=abs(got["SH (θ)"].to_numpy()-ref.uncertainty.to_numpy()[keep])
    assert np.all(error<=1e-5+1e-3*abs(ref.uncertainty.to_numpy()[keep]))
    if refused:assert actual.iloc[np.array(refused)-1]["Yetenek (θ)"].isna().all()
    if method!="EAPsum":
        assert pd.isna(actual.iloc[-1]["Yetenek (θ)"])and pd.isna(actual.iloc[-1]["SH (θ)"])
        assert "Yanıt yok"in actual.iloc[-1]["Durum"]
        assert np.max(abs(got["KKT artık"]))<=1e-5
    if model=="NRM":assert "Ham puan"not in actual
    assert actual["Yöntem"].eq(method).all()
    assert "örnekleme SH değil"in actual["Belirsizlik türü"].iloc[0] if method in ("MAP","EAPsum") else "Fisher"in actual["Belirsizlik türü"].iloc[0]

def test_refusals_and_evidence_guards(monkeypatch):
    _,out,x,_=archive("GRM")
    with pytest.raises(ValueError,match="eksiksiz"):person_scores(out,x,method="EAPsum")
    with pytest.raises(ValueError,match="kimlik"):person_scores(out,x[:2],method="MAP",identifiers=["x","x"])
    bad=x[:2].copy();bad[0,0]=.5
    with pytest.raises(ValueError,match="kategori"):person_scores(out,bad,method="MAP")
    out.fit.converged=False
    with pytest.raises(ValueError,match="Yakınsamış"):person_scores(out,x,method="MAP")
    out.fit.converged=True;out.fit.latent_covariance=np.array([[2.]])
    with pytest.raises(ValueError,match="N\(0,1\)"):person_scores(out,x,method="MAP")
    assert "EAPsum"not in supported_methods("NRM")
    from core import irt_polytomous_methods as mod
    monkeypatch.setattr(mod,"version",lambda name:"different")
    assert supported_methods("GRM")==["EAP"]

def test_default_EAP_delegates_unchanged(monkeypatch):
    from core import irt_binary_persons as old
    sentinel=object();calls=[]
    monkeypatch.setattr(old,"binary_person_abilities",lambda *a:calls.append(a)or sentinel)
    assert person_scores(SimpleNamespace(),[],method="EAP")is sentinel
    assert len(calls)==1

def test_cache_session_isolation_and_postprocess(monkeypatch):
    from ui import irt_python_library_view as view
    from core.academic_screen_results import primary
    _,out,x,_=archive("GPCM");ids=list(range(len(x)))
    monkeypatch.setattr(view.st,"session_state",{})
    saved=dict(key=("frozen",),outcome=out)
    one=view._person_table(saved,x,"GPCM",ids,"MAP")
    assert view._person_table(saved,x,"GPCM",ids,"MAP")is one
    two=view._person_table(saved,x,"GPCM",ids,"WLE");assert two is not one
    monkeypatch.setattr(view.st,"session_state",{})
    assert view._person_table(saved,x,"GPCM",ids,"MAP")is not one
    assert not primary(dict(module="core.irt_polytomous_methods",function="person_scores"))
    assert not primary(dict(module="core.irt_polytomous_methods",function="b14_person_scores"))

def test_selected_B14_exports_preserve_actual_method_and_values(monkeypatch):
    from reports.irt_b14_report import report_tables,export_xlsx,export_zip
    from core import irt_b14_persons_info as old
    data,out,x,_=archive("PCM")
    result=dict(model="PCM",engine=out.engine,status="conditional numerical only",N=len(data),k=out.n_items,
                labels=("0","1","2","3"),items=tuple(data.columns),result=out.fit,coded=data)
    people=person_scores(out,x[:8],method="WLE",identifiers=["K"+str(i)for i in range(8)])
    extras={"Kişi Yetenekleri":people}
    monkeypatch.setattr(old,"person_scores",lambda *a:(_ for _ in ()).throw(AssertionError("Do not recompute EAP for a selected method")))
    frames=report_tables(result,extras);pd.testing.assert_frame_equal(frames["Kişi Yetenekleri"],people)
    excel=export_xlsx(frames)
    read=pd.read_excel(io.BytesIO(excel),sheet_name="Kişi Yetenekleri")
    pd.testing.assert_frame_equal(read,people,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    with zipfile.ZipFile(io.BytesIO(export_zip(result,extras)))as z:
        read=pd.read_csv(z.open("kisi_yetenekleri.csv"))
        pd.testing.assert_frame_equal(read,people,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)

def _app(model):
    from tests.test_polytomous_person_methods import archive
    from ui.irt_python_library_view import render
    data,_,_,_=archive(model,python=True)
    if model=="NRM":data=data.replace({0:"A",1:"B",2:"C",3:"D"})
    render(data,items=list(data.columns),model=model)

@pytest.mark.parametrize("model",("GRM","PCM","GPCM","NRM"))
def test_actual_control_switch_never_refits_items(model,monkeypatch):
    import mirt
    from streamlit.testing.v1 import AppTest
    from ui import irt_python_library_view as view
    calls=[];_,cached,_,_=archive(model,python=True)
    def frozen(*a,**k):calls.append(k);return cached.fit
    monkeypatch.setattr(mirt,"fit_mirt",frozen)
    monkeypatch.setattr(view,"_charts",lambda *a,**k:None)
    monkeypatch.setattr(view,"_polytomous_inference",lambda *a,**k:None)
    app=AppTest.from_function(_app,args=(model,)).run(timeout=60)
    assert not app.exception,app.exception
    assert app.radio(key=f"python_mirt_person_method_{model}").value=="EAP"
    app.button(key=f"python_mirt_start_{model}").click().run(timeout=120)
    assert not app.exception,app.exception
    fitted=app.session_state[f"python_mirt_fit_{model}"]["outcome"]
    for method in ("MAP","WLE"):
        app.radio(key=f"python_mirt_person_method_{model}").set_value(method).run(timeout=120)
        assert not app.exception,app.exception
        assert app.session_state[f"python_mirt_fit_{model}"]["outcome"]is fitted
    assert len(calls)==1

def test_actual_python_replay_reuses_the_recorded_calibration(monkeypatch,tmp_path):
    import mirt
    from ui import irt_python_library_view as view
    from core import reproducible as base
    from ui.reproducible_capture import begin,replay_manifest,python_code,bundle
    data,out,_,_=archive("PCM",python=True);calls=[]
    monkeypatch.setattr(mirt,"fit_mirt",lambda *a,**k:calls.append(k)or out.fit)
    monkeypatch.setattr(view.st,"session_state",{})
    rec=begin("polytomous-person-replay")
    try:
        calibrated=base.public_call("core.irt_python_mirt_adapter","fit_python_mirt",data.to_numpy(),model="PCM",n_categories=4)
        people=view._person_table(dict(key=("frozen-replay",),outcome=calibrated),data.to_numpy(),"PCM",method="WLE")
    finally:base.finish()
    manifest=replay_manifest(rec);assert not manifest["unsupported"],manifest["unsupported"]
    code=python_code(manifest);assert code and "irt_polytomous_methods"in code
    with zipfile.ZipFile(io.BytesIO(bundle(manifest,code)))as z:z.extractall(tmp_path)
    script=tmp_path/"analysis.py";script.write_text(code)
    monkeypatch.setattr(sys,"argv",[str(script)])
    namespace={"__name__":"__main__","__file__":str(script)}
    exec(compile(code,str(script),"exec"),namespace)
    pd.testing.assert_frame_equal(namespace["results"][-1],people)
    assert len(calls)==2  # two frozen-cache lookups: initial capture and real replay; zero optimizations

def test_real_page_Word_tracks_selected_method_without_refitting(monkeypatch):
    import mirt
    from docx import Document
    from streamlit.testing.v1 import AppTest
    from ui import irt_python_library_view as view
    data,out,_,_=archive("GRM",python=True);calls=[]
    monkeypatch.setattr(mirt,"fit_mirt",lambda *a,**k:calls.append(k)or out.fit)
    monkeypatch.setattr(view,"_charts",lambda *a,**k:None)
    monkeypatch.setattr(view,"_polytomous_inference",lambda *a,**k:None)
    page="MTK: Python mirt GRM"
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120)
    for k,v in dict(raw_df=data,scored_df=data.copy(),item_cols=list(data.columns),id_col=None,
                    group_col=None,is_dichotomous=False,nav_page=page).items():app.session_state[k]=v
    app.run();app.button(key="python_mirt_start_GRM").click().run()
    assert not app.exception,app.exception
    fitted=app.session_state["python_mirt_fit_GRM"]["outcome"]
    for method in ("WLE","EAPsum"):
        app.radio(key="python_mirt_person_method_GRM").set_value(method).run()
        assert not app.exception,app.exception
        assert app.session_state["python_mirt_fit_GRM"]["outcome"]is fitted
        doc=Document(io.BytesIO(app.session_state["_academic_history"][page]["docx"]))
        assert any(method in cell.text for t in doc.tables for row in t.rows for cell in row.cells)
    assert len(calls)==1
