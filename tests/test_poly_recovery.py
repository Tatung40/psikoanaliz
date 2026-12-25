"""Full observed information and numerical-only scope. No confirmation draws."""
from pathlib import Path
import hashlib
import json
import io
import zipfile

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import block_diag

from core import polytomous_information as info
from core import polytomous_observed_uncertainty as scope
from core.polytomous_link_newton import correct
from core.irt_polytomous_link_kernel import objective_gradient
from ui.poly_exports import localized

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/"validation/poly_recovery"


def test_frozen_inputs_and_inventory():
    doc=json.loads((HERE/"manifest.json").read_text())
    assert len(doc["records"])==29
    for file,expected in doc["sha256"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==expected,file


@pytest.mark.parametrize("model",["GRM","GPCM","PCM","NRM","RSM"])
@pytest.mark.parametrize("partial",[True,False])
def test_information_cross_blocks_and_missing_contributions(model,partial):
    x=np.array([[0,2],[1,0],[2,1],[1,1],[1,2],[0,1],[2,0]],float)
    if partial:
        x[-1,1]=np.nan
        x=np.vstack([x,[np.nan,np.nan]])
    v=np.array([[1.2,-.7,.4],[.92,-.5,.6]])
    if model=="NRM":
        v=np.array([[-1.4,.8,-.3,.1],[.81,.6,.5,-.2]])
    if model=="PCM":
        v=v[:,1:]
    if model=="RSM":
        v=np.c_[v[:,1:],[.15,.15]]
    z,w=np.polynomial.hermite.hermgauss(21)
    def obj(y):
        return info.Marginal(y,model,3,z*np.sqrt(2),w/np.sqrt(np.pi))
    f=obj(x)
    ll,g,I,_=f.evaluate(v)
    if partial:
        a,b,c,_=obj(x[:-1]).evaluate(v)
        np.testing.assert_allclose([ll],[a],atol=1e-12)
        np.testing.assert_allclose(b,g,atol=1e-12)
        np.testing.assert_allclose(c,I,atol=1e-12)
    assert np.max(abs(I[:v.shape[1],v.shape[1]:]))>1e-4
    if model!="RSM":
        _,D=info.slope_intercept(model,v)
    h=1e-5
    for k,e in enumerate(np.eye(v.size)):
        step=h*e.reshape(v.shape)
        a,b,*_=f.evaluate(v+step)
        c,d,*_=f.evaluate(v-step)
        assert abs((a-c)/(2*h)-g[k])<1e-8
        np.testing.assert_allclose((d-b)/(2*h),I[:,k],rtol=0,atol=1e-8)
        if model!="RSM":
            diff=info.slope_intercept(model,v+step)[0]-info.slope_intercept(model,v-step)[0]
            np.testing.assert_allclose(diff.ravel()/(2*h),D[:,k],atol=1e-9)


def test_extreme_grm_and_invalid_geometry():
    logs,S,H=info.terms("GRM",np.array([[4.9,-5.,-4.998]]),np.array([-14.,14.]))
    assert all(np.isfinite(a).all() for a in (logs,S,H))
    assert logs[0,1,1]<-90
    with pytest.raises(info.Refusal,match="ORDER"):
        info.terms("GRM",np.array([[1.,1.,1.]]),np.array([0.]))
    for matrix,code in [(np.diag([1.,0]),"INFORMATION"),(np.diag([1.,1e-10]),"CONDITION")]:
        with pytest.raises(info.Refusal,match=code):
            info.inverse(matrix)


@pytest.mark.parametrize("model",["GRM","GPCM"])
def test_registered_newton_preserves_full_link(model):
    p=json.loads((ROOT/f"validation/global_output_closure/MASTER_SECOND_{model}_LINK_EVIDENCE.json").read_text())
    X,Y=[p['forms'][side]['packet'] for side in ('X','Y')]
    V=block_diag(X['covariance'],Y['covariance'])
    center=np.r_[X['center'],Y['center']]
    ref=p["R_methods"]["SL"]
    t,w=np.polynomial.hermite.hermgauss(30)
    t*=np.sqrt(2)
    w/=np.sqrt(np.pi)
    start=np.array(ref["AB"])+[0,1e-7]
    q,g=objective_gradient(np.r_[start,center],model,"SL",t,w)
    previous=dict(AB=start,passed=False,gradient_max=max(abs(g)))
    assert previous["gradient_max"]>1e-8
    new=correct(previous,center,V,model,t,w)
    assert new['passed'] and new['gradient_max']<=1e-8
    assert objective_gradient(np.r_[new['AB'],center],model,"SL",t,w)[0]<=q
    assert correct(new,center,V,model,t,w) is new
    np.testing.assert_allclose(new['AB'],ref['AB'],atol=1e-5,rtol=0)
    scale=np.sqrt(np.diag(ref['covariance']))
    assert np.max(abs(np.array(new['covariance'])-ref['covariance'])/np.outer(scale,scale))<.001


def test_reference_mandatory_and_separate(tmp_path,monkeypatch):
    assert scope.supported("GPCM",True,True)
    assert not scope.supported("GPCM",False)
    assert scope.supported("GRM",False)
    p=tmp_path/"routes.json"
    p.write_bytes(scope.REFERENCE.read_bytes()+b" ")
    monkeypatch.setattr(scope,"REFERENCE",p)
    assert not scope.supported("GPCM",True,True)
    assert not scope.supported("GRM",False)


@pytest.mark.parametrize("language",["tr","en"])
def test_export_localization(language):
    from core.polytomous_inference import export_bundle
    a=pd.DataFrame({"Madde":["Q1"],"SH":[.014],"%95 GA alt":[np.nan]})
    _,archive=export_bundle(a)
    with zipfile.ZipFile(io.BytesIO(localized(archive,language,"scope"))) as z:
        b=z.read("Parametre_SH_GA.csv")
        assert b.startswith(b"\xef\xbb\xbf")
        tab=pd.read_csv(io.BytesIO(b))
        book=pd.read_excel(z.open("Parametre_SH_GA.xlsx"))
        assert tab.columns[1]==("SH" if language=="tr" else "SE")
        pd.testing.assert_frame_equal(tab,book)
        assert z.read("KAPSAM.txt")==b"scope"


def test_retained_r_comparisons_and_negative_evidence():
    doc=json.loads((HERE/"results.json").read_text())
    records=doc["records"]
    routes=json.loads(scope.REFERENCE.read_text())
    for route in routes.values():
        for i in route['case']:
            r=records[str(i)]
            if i==3:
                assert not route['item'] and "STATIONARITY" in r["native"]["error"]
                continue
            native=r["native"]
            key="ordered" if i in (0,2) else "." if i in (7,8) else "correction"
            ref=r["stages"][key]
            assert native["passed"] and native["score"]<=1e-5 and native["condition"]<=1e8
            assert ref["mirt"]=="1.48" and "4.6.1" in ref["R"]
            assert ref["passed"] and ref["KKT"]<=1e-5 and ref["optimizer"]["convergence"]==0
            assert ref["LL"]<=1e-6 and ref["prob"]<=1e-10
            assert ref["center"]<=1e-12 and ref["jacobian"]<=1e-8
            assert ref["gap"]<=.001 and ref["objective"]<=.001
            for k in ("common","independent"):
                assert ref[k]["ratio"]<=1 and ref[k]["scaled"]<=.001
            if i==10:
                assert ref["person"] and ref["SD"]<1e-10 and ref["EAP"]<1e-10
                assert r["person_replay"]["audit"]<=1e-6
    for i in ("1","9"):
        r=records[i]["stages"]["ordered"]
        assert not r["passed"] and r["optimizer"]["status"]==5
    a=records["0"]
    assert a["default"]["SE"]==0 and len(a["native"]["SE"])==40
    assert np.all(np.array(a["native"]["SE"])>0)
    assert doc["archived"]["RSM"]["passed"]
    assert all(doc["archived"][m][method]["passed"] for m in ("GRM","GPCM") for method in ("HB","SL"))
    assert doc["NRM"]["expectedR"]["maximum"]<=1e-8
    assert doc["spent"]<=3900
    assert doc["spots"]["0"]["allowed"] is False
    assert all(len(doc["spots"][k]["results"])==20 for k in ("2","4"))


def test_display_filters_before_translation_and_retains_limited_evidence():
    from core.polytomous_inference import export_bundle
    from ui.presentation import clean_export
    from ui.i18n import export_bytes
    a=pd.DataFrame({"Madde":["Q1"],"SH":[.01],"Bilimsel durum (GA)":["NOT CERTIFIED"],
                    "Sınırlılık":[scope.NOTES["CI_SCOPE"]]})
    book,archive=export_bundle(a)
    standalone=export_bytes(clean_export(book,"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                            "summary.xlsx",locale="en")
    with zipfile.ZipFile(io.BytesIO(localized(archive,"en"))) as z:
        tab=pd.read_csv(z.open("Parametre_SH_GA.csv"))
        assert "Limitation" in tab and "Evidence (CI)" not in tab
        pd.testing.assert_frame_equal(tab,pd.read_excel(io.BytesIO(standalone)))
        pd.testing.assert_frame_equal(tab,pd.read_excel(z.open("Parametre_SH_GA.xlsx")))


@pytest.mark.parametrize("module,fn",[("core.irt_masked_univariate","curvature"),
                                      ("core.polytomous_observed_uncertainty","review")])
def test_numerical_proof_in_replay(module,fn):
    from core.reproducible import Recorder
    from ui.reproducible_capture import replay_manifest,python_code,bundle
    rec=Recorder("GRM")
    rec.calls.append(dict(module=module,function=fn,arguments={}))
    manifest=replay_manifest(rec)
    assert manifest["runtime_sha256"]["validation/poly_recovery/routes.json"]==scope.REFERENCE_SHA
    code=python_code(manifest)
    compile(code,"analysis.py","exec")
    assert 'sys.stdout.reconfigure(encoding="utf-8")' in code
    with zipfile.ZipFile(io.BytesIO(bundle(manifest,code))) as z:
        assert z.read("runtime/validation/poly_recovery/routes.json")==scope.REFERENCE.read_bytes()


def test_se_delta_and_pairwise_full_covariance_comparisons():
    import base64
    import zlib
    matrices=json.loads((HERE/"covariances.json").read_text())
    records=json.loads((HERE/"results.json").read_text())["records"]
    for i,enc in matrices.items():
        r=records[i]["native"]
        n=r["free"]
        data={k:np.frombuffer(zlib.decompress(base64.b64decode(s)),dtype="<f8").reshape(n,n)
              for k,s in enc.items()}
        a=data["native"]
        np.testing.assert_allclose(np.sqrt(a.diagonal()),r["SE"],atol=1e-12,rtol=0)
        center=np.reshape(r["center"],(r["J"],-1))
        _,D=info.slope_intercept(r["model"],center)
        np.testing.assert_allclose(np.sqrt(np.diag(D@a@D.T)),r["delta_SE"],atol=1e-12,rtol=0)
        assert ("independent" in data)==(i not in ("1","9"))
        for b in data.values():
            sd=np.sqrt(b.diagonal())
            assert np.linalg.eigvalsh(b)[0]>0 and np.linalg.cond(b)<=1e8
            assert np.max(abs(a-b)/np.outer(sd,sd))<=.001
            assert np.all(abs(np.array(r["SE"])-sd)<=1e-5+.001*sd)


def test_retained_partial_gpcm_and_refusals():
    from types import SimpleNamespace
    from mirt.results.fit_result import FitResult
    from core.irt_masked_univariate import curvature,observed_EAP,SETTINGS
    case=json.loads((HERE/"results.json").read_text())["records"]["10"]
    r=case["native"]
    x=pd.read_csv(ROOT/"validation/evidence/p5_browser/poly_ordinal.csv").to_numpy(float).copy(order="C")
    mask=np.unpackbits(np.frombuffer(bytes.fromhex(case["mask_bits"]),dtype="u1")).reshape(x.shape)
    x[mask.astype(bool)]=np.nan
    assert hashlib.sha256(x.tobytes()).hexdigest()==r["digest"]
    ll,k=r["ll"],r["free"]
    names=[f"Q{i}" for i in range(r["J"])]
    fit=FitResult.from_dict(dict(model=dict(name=r["model"],n_items=r["J"],n_factors=1,
        item_names=names,n_categories=[4]*r["J"],free_parameter_masks=r["masks"]),
        parameters=r["parameters"],log_likelihood=ll,aic=-2*ll+2*k,bic=-2*ll+k*np.log(r["N"]),
        n_parameters=k,n_observations=r["N"],converged=r["converged"],n_iterations=r["iter"]))
    obj=SimpleNamespace(model=r["model"],fit=fit,n_items=r["J"],n_persons=r["N"],
                        n_categories=4,estimation="ML",engine="python_mirt",
                        masked_profile={"case":"GPCM"},solver_settings=SETTINGS)
    tables=curvature(obj,x,names)["tables"]
    np.testing.assert_allclose(tables["Madde_Egrilik_SS"]["Gözlenen bilgi eğrilik SS"],r["SE"],atol=1e-10)
    V=tables["Ortak_Kovaryans"].iloc[:,1:].to_numpy()
    np.testing.assert_allclose(V.diagonal(),np.square(r["SE"]),rtol=1e-9,atol=1e-12)
    assert tables["Parametre_SH_GA"]["%95 GA alt"].isna().all()
    a=observed_EAP(obj,x)
    assert np.isfinite(a["Yetenek (θ)"]).all() and (a["Posterior SS (θ)"]>0).all()
    empty=x.copy()
    empty[0]=np.nan
    assert observed_EAP(obj,empty)["Yetenek (θ)"].isna()[0]
    assert scope.review(obj,empty,names)["code"]=="LIKELIHOOD"
    obj.solver_settings=dict(SETTINGS,n_quadpts=21)
    bad=scope.review(obj,x,names)
    assert bad["code"]=="PRECISION" and bad["table"]["SH"].isna().all()
    assert observed_EAP(obj,x)["Yetenek (θ)"].isna().all()


def test_all_attempts_and_cluster_denominators():
    from collections import Counter
    summary=json.loads((HERE/"confirmation.json").read_text())
    rows=[r.split("\t") for r in (HERE/"outcomes.tsv").read_text().splitlines()]
    assert len(rows)==summary["terminal"]==5000 and summary["orphan"] is None
    assert Counter(s for s,b,c in rows if s!="OK")==summary["refusals"]
    assert all(len(b)==32 and set(b)<={"0","1"} and (s=="OK" or "1" not in b) for s,b,c in rows)
    hits=np.asarray([list(b) for s,b,c in rows],float)
    refusal=sum(summary["refusals"].values())/5000
    assert refusal==.0296 and summary["total_CPU"]<=3900
    for key,sub in (("discrimination",hits[:,:8]),("thresholds",hits[:,8:])):
        rec=summary[key]
        p=sub.mean()
        mcse=sub.mean(1).std(ddof=1)/np.sqrt(5000)
        assert sub.size==rec["denominator"] and rec["covered"]==sub.sum()
        np.testing.assert_allclose([rec["estimate"],rec["MCSE"],rec["lower"],rec["upper"]],
                                   [p,mcse,p-2.69*mcse,p+2.69*mcse],rtol=0,atol=1e-14)
        assert rec["lower"]<.925 and not rec["passed"]
