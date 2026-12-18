"""Recheck permanent aggregate evidence, without fitting, R execution, or Monte Carlo."""
import base64,hashlib,io,json,zipfile
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
RAW_SHA="f1f3ab859a52e26fd8b27722b6077f6aaced02f1c1cdedf07dd37a5f63cec79a"
def sha(b):return hashlib.sha256(b).hexdigest()
def verify(raw=None):
    manifest=json.loads((HERE/"EVIDENCE_MANIFEST.json").read_text())
    assert manifest["run"]==50206219303 and manifest["commit"]=="e5669930c181c7f2441681f8ed3b641e9a821f9e"
    raw=base64.b64decode((HERE/"RAW_EVIDENCE.zip.b64").read_bytes()) if raw is None else raw
    assert sha(raw)==manifest["raw_zip_sha256"]==RAW_SHA
    cmp_bytes=(HERE/"COMPARISON.json").read_bytes()
    assert sha(cmp_bytes)==manifest["comparison_json_sha256"]
    cmp=json.loads(cmp_bytes)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert set(z.namelist())==set(manifest["members"])
        assert all(sha(z.read(n))==h for n,h in manifest["members"].items())
        assert z.read("validation/mnrm3d_louis/PROTOCOL.json")== (HERE/"PROTOCOL.json").read_bytes()
        prefix="validation-output/mnrm3d_louis/"
        read=lambda n:json.loads(z.read(prefix+n))
        p,r=read("Python.json"),read("R_INFORMATION.json")
        A=read("INFORMATION_RAW.json");R=read("R_RAW_HESSIANS.json")
        c,l=read("CHART_DIAGNOSTICS.json"),read("LOUIS_DIAGNOSTICS.json")
        nr,rr=read("NATIVE_EXECUTION.json"),read("R_EXECUTION.json")
        assert read("VERSIONS.json")["mirt"]=="1.48"
        assert p["preflight"] and r["passed_preflight"] and p["full_coordinates"]==r["full_coordinates"]==75
        assert sum(r["free_R_mask"])==75
        assert p["new_item_calibrations"]==r["new_item_calibrations"]==p["Monte_Carlo"]==r["Monte_Carlo"]==0
        assert nr["returncode"]==rr["returncode"]==0 and nr["CPU_seconds"]+rr["CPU_seconds"]<=900
        assert abs(nr["CPU_seconds"]+rr["CPU_seconds"]-cmp["CPU_seconds"])<=1e-9
        assert c["old_max_slope"]>=4.9999 and c["max_slope"]<4.9999 and c["max_intercept"]<5.9999
        assert max(c["old_score"],c["new_score"],p["score_per_person"],r["score_per_person"])<=1e-5
        assert max(c["archived_LL_gap"],c["likelihood_gap"],p["likelihood_identity"],r["likelihood_identity"],l["likelihood_gap"])<=1e-6
        assert max(p["acceleration_identity"],r["acceleration_identity"],c["transformed_score_gap"])<=1e-8
        assert max(c["probability_gap"],p["full_probability_identity"],r["full_probability_identity"])<=1e-10
        assert max(r["center_drift"],r["free_coordinate_center_gap"],np.max(abs(np.asarray(p["center"])-r["center"])))<=1e-12
        assert r["Jacobian_gap"]<=1e-8 and l["score_gap"]<=1e-4 and l["congruence"]<=1e-8
        B=np.eye(75);T=np.array([[0.,0.,-1.],[1.,0.,-1.],[0.,1.,-1.]])
        for i in range(24):B[3*i:3*i+3,3*i:3*i+3]=T
        C=np.linalg.inv(B)
        assert np.max(abs(B@np.asarray(p["original_center"])-p["center"]))<=1e-12
        I=np.asarray(A["information"]);I0=np.asarray(A["original_information"]);J=np.asarray(r["information"])
        V=np.asarray(p["covariance"]);W=np.asarray(r["covariance"])
        H1=np.asarray(A["H1"]);H2=np.asarray(A["H2"]);G1=np.asarray(R["H"]);G2=np.asarray(R["H2"])
        for M in (I,I0,J,B.T@J@B,V,W):
            assert M.shape==(75,75) and np.isfinite(M).all()
            assert np.max(abs(M-M.T))<=1e-8
            eig=np.linalg.eigvalsh(M);assert eig[0]>0 and eig[-1]/eig[0]<=1e8
        np.testing.assert_allclose(I@V,np.eye(75),atol=1e-9,rtol=0)
        np.testing.assert_allclose(J@W,np.eye(75),atol=1e-9,rtol=0)
        def norm(A,M):
            sd=np.sqrt(np.diag(M));return np.max(abs(A)/np.outer(sd,sd))
        assert norm(I0-B.T@I@B,I0)<=1e-8
        for K,U,Z in ((I,H1,H2),(I0,B.T@H1@B,B.T@H2@B)):
            assert max(norm(U-Z,K),norm(U+K,K),norm(Z+K,K))<=.001
        assert norm(G1-G2,J)<=.001 and norm(B.T@(G1-G2)@B,B.T@J@B)<=.001
        for X,Y,label in ((V,W,"new_chart"),(C@V@C.T,C@W@C.T,"original_chart_backtransform")):
            a,b=np.sqrt(np.diag(X)),np.sqrt(np.diag(Y))
            se=float(np.max(abs(a-b)));std=float(np.max(abs(X-Y)/np.outer(b,b)))
            assert np.all(abs(a-b)<=1e-5+.001*abs(b)) and std<=.001
            assert abs(se-cmp[label]["SE_gap"])<=1e-9 and abs(std-cmp[label]["standardized_covariance_gap"])<=1e-9
        prob=np.max(abs(np.asarray(p["probability"])-np.transpose(np.asarray(r["probability"]),(1,0,2))))
        assert prob<=1e-10 and abs(prob-cmp["max_probability_gap"])<=1e-12
    assert cmp["passed"] and len(cmp["gates"])==10 and all(cmp["gates"].values())
    assert cmp["original_status_changes"]==cmp["new_calibrations"]==cmp["Monte_Carlo"]==0
    scope=json.loads((HERE/"SCOPED_EVIDENCE.json").read_text())
    assert scope["historical_status_changes"]==0 and scope["production_changes"]==0
    assert scope["qualified_status"]=="AVAILABLE WITH LIMITED EVIDENCE"
    return cmp
if __name__=="__main__":
    print("FROZEN_LOUIS_ARCHIVE_PASS",verify()["CPU_seconds"])
