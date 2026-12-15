"""R-style item Wald table AFTER existing identified joint-ML information gates; no fitting."""
import numpy as np
import pandas as pd
NOTE="Asymptotic pointwise Wald intervals, conditional on correct model, identification and ignorable missingness. Finite-sample coverage is unverified; no certification. Latent nuisance covariance is retained."

def add(outcome,result,*,assumptions_declared=False):
    out={"metadata":dict(result["metadata"]),"tables":dict(result["tables"])}
    out["tables"].pop("Conditional_item_Wald",None)
    if assumptions_declared is not True:return out
    try:
        fit=outcome["fit"];q=fit.model.n_factors;model=outcome["model"]
        if q not in (2,3) or model not in ("2PL","Rasch","1PL (a=1)","GRM","GPCM","PCM","NRM") or outcome.get("exploratory") or (model=="NRM" and q==3 and outcome.get("missing")is not None):
            return out
        meta=out["metadata"]
        if not fit.converged or meta.get("At_box_bound") or meta.get("Joint_information_refusal") or not meta.get("Joint_information_fingerprint") or meta.get("Joint_information_status")!="AVAILABLE WITH LIMITED EVIDENCE":return out
        if not(0<=float(meta["Joint_information_score_per_person"])<=1e-5 and 0<float(meta["Joint_information_condition"])<=1e8 and 0<=float(meta["Joint_information_stability"])<=.001):return out
        table=out["tables"]["Joint_parameter_SD"];cov=out["tables"]["Joint_parameter_covariance"]
        labels=table["Parametre"].astype(str).tolist()
        if len(set(labels))!=len(labels) or cov["Parametre"].astype(str).tolist()!=labels or list(cov.columns[1:])!=labels:return out
        C=cov.iloc[:,1:].to_numpy(float);v=table["Kestirim"].to_numpy(float);se=table["Ortak eğrilik SS"].to_numpy(float)
        if C.shape!=(len(v),len(v)) or not np.isfinite(C).all() or not np.isfinite(v).all() or not np.isfinite(se).all() or np.any(se<=0) or not np.allclose(C,C.T,rtol=0,atol=1e-12):return out
        eig=np.linalg.eigvalsh(C)
        if eig[0]<=0 or eig[-1]/eig[0]>1e8 or not np.allclose(np.diag(C),se**2,rtol=1e-8,atol=1e-12):return out
        # Item coordinates only. Full joint covariance already includes latent-correlation nuisance effects.
        keep=np.array([not label.startswith("rho")for label in labels])
        t=pd.DataFrame({"Parameter":np.array(labels)[keep],"Estimate":v[keep],"Std. Error":se[keep],
                        "Lower 95%":v[keep]-1.96*se[keep],"Upper 95%":v[keep]+1.96*se[keep],
                        "Method":NOTE})
        out["tables"]["Conditional_item_Wald"]=t
        meta["Conditional_item_inference"]=NOTE
        meta["Limitations"]=str(meta.get("Limitations",""))+" "+NOTE
        if "Output_scope"in out["tables"]:
            scope=out["tables"]["Output_scope"].copy();mask=scope.Output=="Item SE/CI"
            scope.loc[mask,"Inferential_status"]="ASYMPTOTIC CONDITIONAL; NOT CERTIFIED"
            scope.loc[mask,"Qualification"]=NOTE
            out["tables"]["Output_scope"]=scope
        out["tables"]["Summary"]=pd.DataFrame([{"Setting":str(k),"Value":str(v)}for k,v in meta.items()])
    except(KeyError,AttributeError,TypeError,ValueError,np.linalg.LinAlgError):
        return {"metadata":dict(result["metadata"]),"tables":{k:v for k,v in result["tables"].items()if k!="Conditional_item_Wald"}}
    return out
