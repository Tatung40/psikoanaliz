"""Conditional link regions derived only AFTER the existing complete ML packet gates."""
import numpy as np
import pandas as pd
from scipy.stats import chi2

NOTE="Asimptotik %95 Wald bölgesi; bağımsız formlar ve düzenli iç ML noktası varsayımı. Sonlu örneklem kapsaması doğrulanmadı; sertifika değildir."

def add_link_region(result):
    model=result["meta"].get("Model ailesi")
    method=result["meta"].get("Bağlantılama yöntemi")
    if model not in ("2PL","3PL","GRM","GPCM") or method not in ("haebara","stocking-lord"):
        return result
    table=result["tables"]["AB kovaryansı"]
    if list(table.columns)!=["Parametre","A","B"] or table["Parametre"].tolist()!=["A","B"]:
        raise ValueError("Original A/B covariance order required.")
    C=table[["A","B"]].to_numpy(float)
    center=np.array([result["meta"]["A"],result["meta"]["B"]],float)
    if not np.isfinite(center).all() or C.shape!=(2,2) or not np.isfinite(C).all() or not np.allclose(C,C.T,rtol=0,atol=1e-12):
        raise ValueError("Finite full symmetric covariance required.")
    ev=np.linalg.eigvalsh(C)
    if ev[0]<=0 or ev[-1]/ev[0]>1e8:
        raise ValueError("Regular PD/conditioning prerequisite failed.")
    out={**result,"meta":dict(result["meta"]),"tables":dict(result["tables"]),"warnings":list(result["warnings"])}
    out["meta"].update({"Koşullu çıkarım":"ASYMPTOTIC CONDITIONAL / NOT CERTIFIED","Çıkarım sınırlılığı":NOTE})
    # Ellipse (z-center)' C^-1 (z-center) <= chi2_2(.95); no diagonal replacement.
    out["tables"]["Kosullu_AB_Bolgesi"]=pd.DataFrame([{
        "A":center[0],"B":center[1],"V_AA":C[0,0],"V_AB":C[0,1],"V_BB":C[1,1],
        "Mahalanobis_kare_siniri":float(chi2.ppf(.95,2)),"Duzen":"A,B",
        "Kosul":NOTE,"Sertifika":False}])
    out["warnings"].append(NOTE)
    return out
