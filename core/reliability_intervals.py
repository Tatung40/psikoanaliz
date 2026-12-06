"""Feldt parallel-normal alpha interval, matched to actual psych::alpha.ci."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import f
ROOT=Path(__file__).resolve().parents[1]
PROOF="validation/global_output_closure/MASTER_FELDT_EVIDENCE.json"
WARNING="Feldt aralığı tam veri, bağımsız bireyler ve paralel-normal madde modeli varsayar. Pozitif örneklem alfa dışındaki retler korunur; genel veri için koşulsuz kapsama sertifikası değildir."
def feldt_interval(alpha,n,k,level=.95):
 proof=json.loads((ROOT/PROOF).read_text())
 if not proof["passed"]or proof["cases"]!=54 or proof["endpoint_max"]>1e-12:raise ValueError("Feldt sayısal referans kapısı geçmedi.")
 if not all(np.isfinite([alpha,n,k,level]))or not 0<alpha<=1 or n<=3 or k<=1 or n!=int(n)or k!=int(k)or not 0<level<1:raise ValueError("Pozitif alfa, geçerli tam örneklem/madde sayısı ve güven düzeyi gerekli.")
 q=(1-level)/2;df1=n-1;df2=(n-1)*(k-1)
 lower=1-(1-alpha)*f.ppf(1-q,df1,df2);upper=1-(1-alpha)*f.ppf(q,df1,df2)
 return dict(lower=float(lower),upper=float(upper),warning=WARNING,df1=int(df1),df2=int(df2))
