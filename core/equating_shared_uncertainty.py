"""Registered frequency-level SEE. Numerical evidence is LIMITED, not CI coverage."""
import hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ASSETS=("validation/mega_scientific_closure/A_EVIDENCE.json","validation/mega_scientific_closure/PROTOCOL.json","validation/mega_scientific_closure/see_kernel.py")
def _fingerprint():
 return tuple(hashlib.sha256(p.read_bytes()).hexdigest()if p.is_file()else"MISSING"for p in(Path(__file__),*(ROOT/p for p in ASSETS)))
def _require(profile):
 try:r=json.loads((ROOT/ASSETS[0]).read_text())["models"][profile]
 except(OSError,KeyError,ValueError):raise ValueError("SEE için bağımsız sayısal doğrulama kaydı yok.")
 if not r.get("passed")or not all(r.get("gates",{}).values()):raise ValueError("SEE doğrulama koşulları sağlanmadı.")
def _counts(x,ndim):
 a=np.asarray(x,float)
 if a.ndim!=ndim or not np.isfinite(a).all()or np.any(a<0)or np.any(a!=np.floor(a))or a.sum()<=1:raise ValueError("SEE için geçerli tam sayı frekansları gerekli.")
 return a
def bootstrap_frequency_see(design,type,*,fx=None,fy=None,xy=None,draws=None,seed=2026120501):
 profile=design+"_"+type;_require(profile)
 if profile not in("SG_linear","SG_equipercentile","EG_equipercentile"):raise ValueError("Doğrulanmamış bootstrap SEE.")
 rng=np.random.default_rng(seed)
 if design=="SG":
  a=_counts(xy,2)
  if draws is None:draws=[dict(x=rng.multinomial(int(a.sum()),(a/a.sum()).ravel()).reshape(a.shape).tolist())for _ in range(64)]
 else:
  a,b=_counts(fx,1),_counts(fy,1)
  if draws is None:draws=[dict(x=rng.multinomial(int(a.sum()),a/a.sum()).tolist(),y=rng.multinomial(int(b.sum()),b/b.sum()).tolist())for _ in range(64)]
 if len(draws)!=64:raise ValueError("Kayıtlı SEE kapsamı64 tekrar gerektirir.")
 for draw in draws:
  dx=_counts(draw["x"],2 if design=="SG"else 1)
  if dx.shape!=a.shape or dx.sum()!=a.sum():raise ValueError("Bootstrap örneklemi özgün frekans yapısıyla uyuşmuyor.")
  if design=="EG":
   dy=_counts(draw["y"],1)
   if dy.shape!=b.shape or dy.sum()!=b.sum():raise ValueError("Bağımsız Y örneklemi uyuşmuyor.")
 from validation.mega_scientific_closure.see_kernel import bootstrap_see
 _,se=bootstrap_see(draws,design,type);sha=hashlib.sha256(json.dumps(draws,sort_keys=True,separators=(",",":")).encode()).hexdigest()
 return dict(SEE=se,draws=draws,seed=seed,reps=64,draw_sha256=sha,RNG="NumPy PCG64; same-draw R agreement, not bit-identical R seed stream",uncertainty="64-replicate bootstrap SD; no CI coverage certification",status="AVAILABLE WITH LIMITED EVIDENCE")
def joint_kernel_see(design,countsP,countsQ=None,*,equating=None,kernel="gaussian"):
 profile="kernel_SG"if design=="SG"else"kernel_NEAT"if design=="NEAT_CE"else None
 if profile is None or kernel!="gaussian":raise ValueError("Analitik SEE yalnız doğrulanmış Gauss SG/NEAT-zincir deseni için açık.")
 _require(profile)
 from validation.mega_scientific_closure.see_kernel import kernel_see
 _,see=kernel_see(design,countsP,countsQ,equating=equating)
 return dict(SEE=see,status="AVAILABLE WITH LIMITED EVIDENCE",uncertainty="Full saturated multinomial paired covariance; conditional bandwidth; no CI coverage")
