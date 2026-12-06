
"""Freeze exact new PORT script from unchanged independent mirt probability reference; no math."""
from pathlib import Path
import json
root=Path("validation-output/megaIII/scalar")
source=Path("validation/mega_scientific_closure/univariate_reference.R").read_text()
old='started<-proc.time()[3];opt<-optim(cold,objective,method="L-BFGS-B",lower=lower,upper=upper,control=list(maxit=500,factr=100,pgtol=1e-8,ndeps=rep(1e-6,length(cold))))'
new='started<-proc.time()[3];opt<-nlminb(cold,objective,lower=lower,upper=upper,control=list(iter.max=500,eval.max=5000,rel.tol=1e-10,x.tol=1e-10));opt$value<-opt$objective;opt$counts<-opt$evaluations'
assert source.count(old)==1
source=source.replace(old,new).replace('API="stats::optim on actual mirt1.48 probtrace observed marginal likelihood plus actual stats prior densities; cold start independent of native estimated items"','API="stats::nlminb PORT on actual mirt1.48 probtrace observed marginal ML; identical physical bounds, cold start independent of Native items; no EM"')
(root/"REFERENCE_PORT.R").write_text(source)
