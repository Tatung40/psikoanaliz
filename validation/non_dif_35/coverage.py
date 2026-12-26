"""Fixed-size dataset-cluster arithmetic. No campaign or inference entry point."""
import numpy as np


def gate(covered,refused):
    """One prespecified block (or one method), one row per attempted dataset."""
    y,r=np.asarray(covered),np.asarray(refused)
    if (y.ndim!=2 or y.shape[0]!=5000 or not y.shape[1] or r.shape!=(5000,)
            or r.dtype!=bool or y.dtype!=bool):
        raise ValueError("5000 complete boolean records required")
    y=y & ~r[:,None]
    rates=y.mean(axis=1)
    mean=rates.mean()
    se=rates.std(ddof=1)/np.sqrt(len(rates))
    lo,hi=mean-2.690*se,mean+2.690*se
    return dict(coverage=mean,items=y.mean(axis=0),MCSE=se,lower=lo,upper=hi,
                refusal=r.mean(),passed=bool(r.mean()<=.01 and se<=.004
                and lo>=.925 and hi<=.975 and abs(int(y.sum())*100-95*y.size)<=2*y.size))


def admission(native_seconds,remaining):
    if not np.isfinite([native_seconds,remaining]).all() or native_seconds<=0:
        raise ValueError('missing native timing')
    estimate=1.5*native_seconds*5000+120
    return estimate,estimate<=remaining
