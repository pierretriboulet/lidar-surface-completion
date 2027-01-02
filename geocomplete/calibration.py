"""Validation-only uncertainty calibration; no exchangeability claim across sites."""
import numpy as np

def fit_scale(errors, sigma):
    e=np.asarray(errors,dtype=float)
    s=np.maximum(np.asarray(sigma,dtype=float),1e-6)
    if not e.size or e.shape!=s.shape or not np.isfinite(e/s).all():
        raise ValueError("invalid validation residuals")
    return float(np.clip(np.sqrt(np.mean((e/s)**2)),0.05,100.))

def empirical_multiplier(errors,sigma,coverage=0.9):
    """Empirical finite-sample quantile; spatial dependence limits guarantees."""
    if not 0<coverage<1:
        raise ValueError("invalid coverage")
    scores=np.sort(np.abs(np.asarray(errors))/np.maximum(np.asarray(sigma),1e-6))
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid calibration scores")
    rank=int(np.ceil((len(scores)+1)*coverage))
    return float(scores[min(rank,len(scores))-1])

def diagnostics(errors,sigma,multiplier=1.644854):
    e=np.asarray(errors,dtype=float)
    s=np.maximum(np.asarray(sigma,dtype=float),1e-6)
    return {"coverage":float(np.mean(np.abs(e)<=multiplier*s)),
            "mean_width_m":float(2*multiplier*np.mean(s)),
            "nll":float(np.mean(np.log(s)+0.5*(e/s)**2+0.5*np.log(2*np.pi)))}
