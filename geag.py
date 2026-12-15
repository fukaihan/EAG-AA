import numpy as np
from common import Recorder, initialize, validate


def geag(init, F, alpha, theta, maxit=1000, *, anchor=None, tol=1e-8):
    r"""
    Initialization: x_0=J_{theta.*A}(init-theta.*F(init)),
                    c_0=1/theta.*(init-theta.*F(init)-x_0),
                    varepsilon_k=alpha/(theta.*(k+1)),
                    lambda_k=theta/(1+theta.*varepsilon_k).
    Loop: y_{k+1}=x_k-alpha/(k+1).*(x_k-v)-theta.*(F(x_k)+c_k)
          u_{k+1}=1/(1+alpha/(k+2)).*(x_k+alpha/(k+2).*v-theta.*F(y_{k+1}))
          x_{k+1} = J_{lambda_{k+1}.*A}(u_{k+1})
          c_{k+1} = (u_{k+1} - x_{k+1}) / \lambda_{k+1}
    """
    init = validate(init, F, theta, maxit, tol)
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    x, c, v = initialize(init, F, theta)
    if anchor is not None:
        v = np.asarray(anchor, dtype=float)
        if v.ndim == 0:
            v = np.full(F.dim, float(v))
        if v.shape != (F.dim,) or not np.all(np.isfinite(v)):
            raise ValueError("anchor must be a finite scalar or a vector of length F.dim")
        v = v.copy()
    rec = Recorder("G-EAG", F, x, tol)

    for k in range(maxit):
        t_plus = alpha / (k + 2)
        lam = theta / (1.0 + t_plus)

        y = x - (alpha / (k + 1)) * (x - v) - theta * (F.F(x) + c)
        q = (x + t_plus * v - theta * F.F(y)) / (1.0 + t_plus)
        x = F.resolvent(q, lam)
        c = (q - x) / lam

        if rec.add(x, c, accepted=True):
            break

    return rec.result(x, c, anchor=v.copy(), alpha=alpha,
                      resolvent_calls=1 + len(rec.values))
