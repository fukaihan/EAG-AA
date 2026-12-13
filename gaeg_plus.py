import numpy as np
from common import Recorder, initialize, validate


def gaeg_plus(init, F, eta, maxit=1000, *, rho=None, r=3.0, beta=None, tol=1e-8):
    r"""
    Initialization: x_0=J_{\eta.*A}(v-eta.*F(v)),c_0=1/eta .* (v-eta.*F(v)-x_0)
                    y_{-1}=y_0=x_0, z_0=F(x_0)+c_0
    loop:t_{k+1}=t_k+1, theta_k=(t_k-r-mu)/t_{k+1},gamma_k=(t_k-r+1)/t_k,
         eta_k=((eta-beta)t_k-delta)/t_{k+1},lambda_k=eta.*t_k/t_{k+1},v_k=beta.*t_k/t_{k+1}
         delta=(r-1)beta+(r-2)(eta-beta)/(mu+1)
         x_{k+1}=J_{eta.*A}(y_k-eta.*F(y_k)+eta.*gamma_k.*z_k)
         c_{k+1}=[y_k-eta.*F(y_k)+eta.*gamma_k.*z_k-x_{k+1}]/eta
         z_{k+1}=F(x_{k+1})+c_{k+1}
         y_{k+1}=x_{k+1}+theta_k(x_{k+1}-x_k)-eta_k.*z_{k+1}+lambda_k(F(y_k)+c_{k+1})-v_k.*z_k
    """
    eta, r, tol = float(eta), float(r), float(tol)
    init = validate(init, F, eta, maxit, tol)
    h = -float(F.rho if rho is None else rho)
    
    if not (0 <= 2*h < eta and np.isfinite(r) and r > 2):
        raise ValueError("Require 0 <= -2*rho < eta < 1/L and finite r > 2")

    beta = (eta + 2*h)/2 if beta is None else float(beta)
    if not 2*h < beta < eta:
        raise ValueError("Require -2*rho < beta < eta")

    omega = (eta-beta)/2
    delta = (r-1)*beta + (r-2)*omega
    phi_hat = (1-(F.L*eta)**2)/(2*(F.L*eta)**2)
    Gamma = ((r-2)**2*eta**2 + (4*r-6)*eta*beta - (r*r-2)*beta**2)/4
    Gamma_hat = 2*Gamma/(r-2) + 4*h*omega*r
    t0 = max((r+1)/2 + eta/(2*phi_hat*omega), Gamma_hat/(eta-beta)**2,
             4*h*(eta-omega*(r+1))/(omega*(beta-2*h)), eta*(r-1)/(eta-beta))
    if not np.isfinite(t0):
        raise ValueError("Nonfinite t0")

    x, c, _ = initialize(init, F, eta)
    y = x.copy()
    fx = F.F(x)
    z = fx + c
    rec = Recorder("GAEG+", F, x, tol)
    if not np.isfinite(rec.initial_residual_sq):
        rec.status = "nonfinite"
    elif rec.initial_residual_sq <= tol**2:
        rec.status = "converged"
    else:
        for k in range(maxit):
            t = t0 + k
            theta = (t-r-1)/(t+1)
            gamma = (t-r+1)/t
            eta_k = ((eta-beta)*t-delta)/(t+1)
            lam = eta*t/(t+1)
            nu = beta*t/(t+1)

            fy = fx if k == 0 else F.F(y)
            q = y - eta*fy + eta*gamma*z
            x_next = F.resolvent(q, eta)
            c = (q-x_next)/eta
            z_next = F.F(x_next) + c
            y = (x_next + theta*(x_next-x) - eta_k*z_next
                 + lam*(fy+c) - nu*z)
            x, z = x_next, z_next
            if rec.add(x, c, accepted=True):
                break

    return rec.result(x, c, rho=-h, eta=eta, r=r, mu=1.0, beta=beta,
                      delta=delta, t0=t0, resolvent_calls=1+len(rec.values))
