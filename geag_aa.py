from collections import deque

import numpy as np
from common import Recorder, initialize, validate


def geag_aa(init, F, alpha, theta, maxit=1000, *, m=3, eta0=100.0,
            beta=1.0, coefficient_bound=5000.0, tol=1e-8, rcond=1e-12):

    init = validate(init, F, theta, maxit, tol)
    alpha, eta0, beta = float(alpha), float(eta0), float(beta)
    
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be positive and finite")
    if not 0.0 < beta <= 1.0:
        raise ValueError("Require 0 < beta <= 1")
    coefficient_bound = float(coefficient_bound)

    x, c, v = initialize(init, F, theta)
    rec = Recorder("G-EAG-AA", F, x, tol)
    history = deque(maxlen=int(m) + 1)
    D_values, thresholds = [], []
    candidate_failures = 0
    resolvent_calls = 1

    for k in range(maxit):
        # Step 1. Extra-anchor-gradient step.
        t_plus = alpha / (k + 2)
        lam = theta / (1.0 + t_plus)
        anchor_weight = alpha / (k + 2 + alpha)

        y = x - (alpha / (k + 1)) * (x - v) - theta * (F.F(x) + c)
        q_bar = (x + t_plus * v - theta * F.F(y)) / (1.0 + t_plus)
        x_bar = F.resolvent(q_bar, lam)
        resolvent_calls += 1
        c_bar = (q_bar - x_bar) / lam
        omega_bar = x_bar + lam * c_bar - anchor_weight * v

        # Step 2. Keep m_k + 1 raw pairs. Use the current lambda and
        v_bar = (v + x_bar) / 2.0
        history.append((x, c, v, x_bar, c_bar, v_bar))
        m_k = len(history) - 1
        threshold = eta0 / (k + 2) ** 2
        D = np.inf
        accepted = False
        v_tilde = v_bar  # Single-column fallback if the least-squares solve fails.

        try:
            R = np.column_stack([
                np.concatenate((xb - xi + lam * (cb - ci), vb - vi))
                for xi, ci, vi, xb, cb, vb in history
            ])
            if not np.all(np.isfinite(R)):
                raise FloatingPointError("nonfinite AA residuals")

            if m_k == 0:
                weights = np.ones(1)
            else:
                # R @ weights = R[:, -1] - diff(R) @ gamma, sum(weights) = 1.
                delta_R = np.diff(R, axis=1)
                gamma = np.linalg.lstsq(delta_R, R[:, -1], rcond=rcond)[0]
                weights = np.concatenate((gamma[:1], np.diff(gamma),
                                          [1.0 - gamma[-1]]))
            if not np.all(np.isfinite(weights)):
                raise FloatingPointError("nonfinite AA weights")
                
            # Safeguard the Anderson coefficients.
            s_k = np.sum(np.abs(weights))
            if not np.isfinite(s_k):
                raise FloatingPointError("nonfinite AA weight norm")

            if s_k > coefficient_bound:
                delta_k = (coefficient_bound - 1.0) / (s_k - 1.0)
                weights *= delta_k
                weights[-1] += 1.0 - delta_k            

            omega_outputs = np.column_stack([
                xb + lam * cb - anchor_weight * vi
                for _, _, vi, xb, cb, _ in history
            ])
            v_outputs = np.column_stack([vb for _, _, _, _, _, vb in history])
            omega_tilde = omega_outputs @ weights
            v_tilde = v_outputs @ weights

            # Step 3. Compute the trial pair before testing D_k (line 11).
            q_tilde = omega_tilde + anchor_weight * v_tilde
            if not np.all(np.isfinite(q_tilde)):
                raise FloatingPointError("nonfinite AA resolvent input")
            x_tilde = F.resolvent(q_tilde, lam)
            resolvent_calls += 1
            c_tilde = (q_tilde - x_tilde) / lam
            if not (np.all(np.isfinite(x_tilde)) and np.all(np.isfinite(c_tilde))):
                raise FloatingPointError("nonfinite AA candidate")

            D_sq = ((1.0 + t_plus) ** 2 * np.sum((omega_tilde - omega_bar) ** 2)
                    + np.sum((v_tilde - v) ** 2) / (k + 2))
            D = float(np.sqrt(D_sq))
            accepted = np.isfinite(D) and D <= threshold
        except (np.linalg.LinAlgError, FloatingPointError):
            candidate_failures += 1
            if not np.all(np.isfinite(v_tilde)):
                v_tilde = v_bar

        if accepted:
            x, c, v = x_tilde, c_tilde, v_tilde
        else:
            x, c = x_bar, c_bar
            v = v + (2.0 * beta / (k + 2)) * (v_tilde - v)

        D_values.append(D)
        thresholds.append(threshold)
        if rec.add(x, c, accepted=accepted):
            break

    return rec.result(
        x, c, v_final=v, alpha=alpha, beta=beta,
        D=np.asarray(D_values), threshold=np.asarray(thresholds),
        candidate_failures=candidate_failures, resolvent_calls=resolvent_calls
    )
