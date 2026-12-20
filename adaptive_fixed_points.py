"""Fixed points and stability of the two-channel adaptive motif with a positive floor.

dg_k/dt = eps + phi(q_k) - g_k,  q_k = I g_k / (g_1 + g_2),  phi(x) = x^mu / (1 + x^mu).

At a fixed point g_k = eps + phi(I u_k) with u_1 = u, u_2 = 1 - u the channel share, so the
fixed points are the roots of the scalar function
    h(u) = u (2 eps + phi(I u) + phi(I (1 - u))) - (eps + phi(I u))
on (0, 1). Roots are bracketed on a fine grid and refined with Brent's method. Stability is
read from the eigenvalues of the analytical 2 x 2 Jacobian. Simulations from three initial
states record whether the dynamics end in distinct states. Deterministic; no random numbers.
"""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

EPS = 1e-4
MUS = (0.7, 1.2, 2.0, 3.0)
INFLOWS = (0.1, 0.4, 1.0, 2.0, 4.0)


def phi(x, mu):
    return x**mu / (1 + x**mu)


def dphi(x, mu):
    return mu * x**(mu - 1) / (1 + x**mu) ** 2


def roots(mu, inflow, eps=EPS, grid=200001):
    h = lambda u: u * (2 * eps + phi(inflow * u, mu) + phi(inflow * (1 - u), mu)) - (eps + phi(inflow * u, mu))
    us = np.linspace(1e-9, 1 - 1e-9, grid)
    hv = h(us)
    found = []
    for i in np.flatnonzero(np.sign(hv[:-1]) * np.sign(hv[1:]) <= 0):
        if hv[i] == 0:
            found.append(us[i])
        elif hv[i + 1] != 0:
            found.append(brentq(h, us[i], us[i + 1], xtol=1e-14))
    return np.unique(np.round(found, 9))


def jacobian(u, mu, inflow, eps=EPS):
    g = np.array([eps + phi(inflow * u, mu), eps + phi(inflow * (1 - u), mu)])
    total = g.sum()
    q = inflow * g / total
    J = -np.eye(2)
    for k in range(2):
        for j in range(2):
            dq = inflow * ((k == j) * total - g[k]) / total**2
            J[k, j] += dphi(q[k], mu) * dq
    return J


def elasticity(mu, inflow, eps=EPS):
    x = inflow / 2
    p = phi(x, mu)
    return mu * p / max(x**mu, 1e-30) * p / (p + eps)


def simulate(mu, inflow, eps=EPS):
    def rhs(t, g):
        return eps + phi(inflow * g / g.sum(), mu) - g
    finals = [solve_ivp(rhs, [0, 500], init, rtol=1e-8, atol=1e-10).y[:, -1] for init in ([.1, .9], [.9, .1], [.5, .5])]
    gap = abs(finals[0][0] - finals[1][0])
    return gap / max(finals[0].sum(), finals[1].sum(), 1e-12) > 0.01


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for mu, inflow in product(MUS, INFLOWS):
        pts = []
        for u in roots(mu, inflow):
            lead = np.linalg.eigvals(jacobian(u, mu, inflow)).real.max()
            pts.append((u, lead))
        sym = [lead for u, lead in pts if abs(u - 0.5) < 1e-6]
        stable = [(u, lead) for u, lead in pts if lead < 0]
        rows.append(dict(mu=mu, inflow=inflow, elasticity=elasticity(mu, inflow),
                         symmetric_eigenvalue=sym[0] if sym else np.nan,
                         symmetric_unstable=bool(sym and sym[0] > 0),
                         fixed_points=len(pts), stable_states=len(stable),
                         stable_asymmetric=sum(abs(u - 0.5) > 1e-6 for u, _ in stable),
                         distinct_final_states=simulate(mu, inflow)))
    table = pd.DataFrame(rows)
    table.to_csv(args.out / 'adaptive_fixed_points.csv', index=False)
    print('combinations', len(table), 'symmetric unstable', int(table.symmetric_unstable.sum()),
          'multistable', int((table.stable_states >= 2).sum()), 'three stable', int((table.stable_states == 3).sum()),
          'distinct finals', int(table.distinct_final_states.sum()))


if __name__ == '__main__':
    main()
