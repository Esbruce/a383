"""The model with fixed age windows: age is a continuous variable.

u(tau, t) is the proportion of people aged tau who speak A. Stage i covers ages [A_i, A_{i+1}).

    du/dt + du/dtau = c_i [ s_i P_i^a (1 - u) - (1 - s_i) (1 - P_i)^a u ]     (tau in stage i)
    P_i(t)          = mean of u over the ages in stage i
    u(0, t)         = P_3(t)                                               (newborns copy the parents)

Nobody dies before L and births are 1/L per year, so the age density is 1/L and
x_i = n_i P_i with n_i = D_i / L, the same as in model.py.

Every parent aged E_w to E_p has the same birth rate, so the age of the parent at a birth is
uniform on [E_w, E_p]: mean M = (E_w + E_p) / 2, SD W / sqrt(12) with W = E_p - E_w. Each person
has exactly one child over the parental window whatever M and W are, so moving M changes
the timing of births and not lifetime fertility.

Solved along characteristics: every step of length h, each cohort switches for h years (exactly,
with the stage proportions P_i held fixed during the step), then everyone ages by h.
"""
import numpy as np


def stage_edges(M, W, E_i=12, L=80):
    """Stage boundaries [0, E_i, E_w, E_p, L] for a parental window of width W centred on M."""
    E_w, E_p = M - W / 2, M + W / 2
    if not 0 < E_i < E_w < E_p < L:
        raise ValueError(f"need 0 < E_i < E_w < E_p < L, got E_i={E_i}, E_w={E_w}, E_p={E_p}, L={L}")
    return [0, E_i, E_w, E_p, L]


def _grid(edges, h):
    """Age cells of width h (cell centres), and the stage each cell belongs to."""
    N = int(round(edges[-1] / h))
    ages = (np.arange(N) + 0.5) * h
    stage = np.searchsorted(edges[1:-1], ages, side="right")
    return ages, stage


def _solve(u, stage, c, s, a, steps, h, newborns=True):
    """Step the age profile u forward. Returns the stage proportions P_i at every step."""
    c, s = np.asarray(c, float)[stage], np.asarray(s, float)[stage]
    means = lambda u: np.array([u[stage == i].mean() for i in range(4)])
    P_hist = np.empty((steps + 1, 4))
    P_hist[0] = means(u)
    for k in range(steps):
        P = P_hist[k][stage]
        # switching: du/dt = r_BA (1 - u) - r_AB u, solved exactly over h with P fixed
        r_BA = c * s * P ** a
        r_AB = c * (1 - s) * (1 - P) ** a
        rate = r_BA + r_AB
        moving = rate > 0
        u_star = np.where(moving, r_BA / np.where(moving, rate, 1), u)
        u = u_star + (u - u_star) * np.exp(-rate * h)
        # ageing: everyone moves up one cell, the oldest cell dies, newborns copy the parents
        births = u[stage == 2].mean() if newborns else 0.0
        u = np.concatenate(([births], u[:-1]))
        P_hist[k + 1] = means(u)
    return P_hist, u


def simulate_age(u0, edges, c, s, a, years=100, h=0.1, points=1001):
    """Solve the age-structured model.

    u0     proportion speaking A at t = 0: a number (the same at every age) or a function of age.
    edges  [0, E_i, E_w, E_p, L], for example from stage_edges.
    Returns (t, x, ages, u): x has shape (4, points) with x[i] = n_i P_i, like simulate() in
    analysis.py, and u is the proportion speaking A at each age at the end.
    """
    ages, stage = _grid(edges, h)
    u = np.clip(u0(ages) if callable(u0) else np.full(ages.size, float(u0)), 0, 1)
    steps = int(round(years / h))
    P_hist, u = _solve(u, stage, c, s, a, steps, h)

    n = np.diff(edges) / edges[-1]
    t_steps = np.arange(steps + 1) * h
    t = np.linspace(0, years, points)
    x = np.array([n[i] * np.interp(t, t_steps, P_hist[:, i]) for i in range(4)])
    return t, x, ages, u


def parent_age_at_birth(edges, h=0.1):
    """Mean and SD of the parent's age at a birth, measured by running the solver.

    Starts one cohort of newborns, with no switching and no further births, and records how
    much of the parental stage it fills at each time. That is the share of births it has then.
    """
    ages, stage = _grid(edges, h)
    u = np.zeros(ages.size)
    u[0] = 1.0
    steps = int(round(edges[-1] / h))
    P_hist, _ = _solve(u, stage, [0] * 4, [0.5] * 4, 1.0, steps, h, newborns=False)
    w = P_hist[:, 2] / P_hist[:, 2].sum()
    age = (np.arange(steps + 1) + 0.5) * h     # the cohort's age, measured at cell centres
    mean = (w * age).sum()
    return mean, np.sqrt((w * (age - mean) ** 2).sum())
