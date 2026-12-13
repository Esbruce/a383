"""Does delaying parenthood change the conditions for coexistence, or only the speed of decline?

For each delay (E_w and E_p moved together, see stages() in langcomp/model.py) this finds every equilibrium of
the model and its stability, and plots them against E_p, the mean age of a parent at a birth.

- If the interior equilibrium moves, changes stability, or appears or disappears as E_p changes,
  delay changes the conditions for coexistence.
- If the equilibria stay put, delay can only change how fast the population gets there.

Stage 4 feeds nothing back, so the total share speaking A at an equilibrium also moves when stage 4
simply gets shorter. The parents' proportion p_3 is the cleaner measure of the condition.

Figure 1 (figures/delay_bifurcation.pdf), baseline parameters, against E_p:
  - the parents' proportion p_3 and the total share speaking A at the interior equilibrium
  - the starting share A needs in order to win, when every stage starts with the same proportion
    (found by simulation)
Figure 2 (figures/delay_status_control.pdf): p_3 at the interior equilibrium with equal status in every
stage (the control), then with one status at a time favouring A.

Usage: python scripts/delay_analysis.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

from langcomp.model import rhs, stages
from langcomp.analysis import simulate

FIGURES = Path(__file__).resolve().parents[1] / "figures"

# baseline parameters (the README example)
c = [0.30, 0.15, 0.08, 0.03]
s = [0.5, 0.65, 0.5, 0.5]
a = 1.31
s_b, a_b = 0.5, 1.31

E_p0 = 26.8                          # E_p with no delay (UK 1970); stages() moves it by `delay`
delays = np.linspace(-4, 10, 29)     # E_p from 22.8 to 36.8
observed = {"UK 1970": 26.8, "UK 2023": 30.9}


def model(delay, c, s, a, s_b, a_b, E_i=12):
    """The right-hand side at a given delay as a function of x only, and the stage shares n."""
    n, g = stages(delay, E_i=E_i)
    n = np.array(n)
    f = lambda x: np.array(rhs(0, np.clip(x, 0, n), n, g, c, s, a, s_b, a_b))
    return f, n


def jacobian(f, x, n, h=1e-7):
    """Numerical Jacobian. Differences point into the state space where x sits on its edge."""
    J = np.empty((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = h * n[j]
        if x[j] - e[j] < 0:                      # on x_j = 0: forward difference
            J[:, j] = (f(x + e) - f(x)) / e[j]
        elif x[j] + e[j] > n[j]:                 # on x_j = n_j: backward difference
            J[:, j] = (f(x) - f(x - e)) / e[j]
        else:
            J[:, j] = (f(x + e) - f(x - e)) / (2 * e[j])
    return J


def classify(J):
    """'stable', 'saddle' (exactly one growing direction) or 'unstable'."""
    growing = (np.linalg.eigvals(J).real > 0).sum()
    return "stable" if growing == 0 else "saddle" if growing == 1 else "unstable"


def equilibria(delay, c=c, s=s, a=a, s_b=s_b, a_b=a_b, E_i=12):
    """Every equilibrium at this delay, as a list of dicts with the state x, the stage
    proportions p, the total share speaking A and the type.

    All B (x = 0) and all A (x = n) always exist. Interior equilibria are found by starting
    fsolve from 19 states with the same proportion u in every stage.
    """
    f, n = model(delay, c, s, a, s_b, a_b, E_i)
    found = []
    for x in (np.zeros(4), n.copy()):
        found.append(dict(x=x, p=x / n, X=x.sum(), kind=classify(jacobian(f, x, n))))
    interior = []
    for u in np.linspace(0.05, 0.95, 19):
        x, info, ok, _ = fsolve(f, u * n, full_output=True, xtol=1e-12)
        p = x / n
        if ok != 1 or np.abs(f(x)).max() > 1e-10 or p.min() < 1e-6 or p.max() > 1 - 1e-6:
            continue
        if all(abs(x.sum() - e["X"]) > 1e-6 for e in interior):
            interior.append(dict(x=x, p=p, X=x.sum(), kind=classify(jacobian(f, x, n))))
    return found + sorted(interior, key=lambda e: e["X"])


def threshold(delay, years=400, tol=1e-3, **params):
    """Smallest starting proportion (the same in every stage) from which A takes over."""
    p = dict(c=c, s=s, a=a, s_b=s_b, a_b=a_b, E_i=12) | params
    n, g = stages(delay, E_i=p["E_i"])
    ends_A = lambda u: simulate([u * v for v in n], n, g, p["c"], p["s"], p["a"], p["s_b"], p["a_b"],
                                years=years, points=2)[1][:, -1].sum() > 0.5
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ends_A(mid) else (mid, hi)
    return hi


def interior_branch(**params):
    """(E_p, equilibrium) for every interior equilibrium at every delay."""
    return [(E_p0 + d, e) for d in delays for e in equilibria(d, **params) if 0 < e["X"] < 1]


def plot_branch(ax, branch, key, color, label):
    for kind, style in (("stable", "-"), ("saddle", "--"), ("unstable", ":")):
        pts = np.array([(E, e[key]) for E, e in branch if e["kind"] == kind])
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 1], style, color=color, lw=2, label=f"{label} ({kind})")


def finish(ax, ylabel, title):
    for name, E in observed.items():
        ax.axvline(E, color="grey", lw=0.8, ls=":")
        ax.text(E, 1.02, name, ha="center", va="bottom", fontsize="small", color="grey")
    ax.set(xlabel="$E_p$: mean age of a parent at a birth (yr)", ylabel=ylabel, title=title,
           ylim=(-0.05, 1.08), xlim=(E_p0 + delays[0], E_p0 + delays[-1]))
    ax.legend(fontsize="small")
    ax.grid(alpha=0.3)


if __name__ == "__main__":
    # ---------- Figure 1: baseline ----------
    print("Baseline equilibria")
    print(f"{'delay':>6} {'E_p':>6}  all B    all A    interior: p by stage, total, type")
    for d in delays[::4]:
        eqs = equilibria(d)
        inner = "; ".join(f"p = {np.round(e['p'], 4)}, total {e['X']:.4f}, {e['kind']}" for e in eqs[2:])
        print(f"{d:6.1f} {E_p0 + d:6.1f}  {eqs[0]['kind']:7s}  {eqs[1]['kind']:7s}  {inner or 'none'}")

    thr_delays = delays[::4]
    thr = [threshold(d) for d in thr_delays]
    print("\nStarting proportion A needs in order to win (same in every stage)")
    for d, u in zip(thr_delays, thr):
        print(f"  delay {d:5.1f}  E_p {E_p0 + d:5.1f}:  {u:.3f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    branch = interior_branch()
    plot_branch(ax, branch, "X", "k", "total share speaking A")
    for E, e in branch:
        e["p3"] = e["p"][2]
    plot_branch(ax, branch, "p3", "tab:purple", "parents' proportion $p_3$")
    ax.plot(E_p0 + thr_delays, thr, "o-", color="tab:green", label="starting share A needs to win")
    ax.axhline(0, color="k", lw=2.5)
    ax.axhline(1, color="k", lw=2.5)
    finish(ax, "share speaking A", f"Interior equilibrium; all A and all B are {equilibria(0)[0]['kind']}")
    fig.tight_layout()
    fig.savefig(FIGURES / "delay_bifurcation.pdf")

    # ---------- Figure 2: control, then one status at a time ----------
    cases = {
        "equal status": dict(s=[0.5] * 4, s_b=0.5),
        "$s_1$ = 0.65": dict(s=[0.65, 0.5, 0.5, 0.5], s_b=0.5),
        "$s_2$ = 0.65": dict(s=[0.5, 0.65, 0.5, 0.5], s_b=0.5),
        "$s_3$ = 0.65": dict(s=[0.5, 0.5, 0.65, 0.5], s_b=0.5),
        "$s_b$ = 0.55": dict(s=[0.5] * 4, s_b=0.55),
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    print("\nControl: parents' proportion p_3 at the interior equilibrium, smallest and largest delay")
    for (name, params), color in zip(cases.items(), plt.cm.tab10.colors):
        branch = interior_branch(**params)
        for E, e in branch:
            e["p3"] = e["p"][2]
        plot_branch(ax, branch, "p3", color, name)
        if branch:
            (E0, e0), (E1, e1) = branch[0], branch[-1]
            print(f"  {name:14s} E_p {E0:.1f}: {e0['p3']:.4f} ({e0['kind']})   "
                  f"E_p {E1:.1f}: {e1['p3']:.4f} ({e1['kind']})")
        else:
            print(f"  {name:14s} no interior equilibrium")
    finish(ax, "parents' proportion $p_3$ at the interior equilibrium",
           f"One status at a time (a = {a}, $a_b$ = {a_b})")
    fig.tight_layout()
    fig.savefig(FIGURES / "delay_status_control.pdf")
    plt.show()
