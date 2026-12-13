"""Reusable functions to solve, check and plot the model in model.py.

x[i] is the share of the total population that is in stage i and speaks A.
n[i] is the share of the total population in stage i, so n[i] - x[i] speaks B.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from .model import rhs


def simulate(x0, n, gammas, c, s, a, s_b=0.5, a_b=1.0, years=100, points=1001):
    """Solve the model from x0. Returns (t, x), where x has shape (4, points).

    s_b and a_b are the birth parameters. The defaults make newborns take the language of a
    randomly chosen parent.
    """

    def clipped_rhs(t, x):
        # Rounding can push x[i] just past 0 or n[i], where a non-integer
        # power of a negative number gives NaN.
        return rhs(t, np.clip(x, 0, n), n, gammas, c, s, a, s_b, a_b)

    sol = solve_ivp(clipped_rhs, (0, years), x0,
                    t_eval=np.linspace(0, years, points), rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")
    return sol.t, sol.y


def max_drift(x):
    """Largest change from the starting value, for each stage."""
    return np.abs(x - x[:, [0]]).max(axis=1)


def plot_proportions(t, x, n, save=None):
    """A and B speakers by stage, and in the whole population."""
    fig, (by_stage, total) = plt.subplots(1, 2, figsize=(12, 4.5))

    for i in range(len(n)):
        line, = by_stage.plot(t, x[i], label=f"stage {i+1}, A")
        by_stage.plot(t, n[i] - x[i], "--", color=line.get_color(),
                      label=f"stage {i+1}, B")
    by_stage.set(title="By life stage", ylim=(-0.02, 1.15 * max(n)))

    share_A = x.sum(axis=0)
    total.plot(t, share_A, label="A")
    total.plot(t, 1 - share_A, "--", label="B")
    total.set(title="Whole population", ylim=(-0.05, 1.05))

    for ax in (by_stage, total):
        ax.set(xlabel="Time (yr)", ylabel="Share of total population")
        ax.grid(alpha=0.3)
    by_stage.legend(ncol=2, fontsize="small")
    total.legend()
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def compare_runs(runs, save=None):
    """Overlay the total share speaking A. runs maps a label to (t, x)."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, (t, x) in runs.items():
        ax.plot(t, x.sum(axis=0), label=label)
    ax.set(xlabel="Time (yr)", ylabel="Share of population speaking A",
           ylim=(-0.05, 1.05))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig
