"""Solve the continuous-age model (langcomp.age_model) for UK parenthood in 1970 and 2023.

Prints the parental window, the mean and SD of the parent's age at a birth, and the share speaking
A after 300 years, then plots the 2023 run.

Usage: python scripts/run_age_model.py
"""
import numpy as np
import matplotlib.pyplot as plt

from langcomp.age_model import stage_edges, simulate_age, parent_age_at_birth
from langcomp.analysis import plot_proportions

if __name__ == "__main__":
    W = 19.6                       # parental window width: sqrt(12) x SD of age at childbearing (UK, UN WPP)
    c = [0.30, 0.15, 0.08, 0.03]
    s = [0.5, 0.65, 0.5, 0.5]
    a = 1.31

    for M in (26.8, 30.9):         # UK mean age at childbearing, 1970 and 2023
        edges = stage_edges(M, W)
        mean, sd = parent_age_at_birth(edges)
        t, x, ages, u = simulate_age(0.5, edges, c, s, a, years=300)
        print(f"M = {M}: parental window {edges[2]:.1f} to {edges[3]:.1f}, parent's age at birth "
              f"mean {mean:.1f} SD {sd:.1f}; share speaking A after 300 yr = {x[:, -1].sum():.3f}")

    plot_proportions(t, x, np.diff(edges) / edges[-1])
    plt.show()
