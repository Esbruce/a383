"""Solve the four-stage model once and plot the proportions speaking A and B.

Prints the largest change in each stage over 100 years. With no switching (c = 0) and every
stage speaking A, nothing should change.

Usage: python scripts/run_example.py
"""
import matplotlib.pyplot as plt

from langcomp.model import stages
from langcomp.analysis import simulate, max_drift, plot_proportions

if __name__ == "__main__":

    # Stage boundaries for delay = 0: E_i = 12 (end infancy), E_w = 19.4 (end pre-parental),
    # E_p = 26.8 (end parental = mean age of a parent at a birth, UK 1970), L = 80.
    # delay = 4.1 moves E_w and E_p to 23.5 and 30.9 (UK 2023).
    delay = 0.0
    n, gammas = stages(delay)

    # Abrams-Strogatz parameters for switching
    c = [0, 0, 0, 0] # plasticity, stages 1-4
    s = [0.5, 0.65, 0.5, 0.5] # status of A (s = 0.5, delta = 0.15 in stage 2)
    a = 1.31

    # Abrams-Strogatz parameters for birth
    s_b = 0.5 # status of A at birth
    a_b = a # volatility at birth


    # Initial conditions
    x0 = n # initially, all individuals are in the A state

    t, x = simulate(x0, n, gammas, c, s, a, s_b, a_b, years=100)
    print("largest change in each stage:", max_drift(x))
    plot_proportions(t, x, n)
    plt.show()
