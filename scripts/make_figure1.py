"""Figure 1 for the paper (paper/figure1.pdf) and the numbers quoted in the text.

a  UK cohort fertility (Human Fertility Database): completed fertility by age 40 and mean age at birth.
b  a > 1: the starting share A needs in order to win, and the parents' proportion at the tipping
   point, against E_p. Equal status in every stage is the control.
c  a < 1: the stable mix, against E_p.
d  Change in the starting share A needs between E_p = 26.8 (UK 1970) and 30.9 (UK 2023), for
   other parameter values.

Usage: python scripts/make_figure1.py [path to GBR_NP.zip]

The Human Fertility Database file defaults to data/raw/GBR_NP.zip (see data/README.md).
"""
import sys
from pathlib import Path
import io
import zipfile
import numpy as np
import matplotlib.pyplot as plt

import delay_analysis as da
from langcomp.model import stages
from langcomp.analysis import simulate

ROOT = Path(__file__).resolve().parents[1]

HFD_ZIP = (sys.argv[1] if len(sys.argv) > 1 else
           ROOT / "data" / "raw" / "GBR_NP.zip")
E_p0 = da.E_p0
base = dict(c=da.c, s=da.s, a=1.31, s_b=0.5, a_b=1.31, E_i=12)


def hfd(name):
    """Read one HFD text file from the zip into a dict of columns ('.' means missing)."""
    text = zipfile.ZipFile(HFD_ZIP).read(name).decode()
    rows = [line.split() for line in text.splitlines()[2:] if line.strip()]
    head, body = rows[0], rows[1:]
    return {h: np.array([np.nan if r[i] == "." else float(r[i]) for r in body]) for i, h in enumerate(head)}


def time_to(u0, delay, level, up, years=1500, **params):
    """Years until the total share speaking A first passes `level`, from u0 in every stage."""
    p = base | params
    n, g = stages(delay, E_i=p["E_i"])
    t, x = simulate([u0 * v for v in n], n, g, p["c"], p["s"], p["a"], p["s_b"], p["a_b"],
                    years=years, points=15001)
    X = x.sum(axis=0)
    hit = np.where(X > level)[0] if up else np.where(X < level)[0]
    return t[hit[0]] if len(hit) else np.nan


def interior(delay, **params):
    return [e for e in da.equilibria(delay, **(base | params)) if 0 < e["X"] < 1][0]


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.linewidth": 0.6,
                         "lines.linewidth": 1.2, "legend.frameon": False})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
    delays = np.arange(-4, 10.01, 1.0)
    E = E_p0 + delays
    years_mark = {"1970": 26.8, "2023": 30.9}

    # a: data
    ax = axs[0, 0]
    cc, mab = hfd("GBR_NPccfrVH.txt"), hfd("GBR_NPmabVH.txt")
    at40 = cc["Age"] == 40
    coh, ccfr = cc["Cohort"][at40], cc["CCFR"][at40]
    ok = ~np.isnan(ccfr)
    ax.plot(coh[ok], ccfr[ok], "o-", ms=2.5, color="k", label="completed fertility by age 40")
    ax.set(xlabel="mother's year of birth", ylabel="children per woman", ylim=(1.0, 2.2))
    ax2 = ax.twinx()
    ok = ~np.isnan(mab["CMAB40"])
    ax2.plot(mab["Cohort"][ok], mab["CMAB40"][ok], "s-", ms=2.5, color="tab:orange",
             label="mean age at birth (by 40)")
    ax2.set_ylabel("mean age at birth (yr)", color="tab:orange")
    ax2.set_ylim(26, 30)
    ax2.tick_params(axis="y", colors="tab:orange")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left")
    print(f"HFD: cohorts {coh[0]:.0f}-{coh[~np.isnan(ccfr)][-1]:.0f}, completed fertility by 40 "
          f"{np.nanmin(ccfr):.2f}-{np.nanmax(ccfr):.2f}; mean age at birth by 40 "
          f"{mab['CMAB40'][ok][0]:.2f} -> {mab['CMAB40'][ok].max():.2f}")

    # b: a > 1, tipping point
    ax = axs[0, 1]
    p3 = [interior(d)["p"][2] for d in delays]
    thr_d = delays[::2]
    thr = [da.threshold(d, **base) for d in thr_d]
    ax.fill_between(E_p0 + thr_d, thr, 1, color="tab:blue", alpha=0.10)
    ax.fill_between(E_p0 + thr_d, 0, thr, color="tab:red", alpha=0.10)
    ax.plot(E_p0 + thr_d, thr, "o-", ms=2.5, color="tab:green", label="starting share A needs")
    ax.plot(E, p3, "--", color="tab:purple", label="parents' share at tipping point")
    ax.plot(E, 0.5 + 0 * E, ":", color="grey", label="control: equal status")
    ax.text(35.5, 0.75, "A wins", ha="right", color="tab:blue")
    ax.text(35.5, 0.12, "B wins", ha="right", color="tab:red")
    ax.set(ylabel="share speaking A", ylim=(0, 1))
    print("a = 1.31: starting share A needs:", {f"{E_p0 + d:.1f}": round(u, 3) for d, u in zip(thr_d, thr)})
    for k, Ev in years_mark.items():
        d = Ev - E_p0
        print(f"  E_p {Ev} ({k}): starting share {da.threshold(d, **base):.3f}, parents' share at tipping "
              f"point {interior(d)['p'][2]:.3f}, years to fall from 0.30 to 0.05 {time_to(0.30, d, 0.05, False):.1f}, "
              f"years to rise from 0.60 to 0.95 {time_to(0.60, d, 0.95, True):.1f}")

    # c: a < 1, stable mix
    ax = axs[1, 0]
    low = dict(a=0.7, a_b=0.7)
    mix = [interior(d, **low) for d in delays]
    assert all(e["kind"] == "stable" for e in mix)
    ax.plot(E, [e["X"] for e in mix], "-", color="tab:blue", label="whole population")
    ax.plot(E, [e["p"][2] for e in mix], "--", color="tab:purple", label="parents")
    ax.plot(E, 0.5 + 0 * E, ":", color="grey", label="control: equal status")
    ax.set(xlabel="$E_p$, mean age of a parent at a birth (yr)", ylabel="share speaking A (stable mix)",
           ylim=(0.4, 0.8))
    for k, Ev in years_mark.items():
        e = interior(Ev - E_p0, **low)
        print(f"a = 0.7: E_p {Ev} ({k}): stable mix {e['X']:.3f}, parents {e['p'][2]:.3f}")

    for ax in (axs[0, 1], axs[1, 0]):
        for k, Ev in years_mark.items():
            ax.axvline(Ev, color="grey", lw=0.6, ls="-", alpha=0.6)
            ax.text(Ev, ax.get_ylim()[1], f"UK {k}", ha="center", va="bottom", fontsize=6, color="grey")
        ax.set_xlim(E[0], E[-1])
        ax.legend(loc="lower left" if ax is axs[0, 1] else "upper left")
    axs[0, 1].set_xlabel("$E_p$, mean age of a parent at a birth (yr)")

    # d: sensitivity
    ax = axs[1, 1]
    cases = {"baseline": {}, "$a$ = 1.06": dict(a=1.06), "$a$ = 1.56": dict(a=1.56),
             "$c$ × 0.5": dict(c=[v * 0.5 for v in da.c]), "$c$ × 2": dict(c=[v * 2 for v in da.c]),
             "$a_b$ = 1": dict(a_b=1.0), "$E_i$ = 16": dict(E_i=16), "$s_2$ = 0.55": dict(s=[0.5, 0.55, 0.5, 0.5]),
             "$s_1$ = 0.65 only": dict(s=[0.65, 0.5, 0.5, 0.5]), "$s_3$ = 0.65 only": dict(s=[0.5, 0.5, 0.65, 0.5])}
    change = []
    for name, ch in cases.items():
        p = base | ch
        change.append(da.threshold(30.9 - E_p0, years=1000, **p) - da.threshold(0, years=1000, **p))
        print(f"  sensitivity {name:18s} change in starting share A needs, 1970 -> 2023: {change[-1]:+.3f}")
    y = np.arange(len(cases))[::-1]
    ax.barh(y, change, color=["tab:green" if v < 0 else "tab:red" for v in change], height=0.6)
    ax.set_yticks(y, list(cases))
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("change in starting share A needs, $E_p$ 26.8 → 30.9")

    for ax, lab in zip(axs.flat, "abcd"):
        ax.text(-0.02, 1.04, lab, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right")
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "figure1.pdf")
