# Age-structured language competition

Two languages, A and B, in a population split into four life stages. People age from one stage to the
next, and within each stage they switch language following their own Abrams-Strogatz law. Newborns
enter the first stage, and the language they start with follows an Abrams-Strogatz law in the parents'
proportion.

**Research question.** Can delayed parenthood, with lifetime fertility held constant, change the
conditions for two languages to coexist, or does it only change how fast one of them declines?

**Authors.** Nathan Fairclough and Edward Schuster Bruce.

Course project for AMATH 383 (University of Washington). The paper is `paper/writeup.pdf`. To cite
this work, see `CITATION.cff`.

## Repository layout

```
.
├── README.md              this file: the model, the code and how to reproduce the results
├── pyproject.toml         makes src/langcomp installable
├── requirements.txt       pinned versions used for the results
├── CITATION.cff           how to cite this work
├── src/langcomp/          the model as a package
│   ├── model.py           equations: stage sizes, birth law, right-hand side of the ODE
│   ├── analysis.py        solve, check and plot the model
│   └── age_model.py       the same model with continuous age (fixed age windows)
├── scripts/               scripts that print results and make figures
│   ├── run_example.py     one run of the four-stage model
│   ├── run_age_model.py   one run of the continuous-age model, UK 1970 against 2023
│   ├── delay_analysis.py  equilibria and tipping points against the delay
│   └── make_figure1.py    Figure 1 of the paper and every number quoted in it
├── notebooks/ode.ipynb    earlier version of the model: bifurcations in a and A_f
├── figures/               figures made by the scripts and the notebook
├── paper/                 writeup.tex, figure1.pdf and the compiled writeup.pdf
└── data/                  instructions for getting the raw data (data/raw/ is not committed)
```

## Setup

Python 3.11 or later. From the repository root (PowerShell):

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

The second step installs the versions used for the results. The third installs `src/langcomp` so the
scripts can `import langcomp` from any folder.

## Reproducing the results

Run each script from the repository root, for example `.venv\Scripts\python.exe scripts\delay_analysis.py`.
The scripts write to `figures/` and `paper/` whatever folder they are run from.

| Output | Made by | Notes |
|---|---|---|
| `paper/figure1.pdf` and the numbers in the paper | `scripts/make_figure1.py` | needs `data/raw/GBR_NP.zip` (see `data/README.md`); takes a few minutes |
| `figures/delay_bifurcation.pdf` | `scripts/delay_analysis.py` | also prints the equilibria and tipping points |
| `figures/delay_status_control.pdf` | `scripts/delay_analysis.py` | |
| `figures/bifurcation_a.pdf`, `figures/bifurcation_Af.pdf` | `notebooks/ode.ipynb` | earlier version of the model, in which switching follows the whole population and `A_f` is the age parenthood starts; run from `notebooks/` |
| `paper/writeup.pdf` | `pdflatex writeup.tex` | run inside `paper/` after `make_figure1.py` |

## Model

### Notation

| Symbol | Meaning |
|---|---|
| `i = 1..4` | life stage: infancy, pre-parental, parental, post-parental |
| `E_i, E_w, E_p, L` | ages at which stages 1, 2, 3 and 4 end (`L` = life expectancy) |
| `delta` | delay in parenthood (years), added to both `E_w` and `E_p` |
| `D_i` | length of stage `i`: `D_1 = E_i`, `D_2 = E_w - E_i`, `D_3 = E_p - E_w`, `D_4 = L - E_p` |
| `n_i = D_i / L` | share of the total population in stage `i` |
| `x_i` | share of the total population in stage `i` and speaking A (the ODE state) |
| `y_i = n_i - x_i` | share of the total population in stage `i` and speaking B |
| `p_i = x_i / n_i` | proportion of stage `i` speaking A |
| `gamma_i = 1 / D_i` | ageing rate out of stage `i` |
| `c_i` | plasticity of stage `i` |
| `s_i` | status of A in stage `i` (B has status `1 - s_i`) |
| `a` | volatility exponent for switching |
| `s_b`, `a_b` | status of A and volatility at birth |

In the code the stages are numbered 0 to 3.

### Stages and delayed parenthood

The stage boundaries are

```
0,  E_i,  E_w + delta,  E_p + delta,  L
```

Delaying parenthood by `delta` years moves the start and the end of the parental stage together. Stage 3
keeps its length `D_3`, stage 2 gets `delta` longer and stage 4 gets `delta` shorter.

**Mean age of a parent at a birth.** People leave a stage at the constant rate `gamma_i`, so the time
spent in a stage is random (exponential), not a fixed age window. A person reaches stage 3 at age
`D_1 + D_2 = E_w` on average. The people who stay longest in stage 3 have the most children, so the
average birth happens `D_3` after entry, not `D_3 / 2`. The mean age of a parent at a birth is therefore

```
D_1 + D_2 + D_3 = E_p
```

whatever `E_w` is. A delay of `delta` raises it by exactly `delta`.

**Lifetime fertility.** Births are `gamma_3 n_3 = 1 / L` per year for any stage lengths, so every person
has the same number of children over a lifetime. A delay changes when children are born, not how many.

**Values from data.** `E_p` is the mean age at childbearing. For the UK (UN World Population Prospects)
it was 26.8 in 1970 and 30.9 in 2023. The defaults in `stages()` are `E_i = 12`, `E_w = 19.4`,
`E_p = 26.8`, `L = 80`, so `delta = 4.1` gives the 2023 value.

**Limitation.** The SD of the parent's age at a birth is `sqrt(D_1^2 + D_2^2 + D_3^2)`: 15.9 years with
the defaults and 18.2 with `delta = 4.1`, because the delay lengthens stage 2. The data give about 6. The
model gets the mean right but spreads births over too many ages.

### Switching within a stage

Switching is local: a person in stage `i` only responds to the proportions within stage `i`. The
switching rates per person are

```
P_i(B -> A) = c_i s_i       p_i^a
P_i(A -> B) = c_i (1 - s_i) (1 - p_i)^a
```

The net flow into A, counted in the same units as `x_i` (shares of the total population), is the
number of B speakers times their switching rate, minus the same for A speakers:

```
sigma_i = y_i P_i(B -> A) - x_i P_i(A -> B)
```

Substituting `y_i = n_i - x_i`, `p_i = x_i / n_i` and `1 - p_i = (n_i - x_i) / n_i`:

```
sigma_i = c_i / n_i^a * [ s_i x_i^a (n_i - x_i)  -  (1 - s_i) (n_i - x_i)^a x_i ]
```

#### Why the denominator is `n_i^a` and not `n_i^(a+1)`

The Abrams-Strogatz law for the proportion within one stage is

```
dp_i/dt = c_i [ s_i p_i^a (1 - p_i)  -  (1 - s_i) (1 - p_i)^a p_i ]
```

Written in terms of `x_i`, the right-hand side has `n_i^(a+1)` underneath. That is the rate of change
of `p_i`. The model's state is `x_i = n_i p_i`, so

```
dx_i/dt = n_i dp_i/dt
```

and one power of `n_i` cancels, leaving `n_i^a`. Using `n_i^(a+1)` makes each stage switch `1 / n_i`
times too fast. `rhs` in `src/langcomp/model.py` uses `n[i] ** a`.

### Births

Newborns arrive at `1 / L` per year. The share of them who speak A is an Abrams-Strogatz function of
the parents' proportion `p_3`:

```
T(p_3) = s_b p_3^a_b / ( s_b p_3^a_b + (1 - s_b) (1 - p_3)^a_b )
```

- `s_b > 0.5` favours A at birth and `s_b < 0.5` favours B.
- `a_b > 1` favours whichever language most parents speak. `a_b < 1` favours the minority.
- `T(0) = 0` and `T(1) = 1`: if every parent speaks one language, so do all the children.
- With `s_b = 0.5` and `a_b = 1`, `T(p_3) = p_3`: each child takes the language of a randomly chosen
  parent. This was the birth term before.

### Full system

Ageing moves people, with their language, to the next stage. Births enter stage 1.

```
dx_1/dt = (1 / L) T(p_3)  - gamma_1 x_1 + sigma_1
dx_2/dt = gamma_1 x_1     - gamma_2 x_2 + sigma_2
dx_3/dt = gamma_2 x_2     - gamma_3 x_3 + sigma_3
dx_4/dt = gamma_3 x_3     - gamma_4 x_4 + sigma_4
```

with `1 / L = gamma_3 n_3` and `p_3 = x_3 / n_3`. Nothing depends on `x_4`, so stage 4 affects the
total share speaking A but not whether the languages coexist.

### When the groups stay constant

`gamma_i n_i = (1 / D_i) (D_i / L) = 1 / L` is the same for every stage, so ageing alone leaves a state
unchanged when every stage has the same proportion `u` speaking A (`x_i = u n_i`). Such a state is
constant when, in addition:

- there is no switching (`c_i = 0`), and births reproduce the parents' mix, `T(u) = u`. That holds for
  `u = 0` and `u = 1` always. When `a_b = 1` it holds for every `u` if `s_b = 0.5` and for no other `u`
  otherwise. When `a_b != 1` it holds for exactly one other `u`, the solution of
  `(u / (1 - u))^(a_b - 1) = (1 - s_b) / s_b` (`u = 0.5` when `s_b = 0.5`);
- or everyone speaks one language (`u = 0` or `u = 1`): then `sigma_i = 0` for any `c_i` and `T(u) = u`.

To see the groups change, use `c_i > 0` or a birth law with `T(u) != u`, and a start with `0 < u < 1`.

## Code

`src/langcomp/model.py` holds the equations:

| Function | What it does |
|---|---|
| `stages(delay=0, E_i=12, E_w=19.4, E_p=26.8, L=80)` | stage shares `n` and ageing rates `gammas`, with `E_w` and `E_p` moved by `delay` |
| `birth_share(p, s_b, a_b)` | `T(p)`, the share of newborns speaking A |
| `rhs(t, x, n, g, c, s, a, s_b, a_b)` | right-hand side of the ODE |

`scripts/run_example.py` solves it once, prints the largest change in each stage over 100 years and plots
the proportions.

`src/langcomp/analysis.py` holds the reusable functions:

| Function | What it does |
|---|---|
| `simulate(x0, n, gammas, c, s, a, s_b=0.5, a_b=1, years, points)` | solves the model, returns `(t, x)` |
| `max_drift(x)` | largest change from the start, for each stage |
| `plot_proportions(t, x, n, save=None)` | A and B by stage and in the whole population |
| `compare_runs(runs, save=None)` | total share speaking A for several labelled runs |

For example, to compare parenthood in 1970 and 2023:

```python
import matplotlib.pyplot as plt
from langcomp.model import stages
from langcomp.analysis import simulate, compare_runs

c = [0.30, 0.15, 0.08, 0.03]
s = [0.5, 0.65, 0.5, 0.5]
u = 0.42                                  # starting proportion speaking A, the same in every stage

runs = {}
for delay in (0, 4.1):
    n, gammas = stages(delay)
    runs[f"delay = {delay}"] = simulate([u*ni for ni in n], n, gammas, c, s, a=1.31,
                                        s_b=0.5, a_b=1.31, years=300)
compare_runs(runs)
plt.show()
```

With these values A wins if it starts above `u = 0.433` with `delay = 0`, and above `u = 0.402` with
`delay = 4.1`. Delaying parenthood lowers the share A needs in order to win, so `u = 0.42` ends with
everyone speaking B without the delay and everyone speaking A with it.

### Continuous age (`src/langcomp/age_model.py`)

The same model with fixed age windows instead of exponential stage durations: age is a continuous
variable, and the parent's age at a birth is uniform on the parental window. It is solved along
characteristics. `scripts/run_age_model.py` compares UK parenthood in 1970 and 2023.

| Function | What it does |
|---|---|
| `stage_edges(M, W, E_i=12, L=80)` | stage boundaries for a parental window of width `W` centred on `M` |
| `simulate_age(u0, edges, c, s, a, years, h, points)` | solves the model, returns `(t, x, ages, u)` with `x` as in `simulate` |
| `parent_age_at_birth(edges, h)` | mean and SD of the parent's age at a birth, measured with the solver |

### Delay analysis (`scripts/delay_analysis.py`)

For delays from -4 to 10 years (`E_p` from 22.8 to 36.8) it finds every equilibrium and classifies it from
the eigenvalues of the Jacobian (stable, saddle or unstable). It prints them, and saves:

- `figures/delay_bifurcation.pdf`: for the baseline parameters, the parents' proportion `p_3` and the total share
  speaking A at the interior equilibrium, and the starting share A needs in order to win (every stage starting
  with the same proportion, found by simulation), against `E_p`.
- `figures/delay_status_control.pdf`: `p_3` at the interior equilibrium with equal status in every stage (the
  control), then with one status at a time favouring A.

Stage 4 feeds nothing back, so the total share also moves when stage 4 merely gets shorter. `p_3` is the
cleaner measure of the condition for coexistence.

At an equilibrium, stage `i` satisfies

```
p_{i-1} - p_i + c_i D_i f_i(p_i) = 0,    f_i(p) = s_i p^a (1 - p) - (1 - s_i) (1 - p)^a p
```

where `p_0` means `T(p_3)`. Of `D_1`, `D_2` and `D_3`, a delay changes only `D_2`, so it moves the
equilibrium unless stage 2's switching is zero there (`f_2(p_2) = 0`). In the control, equal status in every
stage, the equilibrium is `p = 0.5` in every stage, `f_2 = 0`, and the delay changes nothing.
With `n_i^(a+1)` in `sigma`, `D_i` would be replaced by `L` and the equilibrium would not depend on the
delay at all.

`simulate` keeps `x_i` between 0 and `n_i` when it evaluates the equations. Without this, rounding can
push `x_i` just past `n_i`, where a non-integer power of a negative number gives NaN.

### Paper (`paper/`)

`scripts/make_figure1.py` makes `paper/figure1.pdf` (UK cohort fertility, the tipping point and the stable mix
against `E_p`, and the sensitivity of the delay effect) and prints every number quoted in the text. It reads
the Human Fertility Database file `data/raw/GBR_NP.zip`; pass another path as its argument if the file is
elsewhere. `paper/writeup.tex` is the two-page brief communication. Build it from inside `paper/` with
`pdflatex writeup.tex`.
