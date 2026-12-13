"""Equations of the four-stage model: stage sizes, the birth law and the right-hand side of the ODE."""


def stages(delay=0.0, E_i=12, E_w=19.4, E_p=26.8, L=80):
    """Stage shares n and ageing rates g, with parenthood delayed by `delay` years.

    E_w and E_p both move by `delay`, so the parental stage keeps its length. In this model the
    mean age of a parent at a birth is E_p, so it rises by exactly `delay`. Births stay at 1 / L
    per year, so lifetime fertility does not change.
    """
    A = [0, E_i, E_w + delay, E_p + delay, L]
    durations = [A[i+1] - A[i] for i in range(4)]
    if min(durations) <= 0:
        raise ValueError(f"stage boundaries must increase, got {A}")
    n = [D / L for D in durations]
    g = [1 / D for D in durations]
    return n, g


def birth_share(p, s_b, a_b):
    """Share of newborns who speak A when a share p of parents speaks A (Abrams-Strogatz form).

    s_b is the status of A at birth and a_b the volatility. With s_b = 0.5 and a_b = 1 this is p:
    children take the language of a randomly chosen parent.
    """
    A_weight = s_b * p ** a_b
    B_weight = (1 - s_b) * (1 - p) ** a_b
    return A_weight / (A_weight + B_weight)


def rhs(t, state, n, g, c, s, a, s_b, a_b):
    x = state

    sigma = [ (c[i] / ( n[i] ** a ) ) * ( (x[i] ** a) * (n[i] - x[i]) * s[i] - ( (n[i] - x[i]) ** a) * x[i] * (1 - s[i])) for i in range(4)]

    births = g[2] * n[2] # = 1 / L newborns per year, whatever the stage lengths
    births_A = births * birth_share(x[2] / n[2], s_b, a_b)

    dx0dt = births_A - g[0]*x[0] + sigma[0]
    dx1dt = g[0]*x[0] - g[1]*x[1] + sigma[1]
    dx2dt = g[1]*x[1] - g[2]*x[2] + sigma[2]
    dx3dt = g[2]*x[2] - g[3]*x[3] + sigma[3]

    return [dx0dt, dx1dt, dx2dt, dx3dt]
