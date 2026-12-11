"""The coupling arithmetic, engine-neutral: plain functions of numbers."""


def hill(x, K, n):
    x = max(float(x), 0.0)
    xn = x**n
    den = K**n + xn
    return xn / den if den > 0.0 else 0.0


def hill_value(x, basal, hi, K, n):
    return basal + (hi - basal) * hill(x, K, n)


def on_window(t, t_start, t_end, eps=1e-9):
    """1 on [t_start, t_end), tolerant of clock round-off at the edges."""
    return 1.0 if (t >= t_start - eps and t < t_end - eps) else 0.0


def step_level(t, t_step, before, after, eps=1e-9):
    return after if t >= t_step - eps else before
