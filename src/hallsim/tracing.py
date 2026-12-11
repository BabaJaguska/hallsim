"""Whether a value is concrete, for code that needs a Python number from it.

``bool(x)``, ``float(x)`` and ``np.asarray(x)`` all raise when ``x`` is a JAX
tracer, and a function that does one of them works perfectly until the day
someone calls it inside ``jit`` / ``grad`` / ``vmap``. Anything reachable from
a traced run has to decide, explicitly, which it is:

- a **diagnostic** — a warning, a report, a screen — degrades: it has nothing
  concrete to inspect, so it stays quiet rather than raising inside someone's
  loss function.
- a **computation** whose result the caller depends on raises, naming what to
  resolve eagerly first. Silently returning something else is how a run
  produces a plausible wrong number.

Never let a diagnostic raise, and never let a computation guess.
"""

from __future__ import annotations

import contextlib
import threading

import jax
from equinox import _errors as _eqx_errors


def is_traced(*values: object) -> bool:
    """True if any value is a JAX tracer, i.e. has no concrete value here."""
    return any(isinstance(v, jax.core.Tracer) for v in values)


_checks_lock = threading.Lock()
_checks_depth = 0
_checks_prior = "raise"


@contextlib.contextmanager
def checks_as_nan():
    """Trace the enclosed code with equinox's runtime checks returning NaN
    where they would raise.

    A check that raises from compiled code is a host callback, and XLA's
    persistent cache stores no program that holds one. Diffrax checks its
    arguments this way whenever they are traced, so a solve traced outside
    this context is compiled again by every process. Inside it a check that
    fires turns the value it guards to NaN, which the caller reads as data.
    """
    global _checks_depth, _checks_prior
    with _checks_lock:
        if _checks_depth == 0:
            _checks_prior = _eqx_errors.EQX_ON_ERROR
            _eqx_errors.EQX_ON_ERROR = "nan"
        _checks_depth += 1
    try:
        yield
    finally:
        with _checks_lock:
            _checks_depth -= 1
            if _checks_depth == 0:
                _eqx_errors.EQX_ON_ERROR = _checks_prior
