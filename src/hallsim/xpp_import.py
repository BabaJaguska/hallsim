"""XPP auto-import — convert XPPAUT ``.ode`` files into Process instances.

XPP/XPPAUT (Ermentrout's phase-plane tool) stores an ODE system as a
plain-text ``.ode`` file: ``par`` for constants, ``init`` for initial
conditions, ``x'=...`` / ``dx/dt=...`` for the rate laws, plus fixed
formulas, ``aux`` outputs, and user-defined functions. A large share of
the dynamical-systems literature (relaxation oscillators, neural models,
the Gérard/Goldbeter IL-6/STAT3 SASP loop) ships in this format and never
in SBML.

This module parses the ``.ode`` directly and translates each right-hand
side into a JAX expression, then wraps the system as a :class:`Process`
whose state variables are EVOLVED ports and whose ``par`` constants are
the substitutable, calibratable :attr:`XPPProcess.parameters` surface —
the same shape :func:`hallsim.sbml_import.process_from_sbml` produces, so
imported XPP models compose, calibrate, and reconcile clocks exactly like
imported SBML models.

Example
-------
>>> proc = process_from_xpp("gerard2014_il6.ode")
>>> proc.ports_schema()        # one EVOLVED port per state variable
>>> proc.calibratable_params() # one entry per `par` constant

The XPP math dialect differs from Python in three ways, all handled by
:func:`_xpp_expr_to_python`: ``^`` is exponentiation, ``if(c)then(a)else(b)``
is the conditional, and identifiers are case-insensitive. A ``global``
line, XPP's event, becomes an EVENT process the Composite expands
(:func:`_translate_globals`). Features that have no differentiable
continuous-time meaning (``wiener`` noise, ``table``/``special`` lookups,
``0=`` algebraic constraints) are rejected with a clear message rather than
silently mistranslated.
"""

from __future__ import annotations

import logging
import keyword
import re
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import sympy

from hallsim.imported import ImportedODEProcess
from hallsim.process import Port, PortRole

log = logging.getLogger(__name__)


class XPPParseError(Exception):
    """Raised when a ``.ode`` file is malformed or structurally ambiguous."""


class UnsupportedXPPFeatureError(Exception):
    """Raised when a ``.ode`` file uses a construct with no continuous-time,
    differentiable translation (stochastic noise, table lookups,
    algebraic/DAE constraints, an event that halts the run)."""


# ---------------------------------------------------------------------------
# XPP math dialect → JAX
# ---------------------------------------------------------------------------


def _log(x, *value):
    """Natural log of one argument; ``log(base, x)`` with two, the form
    an SBML export writes for a logarithm with a stated base."""
    if not value:
        return jnp.log(x)
    return jnp.log(value[0]) / jnp.log(x)


# Built-in names an XPP expression may reference, mapped to their JAX
# equivalents. These shadow Python builtins (abs/min/max/pow) inside the
# eval namespace so traced arrays never hit a Python comparison. XPP's
# ``log`` is the natural logarithm (``log10`` is base 10); ``heav`` is the
# step function with heav(0)=1; ``max``/``min``/``mod`` are the two-argument
# elementwise forms.
_XPP_MATH: dict[str, Any] = {
    "sin": jnp.sin,
    "cos": jnp.cos,
    "tan": jnp.tan,
    "asin": jnp.arcsin,
    "acos": jnp.arccos,
    "atan": jnp.arctan,
    "atan2": jnp.arctan2,
    "sinh": jnp.sinh,
    "cosh": jnp.cosh,
    "tanh": jnp.tanh,
    "exp": jnp.exp,
    "log": _log,
    "ln": jnp.log,
    "log10": jnp.log10,
    "sqrt": jnp.sqrt,
    "abs": jnp.abs,
    "sign": jnp.sign,
    "floor": jnp.floor,
    "flr": jnp.floor,
    "ceil": jnp.ceil,
    "heav": lambda x: jnp.heaviside(x, 1.0),
    "mod": jnp.mod,
    "max": jnp.maximum,
    "min": jnp.minimum,
    "pow": jnp.power,
    "where": jnp.where,
    "logical_and": jnp.logical_and,
    "logical_or": jnp.logical_or,
    "pi": jnp.pi,
}


# --- expression tokenizer + precedence parser ------------------------------
#
# XPP's expression dialect is close to Python but differs in ways that plain
# textual substitution cannot fix: ``&`` / ``|`` are logical AND / OR (in
# Python they bind *tighter* than comparisons, so ``x>0 & y>0`` would mean
# ``x > (0 & y) > 0``), ``^`` is exponentiation, and identifiers are
# case-insensitive. Correctly rewriting those needs operand boundaries, i.e.
# a parse. This is a small precedence-climbing parser that emits an
# equivalent Python expression over the JAX ops in ``_XPP_MATH``; the emitted
# string is what the derivative eval's each step, so the RHS stays
# JIT-compilable and differentiable.

_TOKEN_RE = re.compile(
    r"""
      (?P<WS>\s+)
    | (?P<NUMBER>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
    | (?P<NAME>[A-Za-z_]\w*)
    | (?P<OP><=|>=|==|!=|<>|[-+*/^()<>,&|])
    """,
    re.VERBOSE,
)

# operator -> (binding precedence, associativity); higher binds tighter.
_BINPREC: dict[str, tuple[int, str]] = {
    "|": (1, "L"),
    "&": (2, "L"),
    "<": (3, "L"),
    ">": (3, "L"),
    "<=": (3, "L"),
    ">=": (3, "L"),
    "==": (3, "L"),
    "!=": (3, "L"),
    "<>": (3, "L"),
    "+": (4, "L"),
    "-": (4, "L"),
    "*": (5, "L"),
    "/": (5, "L"),
    "^": (7, "R"),
}
_UNARY_PREC = 6


def _tokenize(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in _TOKEN_RE.finditer(expr):
        if m.start() != pos:
            raise XPPParseError(
                f"unexpected character {expr[pos]!r} in {expr!r}"
            )
        pos = m.end()
        if m.lastgroup != "WS":
            tokens.append((m.lastgroup, m.group()))
    if pos != len(expr):
        raise XPPParseError(f"unexpected character {expr[pos]!r} in {expr!r}")
    return tokens


def _emit_bin(op: str, left: str, right: str) -> str:
    if op == "&":
        return f"logical_and({left}, {right})"
    if op == "|":
        return f"logical_or({left}, {right})"
    if op == "^":
        return f"({left} ** {right})"
    if op == "<>":
        op = "!="
    return f"({left} {op} {right})"


class _XPPExprParser:
    """Precedence-climbing parser: XPP expression tokens -> Python/JAX string."""

    def __init__(self, tokens: list[tuple[str, str]], src: str) -> None:
        self.toks = tokens
        self.src = src
        self.i = 0

    def _peek(self) -> tuple[str, str]:
        return self.toks[self.i] if self.i < len(self.toks) else ("EOF", "")

    def _next(self) -> tuple[str, str]:
        tok = self._peek()
        self.i += 1
        return tok

    def _expect_op(self, op: str) -> None:
        kind, val = self._next()
        if kind != "OP" or val != op:
            raise XPPParseError(
                f"expected {op!r} but found {val!r} in {self.src!r}"
            )

    def _expect_name(self, name: str) -> None:
        kind, val = self._next()
        if kind != "NAME" or val.lower() != name:
            raise XPPParseError(
                f"expected {name!r} but found {val!r} in {self.src!r}"
            )

    def parse(self) -> str:
        expr = self._parse_expr(0)
        if self.i != len(self.toks):
            raise XPPParseError(
                f"trailing tokens after {self.toks[self.i][1]!r} in {self.src!r}"
            )
        return expr

    def _parse_expr(self, min_prec: int) -> str:
        left = self._parse_unary()
        while True:
            kind, val = self._peek()
            if kind != "OP" or val not in _BINPREC:
                break
            prec, assoc = _BINPREC[val]
            if prec < min_prec:
                break
            self._next()
            next_min = prec + 1 if assoc == "L" else prec
            right = self._parse_expr(next_min)
            left = _emit_bin(val, left, right)
        return left

    def _parse_unary(self) -> str:
        kind, val = self._peek()
        if kind == "OP" and val in ("-", "+"):
            self._next()
            operand = self._parse_expr(_UNARY_PREC)
            return f"(-{operand})" if val == "-" else operand
        return self._parse_atom()

    def _parse_atom(self) -> str:
        kind, val = self._next()
        if kind == "NUMBER":
            return val
        if kind == "OP" and val == "(":
            inner = self._parse_expr(0)
            self._expect_op(")")
            return f"({inner})"
        if kind == "NAME":
            name = val.lower()
            if name == "if":
                return self._parse_if()
            if self._peek() == ("OP", "("):
                self._next()  # consume '('
                args: list[str] = []
                if self._peek() != ("OP", ")"):
                    args.append(self._parse_expr(0))
                    while self._peek() == ("OP", ","):
                        self._next()
                        args.append(self._parse_expr(0))
                self._expect_op(")")
                return f"{_py_name(name)}({', '.join(args)})"
            return _py_name(name)
        raise XPPParseError(f"unexpected token {val!r} in {self.src!r}")

    def _parse_if(self) -> str:
        """XPP ``if(c)then(a)else(b)`` -> ``where((c), (a), (b))``."""
        self._expect_op("(")
        cond = self._parse_expr(0)
        self._expect_op(")")
        self._expect_name("then")
        self._expect_op("(")
        then_e = self._parse_expr(0)
        self._expect_op(")")
        self._expect_name("else")
        self._expect_op("(")
        else_e = self._parse_expr(0)
        self._expect_op(")")
        return f"where(({cond}), ({then_e}), ({else_e}))"


def _py_name(name: str) -> str:
    """The identifier an XPP name is evaluated under: itself, unless the
    lower-cased name is a Python keyword, which takes a trailing underscore.
    ``Is``, the injected current in ModelDB's neuron files, lower-cases to
    ``is`` and otherwise leaves the derivative uncompilable. Public names —
    ports, ``parameters`` — keep the XPP spelling; only the generated source
    and its namespace see the suffix."""
    return name + "_" if keyword.iskeyword(name) else name


def _xpp_expr_to_python(expr: str) -> str:
    """Translate one XPP right-hand-side string into a Python/JAX expression.

    Handles XPP's case-insensitive identifiers, ``^`` exponentiation,
    logical ``&`` / ``|`` (mapped to ``logical_and`` / ``logical_or`` so
    Python's tighter bitwise precedence can't corrupt a comparison), and
    ``if()then()else()`` conditionals. The result is evaluated against
    :data:`_XPP_MATH` plus the current state/parameter values, so it is
    JIT-compilable and differentiable.
    """
    expr = expr.strip()
    if not expr:
        raise XPPParseError("empty expression")
    return _XPPExprParser(_tokenize(expr), expr).parse()


# ---------------------------------------------------------------------------
# .ode file parsing
# ---------------------------------------------------------------------------

# name = number, tolerating comma- or space-separated lists and surrounding
# whitespace (``par a=1, b=2`` and ``par a = 1 b = 2`` both parse).
_ASSIGN_NUM = re.compile(
    r"([A-Za-z_]\w*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)

# XPPAUT accepts abbreviated keywords, and published files use the whole
# range: `params` and `ini` were absent and cost two ModelDB imports.
_KEYWORDS_PARAM = {
    "p",
    "pa",
    "par",
    "para",
    "param",
    "params",
    "parameter",
    "parameters",
    "number",
    "num",
}
_KEYWORDS_INIT = {"i", "in", "ini", "init", "initial", "inits"}


def _is_param_keyword(kw: str, line: str) -> bool:
    """XPPAUT reads a declaration keyword by its leading letters, so
    ``parm`` and ``pars`` declare parameters as ``par`` does. A variable
    whose own name starts that way is followed by ``=``."""
    return kw.startswith("par") and not line[len(kw) :].lstrip().startswith(
        "="
    )


_UNSUPPORTED = {
    "wiener",
    "table",
    "special",
    "markov",
    "volt",
    "bndry",
    "bdry",
}


class _ParsedXPP:
    """Structured contents of a parsed ``.ode`` file."""

    def __init__(self) -> None:
        self.states: list[str] = []
        self.ode_src: list[str] = []  # parallel to states, XPP syntax
        self.inits: dict[str, float] = {}
        self.params: dict[str, float] = {}  # insertion order preserved
        self.inter_names: list[str] = []
        self.inter_src: list[str] = []  # fixed formulas + '!' vars, in order
        self.aux_names: list[str] = []
        self.aux_src: list[str] = []
        self.func_names: list[str] = []
        self.func_args: list[tuple[str, ...]] = []
        self.func_src: list[str] = []
        # (sign, condition, ((target, formula), ...)) per ``global`` line.
        self.globals: list[tuple[int, str, tuple]] = []


_GLOBAL_RE = re.compile(
    r"^global\s+([-+]?\d+)\s+(.*?)\s*\{([^{}]*)\}\s*$", re.IGNORECASE
)

#: Left-hand names XPP reserves inside a ``global``: a forced output row and
#: a switch for how the crossing is timed. Neither changes the state.
_GLOBAL_NO_OPS = {"out_put", "no_interp"}


def _parse_global(line: str) -> tuple[int, str, tuple] | None:
    """``global sign {condition} {name=formula;...}`` as ``(sign, condition,
    ((name, formula), ...))``; the braces round the condition are optional.
    ``None`` for one that only asks for an output row."""
    m = _GLOBAL_RE.match(line)
    if not m:
        raise XPPParseError(f"malformed global line: {line!r}")
    sign, condition = int(m.group(1)), m.group(2).strip()
    if condition.startswith("{") and condition.endswith("}"):
        condition = condition[1:-1].strip()
    if sign not in (1, -1):
        raise UnsupportedXPPFeatureError(
            f"global with sign {sign} fires only where its condition is "
            f"exactly zero, which no step is guaranteed to land on: {line!r}"
        )
    assigns, reserved = [], False
    for piece in m.group(3).split(";"):
        if not piece.strip():
            continue
        name, eq, formula = piece.partition("=")
        if not eq or not formula.strip():
            raise XPPParseError(f"malformed assignment in global: {line!r}")
        name = name.strip().lower()
        if name == "arret":
            raise UnsupportedXPPFeatureError(
                f"global that halts the run (arret) is not supported: {line!r}"
            )
        if name in _GLOBAL_NO_OPS:
            reserved = True
        else:
            assigns.append((name, formula.strip()))
    if not condition or not (assigns or reserved):
        raise XPPParseError(f"global with nothing to test or set: {line!r}")
    return (sign, condition, tuple(assigns)) if assigns else None


def _parse_xpp_text(text: str) -> _ParsedXPP:
    p = _ParsedXPP()

    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()  # strip comments and whitespace
        if not line:
            continue
        # `%` opens XPPAUT's array block only when followed by `[` (`%[1..10]`).
        # Everywhere else in published files it is a plain comment — a title,
        # an author, a journal reference — and refusing the whole model over
        # one is how three ModelDB entries came back "unreadable".
        if line.startswith("%") and not line[1:].lstrip().startswith("["):
            continue
        low = line.lower()

        if low in ("done", "d"):
            break
        # Numerical/UI directives carry no dynamics.
        if line.startswith("@") or low.split()[0] in ("set", "only"):
            continue

        # Algebraic/DAE constraint (`0 = f(...)`) — no explicit RHS to integrate.
        if re.match(r"^0\s*=", line):
            raise UnsupportedXPPFeatureError(
                f"algebraic constraint (DAE) not supported: {line!r}"
            )

        head = low.split(maxsplit=1)[0].rstrip("(")
        if head == "global":
            event = _parse_global(line)
            if event is not None:
                p.globals.append(event)
            continue
        if head in _UNSUPPORTED:
            raise UnsupportedXPPFeatureError(
                f"XPP '{head}' construct has no differentiable continuous-time "
                f"translation: {line!r}"
            )

        # XPP identifiers are case-insensitive; expressions are lowercased in
        # translation, so every declared name is lowercased here to match.

        # dX/dt = ...
        m = re.match(
            r"^d([A-Za-z_]\w*)\s*/\s*dt\s*=(.*)$", line, re.IGNORECASE
        )
        if m:
            p.states.append(m.group(1).lower())
            p.ode_src.append(m.group(2).strip())
            continue

        # X' = ...
        m = re.match(r"^([A-Za-z_]\w*)\s*'\s*=(.*)$", line)
        if m:
            p.states.append(m.group(1).lower())
            p.ode_src.append(m.group(2).strip())
            continue

        # X(0) = value   (initial condition; the numeric arg distinguishes it
        # from a function definition like f(u) = ...).
        m = re.match(r"^([A-Za-z_]\w*)\s*\(\s*0\s*\)\s*=(.*)$", line)
        if m:
            p.inits[m.group(1).lower()] = float(m.group(2).strip())
            continue

        # keyword-led declarations: par / number / init
        kw = low.split(maxsplit=1)[0]
        if kw in _KEYWORDS_PARAM or _is_param_keyword(kw, low):
            for name, val in _ASSIGN_NUM.findall(line[len(kw) :]):
                p.params[name.lower()] = float(val)
            continue
        if kw in _KEYWORDS_INIT:
            for name, val in _ASSIGN_NUM.findall(line[len(kw) :]):
                p.inits[name.lower()] = float(val)
            continue
        if kw == "aux":
            m = re.match(
                r"^aux\s+([A-Za-z_]\w*)\s*=(.*)$", line, re.IGNORECASE
            )
            if m:
                p.aux_names.append(m.group(1).lower())
                p.aux_src.append(m.group(2).strip())
            continue

        # user function:  f(a, b) = expr   (args are identifiers)
        m = re.match(
            r"^([A-Za-z_]\w*)\s*\(([A-Za-z_][\w\s,]*)\)\s*=(.*)$", line
        )
        if m:
            p.func_names.append(m.group(1).lower())
            p.func_args.append(
                tuple(a.strip().lower() for a in m.group(2).split(","))
            )
            p.func_src.append(m.group(3).strip())
            continue

        # fixed formula:  !v = expr   (evaluated each step from params)
        #            or:   v = expr   (fixed/intermediate variable)
        m = re.match(r"^!?\s*([A-Za-z_]\w*)\s*=(.*)$", line)
        if m:
            p.inter_names.append(m.group(1).lower())
            p.inter_src.append(m.group(2).strip())
            continue

        raise XPPParseError(f"unrecognized XPP line: {raw.strip()!r}")

    if not p.states:
        raise XPPParseError("no ODEs (x'=... or dx/dt=...) found in file")
    return p


# ---------------------------------------------------------------------------
# global events
# ---------------------------------------------------------------------------


def _step(x):
    return sympy.Piecewise((1.0, x >= 0), (0.0, True))


def _sym_log(x, *value):
    return sympy.log(value[0], x) if value else sympy.log(x)


#: :data:`_XPP_MATH` in sympy, for event math: the same names, so a
#: translated expression evaluates against either.
_XPP_SYMPY: dict[str, Any] = {
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "atan2": sympy.atan2,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "exp": sympy.exp,
    "log": _sym_log,
    "ln": sympy.log,
    "log10": lambda x: sympy.log(x, 10),
    "sqrt": sympy.sqrt,
    "abs": sympy.Abs,
    "sign": sympy.sign,
    "floor": sympy.floor,
    "flr": sympy.floor,
    "ceil": sympy.ceiling,
    "heav": _step,
    "mod": sympy.Mod,
    "max": sympy.Max,
    "min": sympy.Min,
    "pow": sympy.Pow,
    "where": lambda c, a, b: sympy.Piecewise((a, c), (b, True)),
    "logical_and": sympy.And,
    "logical_or": sympy.Or,
    "pi": sympy.pi,
}


def _crossing(rising) -> sympy.Basic:
    """The trigger for "``rising`` goes from negative to positive": the
    plain ``time > c`` where it is a rising line in time alone, so the
    event reads as a timed one, and ``rising > 0`` otherwise."""
    from hallsim.sbml_math import TIME

    if rising.free_symbols == {TIME} and rising.is_polynomial(TIME):
        poly = sympy.Poly(rising, TIME)
        if poly.degree() == 1 and poly.LC() > 0:
            return sympy.StrictGreaterThan(TIME, -poly.TC() / poly.LC())
    return sympy.StrictGreaterThan(rising, 0)


def _translate_globals(parsed: _ParsedXPP, model_name: str) -> tuple:
    """One EVENT process per ``global`` line of the file.

    ``global 1 {c} {...}`` fires where ``c`` rises through zero and
    ``global -1`` where it falls through it, so the trigger is ``c > 0`` or
    ``-c > 0`` on an event that fires on a crossing only: a condition already
    met at the start does not fire. Assignments follow XPPAUT's order of
    evaluation: a formula sees the variables set before it in the same
    event, and every parameter at its value before the event. A parameter an
    event sets is read from the store by every event that mentions it; any
    other parameter enters at its value at import, as an SBML event's
    constants do. Fixed formulas and user functions are inlined.
    """
    if not parsed.globals:
        return ()
    from hallsim.sbml_events import SBMLEvent
    from hallsim.sbml_math import TIME

    states = set(parsed.states)
    targets = {name for _, _, assigns in parsed.globals for name, _ in assigns}
    unknown = sorted(targets - states - set(parsed.params))
    if unknown:
        raise XPPParseError(
            f"global on {model_name} sets {unknown}, which "
            f"{'is' if len(unknown) == 1 else 'are'} neither a variable nor "
            "a parameter of the file"
        )
    live = targets - states  # parameters some event sets
    symbols = {name: sympy.Symbol(name) for name in states | live}

    ns = dict(_XPP_SYMPY)
    ns["t"] = TIME
    for name, value in parsed.params.items():
        ns[_py_name(name)] = symbols.get(name, sympy.Float(float(value)))
    for name in states:
        ns[_py_name(name)] = symbols[name]
    for name, args, src in zip(
        parsed.func_names, parsed.func_args, parsed.func_src
    ):
        ns[_py_name(name)] = eval(  # noqa: S307
            f"lambda {','.join(_py_name(a) for a in args)}: "
            f"({_xpp_expr_to_python(src)})",
            ns,
        )
    for name, src in zip(parsed.inter_names, parsed.inter_src):
        try:
            ns[_py_name(name)] = eval(
                _xpp_expr_to_python(src), ns
            )  # noqa: S307
        except Exception:  # noqa: BLE001 - reported if an event reads it
            ns.pop(_py_name(name), None)

    def expr_of(src, where):
        try:
            return sympy.sympify(
                eval(_xpp_expr_to_python(src), ns)  # noqa: S307
            )
        except XPPParseError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise UnsupportedXPPFeatureError(
                f"{where} on {model_name} has no symbolic form "
                f"({type(exc).__name__}: {exc}): {src!r}"
            ) from exc

    def names_in(expr):
        return {s.name for s in expr.free_symbols if s is not TIME}

    events = []
    for i, (sign, condition, assigns) in enumerate(parsed.globals):
        where = f"global {i + 1}"
        trigger = _crossing(sign * expr_of(condition, f"{where} condition"))
        read = names_in(trigger)
        if read & states:
            log.warning(
                "%s on %s is triggered by the state (%s): it fires at the "
                "first sync point after the crossing, where XPPAUT "
                "interpolates to the crossing itself, so macro_dt sets how "
                "late it is.",
                where,
                model_name,
                condition,
            )
        latest: dict = {}  # variable -> its value so far in this event
        values: dict = {}
        for name, formula in assigns:
            rhs = expr_of(formula, f"{where} assignment to {name!r}")
            rhs = rhs.xreplace(latest)
            read |= names_in(rhs)
            values[name] = rhs
            if name in states:
                latest[symbols[name]] = rhs
        read |= {name for name in values if name in states}
        params = sorted((read | set(values)) & live)
        species = sorted(read & states)
        events.append(
            SBMLEvent(
                _name=f"{model_name}__global{i + 1}",
                _trigger=trigger,
                _assignments=tuple(values.items()),
                _read_species=tuple(species),
                _param_targets=tuple(params),
                _target_defaults=tuple(
                    (name, float(parsed.params[name]))
                    for name in params
                    if name in values
                ),
                _units=tuple((name, "dimensionless") for name in species),
                crossing_only=True,
            )
        )
    return tuple(events)


# ---------------------------------------------------------------------------
# Process wrapper
# ---------------------------------------------------------------------------


class XPPProcess(ImportedODEProcess):
    """Process auto-generated from an XPPAUT ``.ode`` file.

    State variables become EVOLVED ports; ``par`` constants become the
    substitutable :attr:`parameters` surface (auto-populated at
    construction, discoverable via :meth:`calibratable_params`). Not
    constructed directly — use :func:`process_from_xpp`.

    Each right-hand side is stored as a translated Python-expression string
    (static metadata) and evaluated against a namespace of JAX ops plus the
    current state and parameter values at every derivative call. Because the
    namespace uses only ``jax.numpy`` operations, the derivative is
    shape-polymorphic (auto-vmaps over a leading batch axis), JIT-compilable,
    and differentiable — matching :class:`hallsim.sbml_import.SBMLProcess`.
    """

    _param_label = "XPP parameter"

    # Parsed model structure — names, source text, port defaults. Static, so
    # ports_schema() stays concrete under a trace.
    _state_names: tuple[str, ...] = eqx.field(static=True, default=())
    _state_y0: tuple[float, ...] = eqx.field(static=True, default=())
    _ode_py: tuple[str, ...] = eqx.field(static=True, default=())
    _inter_names: tuple[str, ...] = eqx.field(static=True, default=())
    _inter_py: tuple[str, ...] = eqx.field(static=True, default=())
    _func_names: tuple[str, ...] = eqx.field(static=True, default=())
    _func_args: tuple[tuple[str, ...], ...] = eqx.field(
        static=True, default=()
    )
    _func_py: tuple[str, ...] = eqx.field(static=True, default=())
    _aux_names: tuple[str, ...] = eqx.field(static=True, default=())
    _aux_py: tuple[str, ...] = eqx.field(static=True, default=())
    # The file's ``global`` events; a Composite expands them.
    _events: tuple = eqx.field(static=True, default=())
    # XPP files carry no unit metadata, so native_time_seconds is supplied at
    # import (default 1.0 = the model runs on its own clock).

    def ports_schema(self):
        schema = {
            name: Port(
                role=PortRole.EVOLVED,
                default=float(y0),
                units="dimensionless",
                description=f"XPP state variable: {name}",
            )
            for name, y0 in zip(self._state_names, self._state_y0)
        }
        schema.update(self._driver_input_ports())
        return schema

    def coupling_structure(self) -> dict:
        """XPP equation structure for the coupling-wiring check: ``par``/``p``
        constants, ``dx/dt`` states, and ``fixed``/``!``/``aux`` intermediates
        as the algebraic-rule graph. See :mod:`hallsim.coupling_wiring`."""
        import re

        universe = (
            set(self._state_names)
            | set(self._param_names)
            | set(self._inter_names)
            | set(self._aux_names)
        )

        def deps(expr: str) -> frozenset:
            ids = set(re.findall(r"[A-Za-z_]\w*", expr))
            return frozenset(ids & universe)

        rules = tuple(
            (name, deps(src))
            for name, src in list(zip(self._inter_names, self._inter_py))
            + list(zip(self._aux_names, self._aux_py))
        )
        return {
            "param_constant": {p: True for p in self._param_names},
            "param_sbo": {},
            "variables": frozenset(
                set(self._state_names)
                | set(self._inter_names)
                | set(self._aux_names)
            ),
            "rules": rules,
            "boundary": frozenset(),
        }

    def _eval_namespace(self, t, state):
        """Build the evaluation namespace for one derivative call.

        Order matters: math builtins, then time, state, and parameters,
        then user functions (which close over this dict so they see params
        and each other), then fixed/intermediate formulas in file order.
        """
        ns = dict(_XPP_MATH)
        ns["t"] = t * self.time_scale
        for name in self._state_names:
            ns[_py_name(name)] = state[name]
        for name in self._param_names:
            ns[_py_name(name)] = jnp.asarray(self.parameters[name])
        # Live parameter drivers override their constant by name, before the
        # functions/intermediates (which close over ns) are evaluated.
        for name, val in self._driven_param_values(state).items():
            ns[_py_name(name)] = val
        for name, args, src in zip(
            self._func_names, self._func_args, self._func_py
        ):
            ns[_py_name(name)] = eval(
                f"lambda {','.join(_py_name(a) for a in args)}: ({src})", ns
            )  # noqa: S307
        for name, src in zip(self._inter_names, self._inter_py):
            ns[_py_name(name)] = eval(src, ns)  # noqa: S307
        return ns

    def derivative(self, t, state):
        ns = self._eval_namespace(t, state)
        # Rate laws are written in native time; map canonical dy/dt back by
        # the same chain-rule factor SBMLProcess uses. time_scale=1.0 is a
        # no-op (model on its own clock).
        return {
            name: eval(src, ns) * self.time_scale  # noqa: S307
            for name, src in zip(self._state_names, self._ode_py)
        }

    def metadata(self):
        base = super().metadata()
        base["xpp_name"] = self._name
        base["n_states"] = len(self._state_names)
        return base


def process_from_xpp(
    path: str,
    name: str | None = None,
    timescale: float | None = None,
    native_time_seconds: float = 1.0,
    parameters: dict[str, float] | None = None,
) -> XPPProcess:
    """Load an XPPAUT ``.ode`` file and wrap it as a :class:`Process`.

    Parameters
    ----------
    path:
        Path to a local ``.ode`` file.
    name:
        Human-readable process name. Defaults to the filename stem.
    timescale:
        Characteristic timescale (seconds) for multi-rate Scheduler
        grouping. Defaults to ``native_time_seconds``.
    native_time_seconds:
        Seconds per unit of the model's own time axis (XPP files carry no
        unit metadata). Used by :meth:`XPPProcess.reconciled_to` to place
        the model on a composite's canonical clock. Default ``1.0``.
    parameters:
        Optional ``{name: value}`` overrides applied to specific ``par``
        constants at construction. Each name must exist in the file.

    Returns
    -------
    XPPProcess with one EVOLVED port per state variable and every ``par``
    constant on its substitutable, calibratable :attr:`~XPPProcess.parameters`.
    Its ``global`` events ride along and a Composite expands them into EVENT
    processes; ``without_events()`` drops them.

    Raises
    ------
    XPPParseError
        If the file is malformed or an override names an unknown parameter.
    UnsupportedXPPFeatureError
        If the file uses ``wiener``/``table``/``special``, a ``0=``
        algebraic constraint, or a ``global`` that halts the run or tests
        for an exact zero.
    """
    import os

    name = name or os.path.splitext(os.path.basename(path))[0]
    log.info(f"Loading XPP file '{path}' as '{name}'...")
    # A published .ode often carries a degree sign or a Greek letter in a
    # comment, written in whatever encoding the author's editor used.
    with open(path, encoding="utf-8", errors="replace") as f:
        parsed = _parse_xpp_text(f.read())

    published = tuple(sorted(parsed.params.items()))
    if parameters:
        overrides = {k.lower(): float(v) for k, v in parameters.items()}
        missing = [k for k in overrides if k not in parsed.params]
        if missing:
            raise XPPParseError(
                f"parameters {missing} not found in {path!r}; available: "
                f"{sorted(parsed.params)}"
            )
        parsed.params.update(overrides)

    log.info(
        f"Loaded {len(parsed.states)} states {tuple(parsed.states)}, "
        f"{len(parsed.params)} parameters"
    )

    proc = object.__new__(XPPProcess)
    object.__setattr__(proc, "_state_names", tuple(parsed.states))
    object.__setattr__(
        proc,
        "_state_y0",
        tuple(float(parsed.inits.get(s, 0.0)) for s in parsed.states),
    )
    object.__setattr__(
        proc, "_ode_py", tuple(_xpp_expr_to_python(s) for s in parsed.ode_src)
    )
    object.__setattr__(proc, "_inter_names", tuple(parsed.inter_names))
    object.__setattr__(
        proc,
        "_inter_py",
        tuple(_xpp_expr_to_python(s) for s in parsed.inter_src),
    )
    object.__setattr__(proc, "_func_names", tuple(parsed.func_names))
    object.__setattr__(proc, "_func_args", tuple(parsed.func_args))
    object.__setattr__(
        proc,
        "_func_py",
        tuple(_xpp_expr_to_python(s) for s in parsed.func_src),
    )
    object.__setattr__(proc, "_aux_names", tuple(parsed.aux_names))
    object.__setattr__(
        proc, "_aux_py", tuple(_xpp_expr_to_python(s) for s in parsed.aux_src)
    )
    object.__setattr__(proc, "native_time_seconds", float(native_time_seconds))
    object.__setattr__(proc, "time_scale", 1.0)
    object.__setattr__(proc, "parameters", dict(parsed.params))
    object.__setattr__(proc, "_param_names", tuple(parsed.params.keys()))
    object.__setattr__(proc, "_name", name)
    from hallsim.io import file_sha256

    object.__setattr__(proc, "source", str(path))
    object.__setattr__(proc, "source_path", str(path))
    object.__setattr__(proc, "source_sha256", file_sha256(path))
    object.__setattr__(proc, "_published_parameters", published)
    object.__setattr__(proc, "_events", _translate_globals(parsed, name))
    object.__setattr__(
        proc,
        "timescale",
        (
            float(timescale)
            if timescale is not None
            else float(native_time_seconds)
        ),
    )
    return proc
