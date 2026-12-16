"""PySINDy backend (PySINDy 2.1, MIT licence): sparse regression with PySINDy's own libraries.

PySINDy is optional (extra ``dynamics``); it is imported inside the functions. The
API calls used are ``pysindy.SINDy(optimizer=..., feature_library=...)`` and its
``fit(x, t=t, x_dot=x_dot, feature_names=...)`` and ``coefficients()``; the optimisers
``STLSQ`` and ``SR3`` (``normalize_columns=True``) wrapped, for ensembles, in
``EnsembleOptimizer(bagging=True)``; and the libraries ``PolynomialLibrary``,
``FourierLibrary``, ``CustomLibrary`` (one per custom term) combined with
``GeneralizedLibrary``, or ``WeakPDELibrary`` around a ``PolynomialLibrary`` for the
(experimental) weak form.

The fitted model is converted **term by term**: for each feature of the fitted
PySINDy library, the expression tree is built from that library's definition
(``PolynomialLibrary.powers_``, ``FourierLibrary``'s frequencies, the custom term's own
tree) and multiplied by its coefficient. PySINDy's printed equations are never read.
As a check, the library matrix PySINDy computes is compared with the one evaluated
from these trees; a mismatch fails the backend.
"""

from __future__ import annotations

import warnings as _warnings
from collections.abc import Callable, Sequence
from importlib import metadata
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...expressions import evaluate, variables
from .library import Term, fourier_term, library_matrix, monomial

FloatArray = NDArray[np.float64]

NAME = "sindy"
LICENCE = "MIT"
#: ridge weight of STLSQ on unit-norm columns (small: a larger ridge shrinks correlated true terms)
STLSQ_ALPHA = 1e-6
#: largest number of distinct states a custom term may use with this backend
MAX_CUSTOM_ARITY = 6


def available() -> tuple[bool, str]:
    try:
        import pysindy  # noqa: F401
    except ImportError:
        return False, "pysindy is not installed (pip install 'unde[dynamics]')"
    return True, ""


def version() -> str:
    try:
        return metadata.version("pysindy")
    except metadata.PackageNotFoundError:
        return "unknown"


def _fixed_arity(fn: Callable[..., FloatArray], k: int) -> Callable[..., FloatArray]:
    """A function of exactly ``k`` positional arguments (PySINDy reads ``__code__.co_argcount``)."""
    if k == 1:
        return lambda a: fn(a)
    if k == 2:
        return lambda a, b: fn(a, b)
    if k == 3:
        return lambda a, b, c: fn(a, b, c)
    if k == 4:
        return lambda a, b, c, d: fn(a, b, c, d)
    if k == 5:
        return lambda a, b, c, d, e: fn(a, b, c, d, e)
    if k == 6:
        return lambda a, b, c, d, e, f: fn(a, b, c, d, e, f)
    raise ValueError(f"custom terms may use at most {MAX_CUSTOM_ARITY} states with the sindy backend")


def _custom_function(term: Term, names: Sequence[str]) -> Callable[..., FloatArray]:
    def fn(*cols: FloatArray) -> FloatArray:
        env = {n: np.asarray(c, dtype=float) for n, c in zip(names, cols, strict=True)}
        return np.broadcast_to(evaluate(term.expr, env), np.shape(cols[0])).astype(np.float64)

    return _fixed_arity(fn, len(names))


def build_ps_library(states: Sequence[str], library: str, degree: int, n_frequencies: int,
                     custom: Sequence[Term]) -> Any:
    """The PySINDy library equivalent to :func:`.library.build_library` (constant first)."""
    import pysindy as ps

    libs: list[Any] = []
    inputs: list[list[int]] = []
    all_idx = list(range(len(states)))
    if library in ("polynomial", "polynomial+fourier"):
        libs.append(ps.PolynomialLibrary(degree=degree, include_bias=True))
    else:
        libs.append(ps.PolynomialLibrary(degree=0, include_bias=True))  # the constant alone
    inputs.append(all_idx)
    if library in ("fourier", "polynomial+fourier"):
        libs.append(ps.FourierLibrary(n_frequencies=n_frequencies))
        inputs.append(all_idx)
    for term in custom:
        used = [s for s in states if s in variables(term.expr)]
        libs.append(ps.CustomLibrary([_custom_function(term, used)],
                                     function_names=[lambda *a, _l=term.label: _l]))
        inputs.append([states.index(s) for s in used])
    return ps.GeneralizedLibrary(libs, inputs_per_library=inputs)


def terms_from_ps_library(lib: Any, states: Sequence[str], custom: Sequence[Term]) -> list[Term]:
    """Expression trees of the fitted library's features, from each sub-library's definition."""
    import pysindy as ps

    out: list[Term] = []
    k_custom = 0
    subs = lib.libraries if isinstance(lib, ps.GeneralizedLibrary) else [lib]
    for sub in subs:
        if isinstance(sub, ps.PolynomialLibrary):
            for p in np.asarray(sub.powers_):
                label, expr = monomial(states, [int(v) for v in p])
                out.append(Term("1", _one(), "bias") if expr is None else Term(label, expr, "polynomial"))
        elif isinstance(sub, ps.FourierLibrary):
            for k in range(1, int(sub.n_frequencies) + 1):
                for s in states:
                    if sub.include_sin:
                        out.append(fourier_term(s, k, "sin"))
                    if sub.include_cos:
                        out.append(fourier_term(s, k, "cos"))
        elif isinstance(sub, ps.CustomLibrary):
            out.append(custom[k_custom])
            k_custom += 1
        else:
            raise TypeError(f"unexpected PySINDy library {type(sub).__name__}")
    return out


def _one() -> Any:
    from ...expressions import Const

    return Const(1.0, True)


def _optimizer(name: str, threshold: float, n: int) -> Any:
    """STLSQ or SR3 whose threshold acts like ``threshold`` on unit-RMS columns and unit-sd targets.

    PySINDy normalises columns to unit *L2 norm*, so a coefficient there is the unit-RMS
    coefficient times ``sqrt(n)``; the threshold is scaled accordingly. SR3 with an L0
    penalty hard-thresholds at ``sqrt(2 * lam * nu)``; ``lam`` is set so that this equals
    the scaled threshold (``nu = 1``).
    """
    import pysindy as ps

    thr = threshold * float(np.sqrt(n))
    if name == "stlsq":
        return ps.STLSQ(threshold=thr, alpha=STLSQ_ALPHA, normalize_columns=True, unbias=True)
    if name == "sr3":
        return ps.SR3(reg_weight_lam=thr * thr / 2.0, regularizer="L0", relax_coeff_nu=1.0,
                      normalize_columns=True, unbias=True, max_iter=100)
    raise ValueError(f"unknown optimizer {name!r}")


class SindyFit:
    """Fit PySINDy models over a grid of thresholds on one training block."""

    def __init__(self, states: Sequence[str], library: str, degree: int, n_frequencies: int,
                 custom: Sequence[Term], optimizer: str) -> None:
        self.states = list(states)
        self.library = library
        self.degree = degree
        self.n_frequencies = n_frequencies
        self.custom = list(custom)
        self.optimizer = optimizer
        self.terms: list[Term] | None = None

    def _lib(self) -> Any:
        return build_ps_library(self.states, self.library, self.degree, self.n_frequencies, self.custom)

    def _model(self, opt: Any, lib: Any) -> Any:
        import pysindy as ps

        return ps.SINDy(optimizer=opt, feature_library=lib)

    def fit(self, t: FloatArray, x: FloatArray, xdot: FloatArray, sd: FloatArray, threshold: float
            ) -> FloatArray:
        """Coefficients (n_terms, n_states) at one threshold; the derivative is scaled by ``sd``."""
        lib = self._lib()
        model = self._model(_optimizer(self.optimizer, threshold, x.shape[0]), lib)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            model.fit(x, t=t, x_dot=xdot / sd, feature_names=self.states)
        self._check_terms(lib, x)
        return np.asarray(model.coefficients(), dtype=float).T * sd[None, :]

    def ensemble(self, t: FloatArray, x: FloatArray, xdot: FloatArray, sd: FloatArray, threshold: float,
                 n_models: int, seed: int) -> NDArray[np.bool_]:
        """Supports of ``n_models`` bagged fits: boolean array (n_models, n_terms, n_states)."""
        import pysindy as ps

        lib = self._lib()
        opt = ps.EnsembleOptimizer(_optimizer(self.optimizer, threshold, x.shape[0]), bagging=True,
                                   n_models=n_models)
        model = self._model(opt, lib)
        state = np.random.get_state()  # noqa: NPY002 (PySINDy's bagging uses NumPy's global generator)
        try:
            np.random.seed(seed % 2**32)  # noqa: NPY002
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                model.fit(x, t=t, x_dot=xdot / sd, feature_names=self.states)
        finally:
            np.random.set_state(state)  # noqa: NPY002
        coefs = np.asarray(opt.coef_list, dtype=float)  # (n_models, n_states, n_terms)
        return np.transpose(coefs != 0.0, (0, 2, 1))

    def fit_weak(self, t: FloatArray, x: FloatArray, threshold: float, n_domains: int) -> FloatArray:
        """Weak-form SINDy (``WeakPDELibrary`` around the library): coefficients (n_terms, n_states).

        The weak-form targets are integrals of the states against test functions on
        ``n_domains`` subdomains, so no derivative estimate is used. The threshold is
        applied to unit-norm columns with unscaled targets (unlike :meth:`fit`).
        """
        import pysindy as ps

        if self.library != "polynomial" or self.custom:
            raise ValueError("weak_form supports the polynomial library only (without custom terms)")
        inner = ps.PolynomialLibrary(degree=self.degree, include_bias=True)
        weak = ps.WeakPDELibrary(function_library=inner, spatiotemporal_grid=t, K=n_domains, p=4)
        model = self._model(_optimizer(self.optimizer, threshold, n_domains), weak)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            model.fit(x, t=t, feature_names=self.states)
        self._check_terms(inner, x, transform=False)
        return np.asarray(model.coefficients(), dtype=float).T

    def _check_terms(self, lib: Any, x: FloatArray, transform: bool = True) -> None:
        terms = terms_from_ps_library(lib, self.states, self.custom)
        if self.terms is None:
            self.terms = terms
        elif [t.label for t in terms] != [t.label for t in self.terms]:
            raise RuntimeError("PySINDy's library changed between fits")
        if not transform:
            return
        mine = library_matrix(terms, {s: x[:, j] for j, s in enumerate(self.states)}, x.shape[0])
        theirs = np.asarray(lib.transform(x), dtype=float)
        if theirs.shape != mine.shape or not np.allclose(theirs, mine, rtol=1e-9, atol=1e-12):
            raise RuntimeError("the expression trees built from PySINDy's library do not reproduce its features")


__all__ = ["LICENCE", "NAME", "SindyFit", "available", "build_ps_library", "terms_from_ps_library", "version"]
