"""Neural posterior estimation through the optional ``sbi`` extra (``uv sync --extra sbi``).

SNPE-C (Greenberg, Nonnenmacher & Macke 2019) as implemented by the ``sbi`` package
(Tejero-Cantero et al. 2020), with a masked autoregressive flow, trained once on a
reference table (amortised: the same network conditions on any observed summary).

* Parameters are learned in the prior's unit space with a ``BoxUniform(0, 1)`` prior;
  draws outside the box are rejected by ``sbi``.
* Seeded and single-threaded: ``torch.manual_seed(seed)`` before training and before
  each sampling call, and ``torch.set_num_threads(1)`` while training and sampling (the
  previous thread count is restored), so results do not depend on the machine's cores.
* No trained network is saved or loaded: it is retrained from the (cached) reference
  table. No weights are downloaded, and sbi's TensorBoard logging is replaced by a
  tracker that records nothing (nothing is written to the working directory).

Without ``sbi``/``torch`` :func:`available` says why and the engine reports the method
as ``unavailable``.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ...discovery.base import Cancelled, RunContext
from .abc import Posterior, ReferenceTable

FloatArray = NDArray[np.float64]
DENSITY_ESTIMATOR = "maf"


def available() -> tuple[bool, str]:
    """Whether NPE can run, and the reason when it cannot."""
    missing = [m for m in ("torch", "sbi") if importlib.util.find_spec(m) is None]
    if missing:
        return False, (f"{' and '.join(missing)} not installed: install the optional extra with "
                       "`uv sync --extra sbi` (CPU torch)")
    return True, ""


class _NoTracker:
    """An sbi tracker that records nothing: by default sbi writes TensorBoard logs to ./sbi-logs."""

    @property
    def log_dir(self) -> str | None:
        return None

    def log_metric(self, name: str, value: float, step: int | None = None) -> None:
        return None

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        return None

    def log_params(self, params: dict[str, Any]) -> None:
        return None

    def add_figure(self, name: str, figure: Any, step: int | None = None) -> None:
        return None

    def flush(self) -> None:
        return None


@contextmanager
def _one_thread(seed: int) -> Any:
    import torch

    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    try:
        yield torch
    finally:
        torch.set_num_threads(prev)


@dataclass
class NpeFit:
    """A trained amortised posterior estimator (in unit space)."""

    posterior: Any
    seed: int
    info: dict[str, Any] = field(default_factory=dict)

    def sample(self, s_obs: FloatArray, n: int, seed: int) -> FloatArray:
        """``n`` posterior draws (unit space) given the observed summary."""
        s_obs = np.asarray(s_obs, np.float64)
        if not np.all(np.isfinite(s_obs)):
            raise ValueError("the observed summary is not finite")
        with _one_thread(seed) as torch:
            x = torch.as_tensor(s_obs, dtype=torch.float32)
            out = self.posterior.sample((int(n),), x=x, show_progress_bars=False)
        return np.asarray(out.detach().cpu().numpy(), np.float64)

    def infer(self, s_obs: FloatArray, n: int, seed: int) -> Posterior:
        u = self.sample(s_obs, n, seed)
        return Posterior(unit=u, weights=np.ones(u.shape[0]), method="npe", n_simulations=int(self.info["n_train"]),
                         info=dict(self.info))


def train(table: ReferenceTable, *, seed: int = 0, max_epochs: int = 500, ctx: RunContext | None = None) -> NpeFit:
    """Train SNPE-C (MAF) on the table; raises ``RuntimeError`` when the extra is missing."""
    ok, why = available()
    if not ok:
        raise RuntimeError(why)
    ctx = ctx or RunContext()
    ctx.check()
    import io
    import warnings
    from contextlib import redirect_stdout

    from sbi.inference import NPE
    from sbi.neural_nets import MAFConfig
    from sbi.utils import BoxUniform

    with _one_thread(seed) as torch:
        d = table.unit.shape[1]
        prior = BoxUniform(low=torch.zeros(d), high=torch.ones(d))
        with warnings.catch_warnings():
            # one parameter: sbi notes that its flow is then a Gaussian (stated in D-24)
            warnings.filterwarnings("ignore", message="In one-dimensional output space")
            inf = NPE(prior=prior, density_estimator=MAFConfig(), show_progress_bars=False, tracker=_NoTracker())
        theta = torch.as_tensor(table.unit, dtype=torch.float32)
        x = torch.as_tensor(table.summaries, dtype=torch.float32)
        inf.append_simulations(theta, x)
        ctx.report(0.5, f"training the neural posterior estimator on {table.n} simulations")
        with warnings.catch_warnings(), redirect_stdout(io.StringIO()):  # sbi prints its convergence note
            warnings.filterwarnings("ignore", message="In one-dimensional output space")
            est = inf.train(max_num_epochs=int(max_epochs), show_train_summary=False)
        posterior = inf.build_posterior(est)
        summ = getattr(inf, "summary", {}) or {}
        epochs = summ.get("epochs_trained", [None])
        best = summ.get("best_validation_loss", [None])
    if ctx.cancelled():
        raise Cancelled("cancelled")
    import sbi

    return NpeFit(posterior=posterior, seed=seed, info={
        "package": f"sbi {sbi.__version__}", "algorithm": "SNPE-C (single round, amortised)",
        "density_estimator": DENSITY_ESTIMATOR, "n_train": table.n, "max_epochs": max_epochs,
        "epochs_trained": None if not epochs else epochs[-1],
        "best_validation_loss": None if not best or best[-1] is None else float(best[-1]),
        "parameter_space": "prior unit space with a BoxUniform(0, 1) prior", "threads": 1, "seed": seed})


__all__ = ["DENSITY_ESTIMATOR", "NpeFit", "available", "train"]
