"""Discovery jobs: each experiment runs in its own spawned process.

* one process per job, started with the ``spawn`` method (no state inherited from the
  server process);
* the child limits its address space with ``RLIMIT_AS`` (default 4 GB) where the
  platform supports it;
* wall-time limit: the configuration's ``time_limit_s``; the engine sees it as a
  deadline and stops cooperatively; after the limit plus a 10 s grace period the
  process is killed and the experiment marked ``failed``;
* cancellation is cooperative through a shared flag the engine polls; a job that
  does not stop within the grace period after a cancel request is killed and marked
  ``cancelled``;
* at most ``max_concurrent`` (default two) jobs run at once; later ones wait in a queue.

The job id is the experiment id, so status is read from the experiment store and
survives a restart of the server (a job that was running when the server stopped is
reported as it was last recorded).
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from typing import Any

from .experiments import ExperimentStore
from .schemas import DiscoveryConfiguration, Experiment

GRACE_S = 10.0
DEFAULT_MEMORY_BYTES = 4 * 1024**3


def _child(root: str, exp_id: str, flag: Synchronized, memory_bytes: int | None) -> None:  # type: ignore[type-arg]
    """Entry point of the job process."""
    if memory_bytes:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        except (ImportError, ValueError, OSError):
            pass  # not available on this platform; the wall-time limit still applies
    import os

    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from .discovery.base import RunContext

    store = ExperimentStore(Path(root))
    store.execute(exp_id, RunContext(cancelled=lambda: bool(flag.value)))


@dataclass
class _Job:
    exp_id: str
    time_limit_s: float
    flag: Any
    process: Any = None
    started: float | None = None
    cancel_requested_at: float | None = None
    killed: str | None = None
    done: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class JobManager:
    """Queue, run, watch and cancel discovery jobs."""

    def __init__(self, root: Path | None = None, *, max_concurrent: int = 2,
                 memory_bytes: int | None = DEFAULT_MEMORY_BYTES, poll_s: float = 0.2,
                 target: Any = None) -> None:
        self.store = ExperimentStore(root)
        self.base = self.store.root.parent
        self.max_concurrent = max_concurrent
        self.memory_bytes = memory_bytes
        self.poll_s = poll_s
        #: the job process entry point; replaceable only for tests of the watchdog
        self._target = target or _child
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        self._queue: deque[str] = deque()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, name="usde-jobs", daemon=True)
        self._thread.start()

    # --------------------------------------------------------------- public
    def submit(self, config: DiscoveryConfiguration, name: str = "") -> Experiment:
        """Create the experiment (refusing engines that are not built) and queue it."""
        exp = self.store.create(config, name=name)
        with self._lock:
            self._jobs[exp.id] = _Job(exp.id, float(config.time_limit_s), self._ctx.Value("b", 0))
            self._queue.append(exp.id)
        self._start_queued()
        return exp

    def status(self, exp_id: str) -> dict[str, Any]:
        exp = self.store.get(exp_id)
        with self._lock:
            job = self._jobs.get(exp_id)
            queued = exp_id in self._queue
        status = "queued" if queued else exp.status
        return {"id": exp.id, "status": status, "progress": self.store.progress(exp_id), "error": exp.error,
                "created": exp.created, "started": exp.started, "finished": exp.finished,
                "killed": job.killed if job else None}

    def cancel(self, exp_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(exp_id)
            if job is None:
                exp = self.store.get(exp_id)
                return {"id": exp_id, "status": exp.status, "cancelled": False}
            if exp_id in self._queue:
                self._queue.remove(exp_id)
                job.done = True
                self.store.mark(exp_id, "cancelled", "cancelled before it started")
                return {"id": exp_id, "status": "cancelled", "cancelled": True}
            job.flag.value = 1
            if job.cancel_requested_at is None:
                job.cancel_requested_at = time.monotonic()
        return {"id": exp_id, "status": "cancelling", "cancelled": True}

    def wait(self, exp_id: str, timeout: float = 600.0) -> dict[str, Any]:
        """Block until the job finishes (for the CLI and tests)."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st = self.status(exp_id)
            if st["status"] in ("succeeded", "failed", "cancelled"):
                with self._lock:
                    job = self._jobs.get(exp_id)
                    if job is None or job.done:
                        return st
            time.sleep(self.poll_s)
        raise TimeoutError(f"job {exp_id} did not finish within {timeout} s")

    def shutdown(self) -> None:
        """Stop watching and kill running jobs (used by tests and server shutdown)."""
        self._stop.set()
        with self._lock:
            jobs = list(self._jobs.values())
        for job in jobs:
            if job.process is not None and job.process.is_alive():
                job.process.kill()
                job.process.join(5)
        self._thread.join(5)

    # -------------------------------------------------------------- private
    def _running(self) -> int:
        return sum(1 for j in self._jobs.values() if j.process is not None and not j.done)

    def _start_queued(self) -> None:
        with self._lock:
            while self._queue and self._running() < self.max_concurrent:
                exp_id = self._queue.popleft()
                job = self._jobs[exp_id]
                proc = self._ctx.Process(target=self._target, args=(str(self.base), exp_id, job.flag, self.memory_bytes),
                                         name=f"usde-{exp_id}", daemon=True)
                proc.start()
                job.process = proc
                job.started = time.monotonic()

    def _watch(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                active = [j for j in self._jobs.values() if j.process is not None and not j.done]
            for job in active:
                proc = job.process
                if not proc.is_alive():
                    proc.join(0)
                    self._finish(job, proc.exitcode)
                    continue
                over_time = job.started is not None and now > job.started + job.time_limit_s + GRACE_S
                over_cancel = job.cancel_requested_at is not None and now > job.cancel_requested_at + GRACE_S
                if over_time or over_cancel:
                    proc.kill()
                    proc.join(5)
                    job.killed = "cancel grace period exceeded" if over_cancel else "wall-time limit exceeded"
                    self._finish(job, proc.exitcode)
            self._start_queued()
            self._stop.wait(self.poll_s)

    def _finish(self, job: _Job, exitcode: int | None) -> None:
        exp = self.store.get(job.exp_id)
        if exp.status in ("created", "running"):
            if job.killed == "cancel grace period exceeded" or (job.cancel_requested_at and not job.killed):
                self.store.mark(job.exp_id, "cancelled", job.killed or "cancelled")
            elif job.killed:
                self.store.mark(job.exp_id, "failed",
                                f"killed: {job.killed} ({job.time_limit_s:g} s + {GRACE_S:g} s grace)")
            else:
                self.store.mark(job.exp_id, "failed",
                                f"job process ended with exit code {exitcode} without recording a result "
                                "(for example it ran out of memory)")
        with self._lock:
            job.done = True
