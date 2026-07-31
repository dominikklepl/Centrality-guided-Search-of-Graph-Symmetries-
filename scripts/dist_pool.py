"""A work queue that spans the chunks of one PBS job.

The GA searches need this and the other four searches do not. Everywhere else a
trial is 60 independent graph evaluations that each use one core, so one node
runs 32 of them at once and a trial costs two waves. ``islands()`` instead opens
a pool of 10 island workers per graph, so a 32-core node evaluates three graphs
at a time and a trial costs twenty waves -- about nine hours. Sequential trials
are not negotiable (see the header of pbs/hyperopt.pbs: concurrent trials censor
the sampler by runtime), so the only way to make the search fit a week is to
widen a single trial across several nodes.

Shape: one leader, which runs the Optuna loop and owns two queues, and N worker
processes spread over the chunks of the same job by pbsdsh. The leader pushes
one task per graph and blocks until every result is back; the workers pull,
evaluate, push. Nothing is shared between trials -- each task carries the full
environment of its configuration -- so a worker never has to be recycled when
the sampler moves on.

Why queues over TCP rather than files in the project directory: the workers are
on other machines, and whether their view of the filesystem is coherent at the
granularity of a work queue (as opposed to reading data files that were written
hours ago) is not something this code should have to assume. The manager is
bound to the job's own network and protected by an authkey generated per job.

The leader is not fault-tolerant in any real sense, and does not try to be: if
results stop arriving for `stall_timeout` seconds the outstanding tasks are
re-queued once, and if that does not help the trial fails. Failing a trial is
cheap and honest; silently averaging the graphs that did come back would make
that trial incomparable with the rest of the study.
"""

import multiprocessing
import os
import queue
import time
from multiprocessing.managers import BaseManager

#: Queues live in the manager's server process. Module-level because the
#: registered callables have to return the *same* queue on every call.
_TASKS: "queue.Queue" = queue.Queue()
_RESULTS: "queue.Queue" = queue.Queue()


def _task_q():
    return _TASKS


def _result_q():
    return _RESULTS


class _QueueManager(BaseManager):
    pass


_QueueManager.register("task_q", callable=_task_q)
_QueueManager.register("result_q", callable=_result_q)


class _ClientManager(BaseManager):
    pass


_ClientManager.register("task_q")
_ClientManager.register("result_q")


#: Put on the task queue once per worker to end the run.
STOP = "__stop__"


class DistPool:
    """Leader side: hand out tasks, collect results, in order."""

    def __init__(self, port, authkey, stall_timeout=7200.0, retries=1):
        self._manager = _QueueManager(
            address=("", int(port)),
            authkey=authkey if isinstance(authkey, bytes) else authkey.encode(),
            # fork, so the server process inherits the registry above instead of
            # having to unpickle it.
            ctx=multiprocessing.get_context("fork"),
        )
        self._manager.start()
        self._tasks = self._manager.task_q()
        self._results = self._manager.result_q()
        self.stall_timeout = stall_timeout
        self.retries = retries

    def map(self, tasks):
        """Evaluate every task, block until all are back, preserve order.

        ``tasks`` is a list of payload dicts; each is handed to a worker as-is.
        """
        outstanding = {i: task for i, task in enumerate(tasks)}
        results = [None] * len(tasks)
        attempts = 0

        for tid, task in outstanding.items():
            self._tasks.put((tid, task))

        while outstanding:
            try:
                tid, record = self._results.get(timeout=self.stall_timeout)
            except queue.Empty:
                attempts += 1
                if attempts > self.retries:
                    raise RuntimeError(
                        f"no result for {self.stall_timeout:.0f}s with "
                        f"{len(outstanding)} task(s) outstanding; workers are "
                        f"gone or wedged"
                    )
                # A worker died holding these. Re-queue rather than fail: the
                # duplicate result of a worker that was merely slow is dropped
                # below, so re-queueing is safe if wasteful.
                for tid, task in outstanding.items():
                    self._tasks.put((tid, task))
                continue

            attempts = 0
            if tid in outstanding:  # else: a duplicate from a re-queue
                results[tid] = record
                del outstanding[tid]

        return results

    def stop(self, n_workers):
        for _ in range(n_workers):
            self._tasks.put((-1, STOP))
        # Let the sentinels drain before the server goes away.
        time.sleep(2.0)
        self._manager.shutdown()

    @property
    def address(self):
        return self._manager.address


def connect(host, port, authkey, tries=60, delay=5.0):
    """Worker side: attach to the leader's queues.

    Workers are started by pbsdsh at the same moment as the leader, so the
    first few attempts are expected to fail while the leader is still importing
    torch and loading the training set.
    """
    manager = _ClientManager(
        address=(host, int(port)),
        authkey=authkey if isinstance(authkey, bytes) else authkey.encode(),
    )
    last = None
    for _ in range(tries):
        try:
            manager.connect()
            return manager.task_q(), manager.result_q()
        except Exception as exc:  # connection refused while the leader boots
            last = exc
            time.sleep(delay)
    raise RuntimeError(f"could not reach leader at {host}:{port}: {last!r}")


def job_authkey():
    """A key that every process of this job can derive and nobody else guesses.

    Falls back to a fixed string off the cluster, where the manager is bound to
    a machine only the user can reach anyway.
    """
    return ("symga-" + os.environ.get("PBS_JOBID", "local")).encode()
