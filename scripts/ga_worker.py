#!/usr/bin/env python3
"""One graph-evaluation worker of a distributed GA search.

Started by pbsdsh on every chunk of the tuning job (see pbs/hyperopt_ga.pbs),
several per chunk, and torn down when the leader puts its sentinels on the
queue. Each worker occupies ISLANDS cores while it holds a task, because
``islands()`` opens its own pool.

The task is evaluated in a fresh child rather than in this process. The GA reads
its parameters from the environment at import time (see
src/genetic_algorithm/params.py), so a process that has imported the GA modules
is pinned to one configuration for the rest of its life -- and this worker
outlives many configurations. A one-shot ProcessPoolExecutor per task costs a
spawn (about a second) against a graph that takes minutes, and buys the
guarantee that the environment is set before the first GA import. The child is
not daemonic, so it may open the island pool.

Usage (the launcher does this; it is not meant to be run by hand):

    python scripts/ga_worker.py <leader-host> <port>
"""

import multiprocessing
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import dist_pool  # noqa: E402
from hyperopt_ga import _init_worker, evaluate_graph  # noqa: E402


def run_one(task):
    with ProcessPoolExecutor(
        max_workers=1,
        initializer=_init_worker,
        initargs=(task["env"],),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        return pool.submit(
            evaluate_graph, task["path"], task["index"], task["seed"], task["metric"]
        ).result()


def main():
    host, port = sys.argv[1], sys.argv[2]
    tasks, results = dist_pool.connect(host, port, dist_pool.job_authkey())
    tag = f"{os.uname().nodename}/{os.getpid()}"
    print(f"[{tag}] attached to {host}:{port}", flush=True)

    while True:
        tid, task = tasks.get()
        if task == dist_pool.STOP:
            print(f"[{tag}] stopping", flush=True)
            return
        try:
            record = run_one(task)
        except Exception as exc:
            # The leader fails the trial on any error record; it must never wait
            # forever for a task this worker has given up on.
            traceback.print_exc()
            record = {
                "path": task["path"],
                "index": task["index"],
                "error": repr(exc),
            }
        results.put((tid, record))


if __name__ == "__main__":
    main()
