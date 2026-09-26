#!/usr/bin/env python3
"""One restart-evaluation worker of a distributed QSA search.

Started by pbsdsh on every chunk of the tuning job (see
pbs/hyperopt_qsa_dist.pbs), one per core, and torn down when the leader puts its
sentinels on the queue. Unlike scripts/ga_worker.py it evaluates in-process:
QSA reads no configuration from the environment at import time, and every task
carries its full parameter dict, so one process serves every trial.

Usage (the launcher does this; it is not meant to be run by hand):

    python scripts/qsa_worker.py <leader-host> <port>
"""

import os
import sys
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import dist_pool  # noqa: E402
from hyperopt_qsa import evaluate_task  # noqa: E402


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
            record = evaluate_task(task)
        except Exception as exc:
            # The leader fails the trial on any error record; it must never wait
            # forever for a task this worker has given up on.
            traceback.print_exc()
            record = {"error": repr(exc)}
        results.put((tid, record))


if __name__ == "__main__":
    main()
