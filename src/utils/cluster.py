"""Core-count detection that is honest under PBS.

On umbriel, PBS advertises 32 schedulable ``ncpus`` per node but does not use
cpusets, so the OS exposes all 64 logical cores to every job.
``multiprocessing.cpu_count()`` and ``os.sched_getaffinity()`` therefore both
report 64 no matter how many cores were actually requested: an ``ncpus=8`` job
that sizes its pool from ``cpu_count() - 1`` starts 63 workers on 8 cores'
worth of allocation. It does not crash and PBS does not kill it -- it just
thrashes and quietly multiplies wall-clock.

``$NCPUS`` is the only truthful signal inside a PBS job (``$PBS_NCPUS`` is
empty on this cluster), so it wins whenever it is set.
"""

import os
from typing import Optional


def available_cores(reserve: int = 0, default: Optional[int] = None) -> int:
    """Cores this process may actually use.

    Args:
        reserve: cores to leave free, e.g. 1 to keep the parent responsive.
            Ignored inside a PBS job, where the allocation is already exclusive
            and giving one back only wastes it.
        default: fallback when nothing can be determined; ``None`` means use
            the OS count.

    Returns:
        At least 1.
    """
    for var in ("NCPUS", "PBS_NCPUS"):
        value = os.environ.get(var, "")
        if value.isdigit() and int(value) > 0:
            return max(1, int(value))

    limits = []
    try:
        limits.append(len(os.sched_getaffinity(0)))
    except AttributeError:  # not Linux
        pass
    cpu_count = os.cpu_count()
    if cpu_count:
        limits.append(cpu_count)
    if default is not None:
        limits.append(default)

    return max(1, (min(limits) if limits else 1) - reserve)


def in_pbs_job() -> bool:
    """True when running under a PBS job rather than interactively."""
    return bool(os.environ.get("PBS_JOBID"))
