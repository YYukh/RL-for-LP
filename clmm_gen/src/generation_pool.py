"""Bounded process queues; workers and their prepared libraries survive between output shards."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


class TaskPool:
    def __init__(self, initialize, args, workers):
        self.initialize, self.args, self.workers = initialize, args, workers
        self.executor = None

    def __enter__(self):
        if self.workers == 1:
            self.initialize(*self.args)
        else:
            self.executor = ProcessPoolExecutor(max_workers=self.workers, mp_context=get_context('spawn'),
                                                initializer=self.initialize, initargs=self.args)
        return self

    def map(self, function, jobs):
        if self.executor is None:
            yield from map(function, jobs)
            return
        jobs, pending = iter(jobs), deque()
        for _ in range(4 * self.workers):
            job = next(jobs, None)
            if job is None:
                break
            pending.append(self.executor.submit(function, job))
        while pending:
            yield pending.popleft().result()
            job = next(jobs, None)
            if job is not None:
                pending.append(self.executor.submit(function, job))

    def __exit__(self, kind, *args):
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=kind is not None)
