"""Independent asset/fee runs, with progress displayed by the notebook process."""

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from queue import Empty
import multiprocessing
import time
from html import escape

from tqdm import tqdm


def _notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and (hasattr(shell, 'kernel') or 'IPKernelApp' in shell.config)
    except ImportError:
        return False


def _duration(seconds):
    if seconds is None:
        return '—'
    seconds = max(0, int(seconds))
    return f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'


class NotebookBar:
    """One row in a single HTML output; no terminal cursor or widget extension."""
    def __init__(self, panel, description, total):
        self.panel, self.description = panel, description
        self.n, self.total, self.postfix = 0, total, {}
        self.started = time.perf_counter()

    def reset(self, total):
        self.n, self.total, self.postfix = 0, total, {}
        self.started = time.perf_counter()

    def set_description(self, description):
        self.description = description

    def set_postfix(self, values=None, refresh=False, **kwargs):
        self.postfix = dict(values or {}) | kwargs

    def update(self, n=1):
        self.n += n
        self.panel.refresh()

    def close(self):
        self.panel.refresh(force=True)


class NotebookPanel:
    def __init__(self, descriptions, total, unit='episode'):
        from IPython.display import display, HTML
        self.bars = [NotebookBar(self, description, total) for description in descriptions]
        self.unit = 'эп.' if unit == 'episode' else unit
        self.rendered = 0.
        self.handle = display(HTML(self.html()), display_id=True)

    def html(self):
        rows = []
        for bar in self.bars:
            elapsed = time.perf_counter() - bar.started
            rate = bar.n / elapsed if elapsed > 0 else 0.
            eta = (bar.total - bar.n) / rate if rate > 0 else None
            percent = min(100., 100 * bar.n / max(1, bar.total))
            postfix = ' · '.join(f'{escape(str(k))}={v:.3f}' if isinstance(v, float)
                                 else f'{escape(str(k))}={escape(str(v))}' for k, v in bar.postfix.items())
            rows.append(f'<div style="margin:8px 0 14px"><div>{escape(bar.description)}</div>'
                        f'<progress value="{bar.n}" max="{max(1, bar.total)}" '
                        'style="width:100%;height:13px;accent-color:#342f87"></progress>'
                        f'<div style="font-size:12px">{bar.n:,}/{bar.total:,} · {percent:.1f}% · '
                        f'{_duration(elapsed)} · осталось {_duration(eta)} · {rate:.2f} {escape(self.unit)}/с'
                        f'{" · " + postfix if postfix else ""}</div></div>')
        return '<div style="max-width:950px;font-family:monospace">' + ''.join(rows) + '</div>'

    def refresh(self, force=False):
        if force or time.perf_counter() - self.rendered >= .25:
            from IPython.display import HTML
            self.handle.update(HTML(self.html()))
            self.rendered = time.perf_counter()


def progress_bars(descriptions, total=1, unit='episode'):
    if _notebook():
        return NotebookPanel(descriptions, total, unit=unit).bars
    return [tqdm(total=total, desc=description, position=i, unit=unit)
            for i, description in enumerate(descriptions)]


class RemoteBar:
    def __init__(self, queue, group, label, total):
        self.queue, self.group, self.label, self.total = queue, group, label, total
        self.n, self.postfix, self.sent, self.closed = 0, {}, 0., False
        self.send('start')

    def send(self, kind):
        self.queue.put((self.group, self.label, self.n, self.total, self.postfix, kind))
        self.sent = time.perf_counter()

    def set_postfix(self, refresh=False, **values):
        self.postfix = values

    def update(self, n=1):
        self.n += n
        if time.perf_counter() - self.sent >= .25:
            self.send('update')

    def close(self):
        if not self.closed:
            self.send('close')
            self.closed = True


class ProgressFactory:
    def __init__(self, queue, group):
        self.queue, self.group = queue, group

    def __call__(self, label, total):
        return RemoteBar(self.queue, self.group, label, total)


def _run(arguments):
    from clmm_rl.experiment import run
    generator, settings, job, queue, group = arguments
    return run(generator, **(settings | job), progress_factory=ProgressFactory(queue, group))


def run_groups(generator, jobs, *, workers=3, **settings):
    """Run asset/fee groups with separate outputs, random generators, models and optimizers."""
    from clmm_rl.experiment import run
    from clmm_rl import features
    jobs = list(jobs)
    if not jobs:
        return []
    if int(workers) != workers or workers < 1:
        raise ValueError('Training workers must be a positive integer.')
    outputs = [str(Path(job['output']).resolve()) for job in jobs]
    if len(set(outputs)) != len(outputs):
        raise ValueError('Parallel groups must have different output folders.')
    if workers == 1 or len(jobs) == 1:
        return [run(generator, **(settings | job)) for job in jobs]
    # Finish shared cache writes before workers start reading it.
    if settings.get('feature_groups', features.GROUPS):
        folder = settings.get('feature_cache') or Path(outputs[0]).parent / 'features'
        groups = ((job['asset'], job['fee_tier']) for job in jobs)
        features.prepare_groups(generator, groups, folder, options=settings.get('feature_options'),
                                workers=settings.get('feature_workers', 4), verbose=settings.get('verbose', True))
    from clmm_rl._compiled_env import environment
    environment()  # Compile once before spawning, avoiding concurrent builds.
    ctx = multiprocessing.get_context('spawn')
    bars = progress_bars([f"{j['asset']} · {j['fee_tier'] / 10000:g}% · waiting" for j in jobs])
    with ctx.Manager() as manager:
        queue = manager.Queue()
        executor = ProcessPoolExecutor(max_workers=min(int(workers), len(jobs)), mp_context=ctx)
        pending = {executor.submit(_run, (generator, settings, job, queue, i)): i for i, job in enumerate(jobs)}
        results = [None] * len(jobs)
        def update_bars():
            while True:
                try:
                    group, label, n, total, postfix, kind = queue.get_nowait()
                except Empty:
                    break
                bar, job = bars[group], jobs[group]
                if kind == 'start':
                    bar.reset(total=total)
                    bar.set_description(f"{job['asset']} · {job['fee_tier'] / 10000:g}% · {label}")
                bar.set_postfix(postfix, refresh=False)
                if kind == 'close':
                    bar.total = n
                bar.update(n - bar.n)
        try:
            while pending:
                finished, _ = wait(pending, timeout=.1, return_when=FIRST_COMPLETED)
                update_bars()
                for future in finished:
                    group = pending.pop(future)
                    results[group] = future.result()
                    cached = bars[group].n == 0
                    if cached:
                        bars[group].update(bars[group].total)
                    status = 'кэш загружен' if cached else 'готово'
                    bars[group].set_description(f"{jobs[group]['asset']} · {jobs[group]['fee_tier'] / 10000:g}% · {status}")
            update_bars()
        except BaseException:
            # Ctrl-C must stop our child runs, rather than leave training in the background.
            for process in list(executor._processes.values()):
                process.terminate()
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
        finally:
            for bar in bars:
                bar.close()
    return results
