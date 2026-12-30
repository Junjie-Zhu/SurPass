"""Quiet preparation with reusable workers and a total resident-memory budget."""

from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, wait as wait_futures, FIRST_COMPLETED
import ctypes
from functools import lru_cache
import logging
import json
import re
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import resource
import sys
import time
import warnings

from src.utils.progress import tqdm

GIB = 1024 ** 3
STRUCTURE_SUFFIXES = ('.pdb', '.ent', '.cif', '.mmcif', '.pdb.gz', '.ent.gz', '.cif.gz', '.mmcif.gz')


@contextmanager
def worker_thread_limits():
    names = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
    original = {key: os.environ.get(key) for key in names}
    try:
        os.environ.update(dict.fromkeys(names, '1'))
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def preprocessing_results(function, tasks, workers, pool=None):
    """Complete lightweight checks out of order with at most 2*workers queued."""
    if workers == 1:
        yield from map(function, tasks)
        return
    tasks = iter(tasks)
    executor = nullcontext(pool) if pool is not None else ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context('spawn'))
    with worker_thread_limits(), executor as pool:
        active = set()
        exhausted = False
        while active or not exhausted:
            while not exhausted and len(active) < 2 * workers:
                try:
                    task = next(tasks)
                except StopIteration:
                    exhausted = True
                else:
                    active.add(pool.submit(function, task))
            if active:
                done, active = wait_futures(active, return_when=FIRST_COMPLETED)
                for future in done:
                    yield future.result()


def _check_download_directory(task):
    directory, names = task
    remaining = set(names)
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name in remaining and entry.is_file():
                    remaining.remove(entry.name)
    except (FileNotFoundError, NotADirectoryError):
        pass
    return len(names), [str(Path(directory) / name) for name in sorted(remaining)]


def missing_selected_files(paths, workers):
    """One directory listing per PDB shard, rather than one stat per entry."""
    grouped = defaultdict(list)
    for path in paths:
        grouped[str(path.parent)].append(path.name)
    missing = []
    with tqdm(total=len(paths), desc='Checking selected downloads', unit='files') as progress:
        for count, absent in preprocessing_results(_check_download_directory, grouped.items(),
                                                   min(workers, len(grouped)) or 1):
            missing.extend(map(Path, absent))
            progress.update(count)
    return sorted(missing)


def _scan_structure_directory(directory):
    files, directories = [], []
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                directories.append(entry.path)
            elif entry.name.lower().endswith(STRUCTURE_SUFFIXES) and entry.is_file():
                files.append(entry.path)
    return files, directories


def discover_structure_files(root, workers):
    if not root.is_dir():
        return [root] if root.name.lower().endswith(STRUCTURE_SUFFIXES) and root.is_file() else []
    directories = deque([str(root)])
    files = []
    with worker_thread_limits(), ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context('spawn')) as pool, tqdm(
            desc='Discovering structure files', unit='dirs') as progress:
        # Feed newly discovered directories only after receiving the previous
        # batch; no recursive per-file stat, and no symlink directory cycles.
        while directories:
            batch = [directories.popleft() for _ in range(min(len(directories), 2 * workers))]
            for found, subdirs in preprocessing_results(_scan_structure_directory, batch,
                                                       min(workers, len(batch)), pool=pool):
                files.extend(found)
                directories.extend(subdirs)
                progress.update()
                progress.set_postfix(files=len(files), refresh=False)
    return sorted(map(Path, files))


@contextmanager
def quiet_parser():
    """Discard Python, logging and native output without buffering it in RAM."""
    disabled = logging.root.manager.disable
    saved = []
    sys.stdout.flush()
    sys.stderr.flush()
    with open(os.devnull, 'w') as sink, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        logging.disable(sys.maxsize)
        try:
            for fd in (1, 2):
                saved.append((fd, os.dup(fd)))
                os.dup2(sink.fileno(), fd)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            for fd, original in saved:
                os.dup2(original, fd)
                os.close(original)
            logging.disable(disabled)


def _mount_path(value):
    # /proc/self/mountinfo escapes whitespace and backslashes as octal codes.
    return re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)


def _cgroup_memory_limits(proc_root=Path('/proc')):
    """Resolve cgroup mounts, including nonstandard Slurm mounts and namespaces."""
    try:
        memberships = [line.split(':', 2) for line in (proc_root / 'self/cgroup').read_text().splitlines()]
        mounts = (proc_root / 'self/mountinfo').read_text().splitlines()
    except OSError:
        return []
    found = {}
    for line in mounts:
        try:
            left, right = line.split(' - ', 1)
            fields, filesystem = left.split(), right.split()
            kind = filesystem[0]
            if kind not in {'cgroup', 'cgroup2'}:
                continue
            if kind == 'cgroup' and 'memory' not in filesystem[2].split(','):
                continue
            mount_root, mount = Path(_mount_path(fields[3])), Path(_mount_path(fields[4]))
        except (ValueError, IndexError):
            continue
        for _, controllers, member in memberships:
            if (kind == 'cgroup2' and controllers) or (kind == 'cgroup' and 'memory' not in controllers.split(',')):
                continue
            member = Path(member)
            try:
                relative = member.relative_to(mount_root)
            except ValueError:
                # In a cgroup namespace membership is relative to the mounted
                # namespace root, not necessarily mountinfo's host-side root.
                relative = Path(str(member).lstrip('/'))
            node = mount / relative
            if node != mount and mount not in node.parents:
                continue
            while True:
                limit_file = node / ('memory.max' if kind == 'cgroup2' else 'memory.limit_in_bytes')
                try:
                    size = int(limit_file.read_text().strip())
                except (OSError, ValueError):
                    size = 0  # v2 "max" / v1 unlimited sentinel are not limits.
                if 0 < size < 2 ** 60:
                    found[str(limit_file)] = {
                        'source': kind, 'limit_gb': size / GIB, 'path': str(limit_file),
                        'cgroup_path': str(mount_root / node.relative_to(mount)),
                        'usage_path': str(node / ('memory.current' if kind == 'cgroup2' else 'memory.usage_in_bytes')),
                    }
                if node == mount:
                    break
                node = node.parent
    return list(found.values())


def detect_memory_limits(proc_root=Path('/proc')):
    limits = _cgroup_memory_limits(proc_root)
    job = os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOBID')
    if job:
        # A finite node/container cgroup is not evidence of a Slurm step limit.
        # Accounting-only Slurm installations may have no job cgroup at all.
        for row in limits:
            if not re.search(rf'(?<!\d){re.escape(job)}(?!\d)', row['cgroup_path']):
                row['source'] = 'node_cgroup'
    try:
        physical = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / GIB
        if physical > 0:
            limits.append({'source': 'node_ram', 'limit_gb': physical})
    except (ValueError, OSError):
        pass
    try:
        if os.environ.get('SLURM_MEM_PER_NODE'):
            size = float(os.environ['SLURM_MEM_PER_NODE']) / 1024
            if size > 0:
                limits.append({'source': 'SLURM_MEM_PER_NODE', 'limit_gb': size})
        elif os.environ.get('SLURM_MEM_PER_CPU'):
            cpus = int(re.match(r'\d+', os.environ['SLURM_CPUS_ON_NODE'])[0])
            size = float(os.environ['SLURM_MEM_PER_CPU']) * cpus / 1024
            if size > 0:
                limits.append({'source': 'SLURM_MEM_PER_CPU', 'limit_gb': size})
    except (KeyError, ValueError, TypeError):
        pass
    return limits


def memory_budget_gb(explicit=None, detected=None):
    """Prefer the actual job/step limit; never infer a Slurm budget from node RAM."""
    limits = detect_memory_limits() if detected is None else detected
    allocated = [row['limit_gb'] for row in limits if row['source'] not in {'node_ram', 'node_cgroup'}]
    if explicit is not None:
        if allocated and explicit > min(allocated):
            raise ValueError(f'Requested memory budget {explicit:g} GiB exceeds detected job/step limit '
                             f'{min(allocated):g} GiB; use at most {min(allocated) * .75:g} GiB for headroom')
        return explicit
    cgroup_limits = [row for row in limits if row['source'] in {'cgroup', 'cgroup2'}]
    if not cgroup_limits and (os.environ.get('SLURM_JOB_ID') or os.environ.get('SLURM_JOBID')
                             or os.environ.get('SLURM_STEP_ID')):
        raise ValueError('Slurm job detected but its job/step cgroup memory limit could not be read. '
                         'Set --memory-budget-gb from the job allocation; node RAM is not the job limit.')
    return .75 * min((row['limit_gb'] for row in limits), default=32.)


def _cgroup_usage_mb(limits):
    candidates = sorted((row for row in limits if 'usage_path' in row and row['source'] != 'node_cgroup'),
                        key=lambda row: (row['limit_gb'], -len(Path(row['usage_path']).parts)))
    for row in candidates:
        if row['limit_gb'] != candidates[0]['limit_gb']:
            break
        try:
            size = int(Path(row['usage_path']).read_text().strip())
            if size >= 0:
                return size / 1024 ** 2
        except (OSError, ValueError):
            pass
    return None


def peak_rss_mb():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 ** 2 if sys.platform == 'darwin' else 1024)


@lru_cache(maxsize=1)
def _mac_memory_reader():
    reader = ctypes.CDLL('/usr/lib/libproc.dylib').proc_pidinfo
    reader.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
    reader.restype = ctypes.c_int
    return reader


def process_memory_mb(pids):
    """Current RSS for the coordinator and workers, without an extra dependency.

    Linux reads procfs; macOS uses libproc directly. Shared pages
    can be counted more than once, so summed RSS is conservative for shared RAM.
    """
    if sys.platform.startswith('linux'):
        usage = {}
        for pid in pids:
            try:
                pages = int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                usage[pid] = pages * os.sysconf('SC_PAGE_SIZE') / 1024 ** 2
            except (OSError, ValueError, IndexError):
                pass  # A worker may have exited between sampling and reading.
        return usage
    if sys.platform == 'darwin':
        # Darwin sys/proc_info.h: PROC_PIDTASKINFO=4, struct proc_taskinfo
        # is 96 bytes, with uint64_t pti_resident_size at byte offset 8.
        reader, usage = _mac_memory_reader(), {}
        for pid in pids:
            buffer = ctypes.create_string_buffer(96)
            if reader(pid, 4, 0, buffer, 96) == 96:
                usage[pid] = ctypes.c_uint64.from_buffer(buffer, 8).value / 1024 ** 2
        return usage
    raise RuntimeError('Total RSS monitoring requires Linux procfs or macOS libproc')


def _prepare_worker(connection):
    """Import once, then prepare many entries in the same process."""
    from scripts.prepare_dataset import prepare_one
    count = 0
    try:
        while True:
            try:
                task = connection.recv()
            except EOFError:
                break
            if task is None:
                break
            started = time.monotonic()
            count += 1
            before_mb = process_memory_mb([os.getpid()]).get(os.getpid())
            result = prepare_one(task)
            after_mb = process_memory_mb([os.getpid()]).get(os.getpid())
            connection.send((result, {'source': task[1], 'pid': os.getpid(),
                                      'worker_task_number': count, 'peak_rss_mb': peak_rss_mb(),
                                      'rss_before_mb': before_mb, 'rss_after_mb': after_mb,
                                      'elapsed_seconds': time.monotonic() - started}))
    finally:
        connection.close()


def preparation_results(tasks, workers, budget_gb, memory_limits=None, diagnostics_path=None):
    """Schedule by cgroup-charged usage or RSS, with no per-worker cap.

    Reuse workers and keep only bounded task metadata in flight. Under pressure,
    release idle workers first. If active work still exceeds the total budget,
    terminate the largest resident worker and retry its file alone after draining
    other active work. A file exceeding the total budget on its solo retry is
    reported as a concrete failure. Memory sampling is best effort, not an OS
    allocation limit; leave headroom below the job allocation for sudden spikes.
    """
    context = mp.get_context('spawn')
    tasks = iter(tasks)
    memory_limits = detect_memory_limits() if memory_limits is None else memory_limits
    runtime_log = Path(diagnostics_path).open('w') if diagnostics_path is not None else None
    processes, active = {}, {}
    idle, retries = deque(), deque()
    pending = None
    exhausted = draining = finished = False
    last_sample = 0.
    usage, total_mb, peak_total_mb = {}, 0., 0.
    rss_total_mb = peak_rss_total_mb = 0.
    accounting = 'rss'
    last_record, started = 0., time.monotonic()
    budget_mb = budget_gb * 1024
    coordinator = os.getpid()

    def sample(force=False):
        nonlocal last_sample, usage, total_mb, peak_total_mb
        nonlocal rss_total_mb, peak_rss_total_mb, accounting, last_record
        now = time.monotonic()
        if force or now - last_sample >= .2:
            usage = process_memory_mb([coordinator, *(p.pid for p in processes.values())])
            if coordinator not in usage:
                raise RuntimeError('Cannot measure coordinator RSS; total-memory scheduling requires RSS readings')
            rss_total_mb = sum(usage.values())
            charged_mb = _cgroup_usage_mb(memory_limits)
            accounting = 'cgroup' if charged_mb is not None else 'rss'
            total_mb = charged_mb if charged_mb is not None else rss_total_mb
            peak_total_mb = max(peak_total_mb, total_mb)
            peak_rss_total_mb = max(peak_rss_total_mb, rss_total_mb)
            last_sample = now
            if runtime_log is not None and now - last_record >= 1.:
                rows = [{'pid': process.pid, 'rss_mb': usage.get(process.pid),
                         'source': active[conn][0][1] if conn in active else None}
                        for conn, process in processes.items()]
                runtime_log.write(json.dumps({'elapsed_seconds': now - started,
                    'memory_accounting': accounting, 'accounted_memory_mb': total_mb,
                    'total_rss_mb': rss_total_mb, 'coordinator_rss_mb': usage[coordinator],
                    'budget_gb': budget_gb, 'active_workers': len(active), 'workers': rows}) + '\n')
                runtime_log.flush()
                last_record = now

    def retire(connection, terminate=False):
        nonlocal last_sample
        process = processes.pop(connection)
        if terminate and process.is_alive():
            process.terminate()
        elif not terminate:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                pass
        process.join(timeout=2)
        if process.is_alive():
            process.kill()
            process.join()
        connection.close()
        process.close()
        last_sample = 0.

    def collect(connection):
        task, retried = active.pop(connection)
        try:
            result, metrics = connection.recv()
        except EOFError:
            process = processes[connection]
            process.join()
            result = ([], {}, {'source': task[1], 'error': f'WorkerExit: exit code {process.exitcode}'}, [])
            metrics = {'source': task[1], 'pid': process.pid, 'exitcode': process.exitcode}
            retire(connection, terminate=True)
        else:
            idle.append(connection)
        return result, {**metrics, 'memory_retries': int(retried), 'total_rss_mb': rss_total_mb,
                        'total_peak_rss_mb': peak_rss_total_mb, 'memory_accounting': accounting,
                        'accounted_memory_mb': total_mb, 'peak_accounted_memory_mb': peak_total_mb, 'active_workers': len(active),
                        'pool_workers': len(processes)}

    try:
        while not exhausted or pending is not None or active or retries:
            # Consume completed work before deciding whether a memory-heavy
            # process is still active; an idle cache can simply be evicted.
            if active:
                for connection in wait(active, timeout=0):
                    yield collect(connection)
            sample()
            # Releasing idle parser caches does not discard in-progress files.
            while total_mb > budget_mb and idle:
                connection = max(idle, key=lambda conn: usage.get(processes[conn].pid, 0.))
                idle.remove(connection)
                retire(connection)
                sample(force=True)
            if total_mb > budget_mb:
                if not active:
                    raise RuntimeError(f'Memory usage {total_mb:.0f} MiB exceeds total memory budget '
                                       f'{budget_mb:.0f} MiB with no preparation workers running '
                                       f'(accounting: {accounting})')
                draining = True
                connection = max(active, key=lambda conn: usage.get(processes[conn].pid, 0.))
                task, retried = active.pop(connection)
                pid = processes[connection].pid
                retire(connection, terminate=True)
                if retried:
                    error = {'source': task[1], 'error': 'MemoryBudgetExceeded: '
                             f'total memory ({accounting}) {total_mb:.0f} MiB exceeds {budget_mb:.0f} MiB during solo retry'}
                    yield ([], {}, error, []), {'source': task[1], 'pid': pid, 'memory_retries': 1,
                                               'total_rss_mb': rss_total_mb, 'total_peak_rss_mb': peak_rss_total_mb,
                                               'memory_accounting': accounting, 'accounted_memory_mb': total_mb,
                                               'peak_accounted_memory_mb': peak_total_mb,
                                               'stage': 'memory_guard'}
                else:
                    retries.append(task)
                sample(force=True)
                continue
            if pending is None and not exhausted:
                try:
                    pending = next(tasks)
                except StopIteration:
                    exhausted = True
            if draining and not active and not retries:
                draining = False
            dispatch = None
            if draining:
                if not active and retries:
                    dispatch = retries.popleft(), True
            elif pending is not None and len(active) < workers:
                dispatch, pending = (pending, False), None
            if dispatch is not None:
                if idle:
                    connection = idle.popleft()
                else:
                    connection, child = context.Pipe()
                    process = context.Process(target=_prepare_worker, args=(child,))
                    try:
                        with worker_thread_limits():
                            process.start()
                    finally:
                        child.close()
                    processes[connection] = process
                try:
                    connection.send(dispatch[0])
                except (BrokenPipeError, OSError):
                    retire(connection, terminate=True)
                    if dispatch[1]:
                        retries.appendleft(dispatch[0])
                    else:
                        pending = dispatch[0]
                    continue
                active[connection] = dispatch
                continue
            if not active:
                continue
            for connection in wait(active, timeout=.2):
                yield collect(connection)
        finished = True
    finally:
        if not finished:
            for process in processes.values():
                if process.is_alive():
                    process.terminate()
        for connection in list(processes):
            retire(connection, terminate=not finished)
        if runtime_log is not None:
            runtime_log.close()
