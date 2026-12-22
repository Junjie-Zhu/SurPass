import json
import logging
import os
import sys
import time
import warnings

import numpy as np
import pytest

from scripts import prepare_dataset as prep
from src.data import preparation
from src.data.quality import check_entry_size, EntryTooLarge
from src.utils.structure_io import write_ca


def make_tasks(tmp_path, counts):
    output = tmp_path / 'prepared'
    (output / 'structures').mkdir(parents=True)
    limits = dict(max_entry_residues=10000, max_entry_atoms=100000, max_file_mb=64,
                  min_sequence_length=20, max_sequence_length=2048)
    tasks = []
    for i, count in enumerate(counts):
        path = tmp_path / f'{i}.cif'
        write_ca(path, ['A' * count], np.arange(count * 3).reshape(count, 3))
        tasks.append((str(path), path.name, str(output), False, 'legacy', 'first', 'npy', False, [], limits))
    return tasks, output


def report_worker(connection):
    count = 0
    while True:
        task = connection.recv()
        if task is None:
            break
        if task[1] == '1.cif':
            os._exit(9)
        start = time.monotonic()
        time.sleep(.1)
        count += 1
        connection.send((([], {}, None, []), {'source': task[1], 'pid': os.getpid(),
                                            'worker_task_number': count,
                                            'start': start, 'end': time.monotonic()}))
    connection.close()


def slow_worker(connection):
    while True:
        task = connection.recv()
        if task is None:
            break
        time.sleep(.3)
        connection.send((([], {}, None, []), {'source': task[1], 'pid': os.getpid()}))
    connection.close()


def test_quiet_parser_discards_warning_logging_print_and_native_output(capfd):
    before = logging.root.manager.disable
    with pytest.raises(ValueError, match='concrete failure'):
        with preparation.quiet_parser():
            print('parser noise')
            print('stderr noise', file=sys.stderr)
            os.write(2, b'native error noise\n')
            logging.error('recoverable error noise')
            warnings.warn('warning noise')
            raise ValueError('concrete failure')
    assert capfd.readouterr() == ('', '')
    assert logging.root.manager.disable == before
    print('restored')
    assert capfd.readouterr().out == 'restored\n'


def test_quiet_preparation_keeps_recovered_structure_but_reports_real_failure(tmp_path, monkeypatch, capfd):
    tasks, _ = make_tasks(tmp_path, [20])
    original = prep.read_structure
    def noisy(*args):
        logging.error('Error resolving arginine naming ambiguity. Returning original atom array.')
        os.write(2, b'parser noise\n')
        return original(*args)
    monkeypatch.setattr(prep, 'read_structure', noisy)
    rows, seqs, error, _ = prep.prepare_one(tasks[0])
    assert rows and seqs and error is None
    assert capfd.readouterr() == ('', '')
    def broken(*args):
        raise ValueError('broken structure')
    monkeypatch.setattr(prep, 'read_structure', broken)
    assert prep.prepare_one(tasks[0])[2]['error'] == 'ValueError: broken structure'


def test_reusable_workers_save_caches_and_amortize_imports(tmp_path):
    tasks, output = make_tasks(tmp_path, [20] * 10)
    results = list(preparation.preparation_results(tasks, 2, 8))
    assert len({metrics['pid'] for _, metrics in results}) <= 2
    assert max(metrics['worker_task_number'] for _, metrics in results) >= 5
    assert all(result[0] and result[2] is None for result, _ in results)
    assert all(metrics['peak_rss_mb'] > 0 for _, metrics in results)
    assert len(list((output / 'structures').glob('*.npy'))) == 10


def test_worker_death_is_reported_and_other_files_complete(tmp_path, monkeypatch):
    tasks, _ = make_tasks(tmp_path, [20] * 5)
    monkeypatch.setattr(preparation, '_prepare_worker', report_worker)
    results = list(preparation.preparation_results(tasks, 2, 8))
    errors = [result[2] for result, _ in results if result[2]]
    assert errors == [{'source': '1.cif', 'error': 'WorkerExit: exit code 9'}]
    assert len(results) == 5


def test_total_memory_pressure_retries_interrupted_files_alone(tmp_path, monkeypatch):
    tasks, _ = make_tasks(tmp_path, [20] * 5)
    monkeypatch.setattr(preparation, '_prepare_worker', slow_worker)
    # Each worker fits alone; two workers together exceed the total budget.
    monkeypatch.setattr(preparation, 'process_memory_mb', lambda pids: {
        pid: 1. if pid == os.getpid() else 20. for pid in pids})
    results = list(preparation.preparation_results(tasks, 2, .03))
    assert len(results) == 5
    assert all(result[2] is None for result, _ in results)
    assert any(metrics['memory_retries'] == 1 for _, metrics in results)
    assert all(metrics['total_peak_rss_mb'] <= 41. for _, metrics in results)


def test_file_exceeding_total_budget_even_alone_is_reported(tmp_path, monkeypatch):
    tasks, _ = make_tasks(tmp_path, [20])
    monkeypatch.setattr(preparation, '_prepare_worker', slow_worker)
    monkeypatch.setattr(preparation, 'process_memory_mb', lambda pids: {
        pid: 1. if pid == os.getpid() else 40. for pid in pids})
    results = list(preparation.preparation_results(tasks, 2, .03))
    assert len(results) == 1
    result, metrics = results[0]
    assert result[2]['error'].startswith('MemoryBudgetExceeded:')
    assert metrics['memory_retries'] == 1


def test_all_assemblies_are_counted_together(tmp_path):
    make_tasks(tmp_path, [20])
    path = tmp_path / '0.cif'
    with path.open('a') as handle:
        handle.write('\nloop_\n_pdbx_struct_assembly_gen.assembly_id\n'
                     '_pdbx_struct_assembly_gen.oper_expression\n_pdbx_struct_assembly_gen.asym_id_list\n'
                     "1 '(1-2)' C1\n2 '(1-2)' C1\n#\n")
    assert check_entry_size(path, 'first')['atoms'] == 40
    assert check_entry_size(path, 'all')['atoms'] == 80
    with pytest.raises(EntryTooLarge, match='assemblies_too_large'):
        check_entry_size(path, 'all', max_entry_atoms=60)


def test_slurm_budget_and_memory_validation(monkeypatch, tmp_path):
    monkeypatch.setenv('SLURM_MEM_PER_NODE', '4096')
    assert preparation.memory_budget_gb() <= 3.
    assert preparation.memory_budget_gb(2) == 2
    with pytest.raises(ValueError, match='exceeds detected job/step limit'):
        preparation.memory_budget_gb(12)
    tasks, _ = make_tasks(tmp_path, [20])
    with pytest.raises(SystemExit):
        prep.main(['--input', str(tmp_path), '--output', str(tmp_path / 'out'), '--memory-budget-gb', 'nan'])
    usage = preparation.process_memory_mb([os.getpid()])
    assert usage[os.getpid()] > 0


def test_selected_download_check_uses_parallel_shard_listings(tmp_path, capsys):
    first, second = tmp_path / 'ab', tmp_path / 'cd'
    first.mkdir()
    second.mkdir()
    present = first / '1abc.cif.gz'
    present.write_bytes(b'present')
    directory = first / '2abc.cif.gz'
    directory.mkdir()
    linked = second / '3cde.cif.gz'
    linked.symlink_to(present)
    broken = second / '4cde.cif.gz'
    broken.symlink_to(tmp_path / 'absent')
    missing = second / '5cde.cif.gz'
    absent_shard = tmp_path / 'ef' / '6efg.cif.gz'
    paths = [present, directory, linked, broken, missing, absent_shard]
    assert preparation.missing_selected_files(paths, 2) == sorted([directory, broken, missing, absent_shard])
    assert 'Checking selected downloads' in capsys.readouterr().err


def test_parallel_discovery_recurses_filters_and_avoids_symlink_cycles(tmp_path, capsys):
    expected = []
    for subdir in ('one', 'two', 'one/nested'):
        directory = tmp_path / subdir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'model.CIF'
        path.write_text('data_test\n')
        expected.append(path)
        (directory / 'notes.txt').write_text('ignored')
    (tmp_path / 'cycle').symlink_to(tmp_path, target_is_directory=True)
    assert preparation.discover_structure_files(tmp_path, 2) == sorted(expected)
    assert 'Discovering structure files' in capsys.readouterr().err


def test_force_skips_old_manifest_and_reports_startup_progress(tmp_path, capsys):
    tasks, output = make_tasks(tmp_path, [20])
    (output / 'manifest.jsonl').write_text('invalid old manifest: must not parse with --force\n')
    prep.main(['--input', tasks[0][0], '--output', str(output), '--structure-backend', 'legacy',
               '--workers', '1', '--preprocess-workers', '1', '--force',
               '--max-active-atoms', '1', '--max-active-residues', '1', '--worker-memory-gb', '.001'])
    captured = capsys.readouterr()
    assert 'Checking structure sizes' not in captured.err
    assert 'Preparing protein Cα' in captured.err
    assert 'Reading existing manifest' not in captured.err
    summary = json.loads((output / 'preparation_summary.json').read_text())
    assert summary['retained_models'] == 1
    assert summary['worker_memory_gb'] is None
    assert summary['linux_address_space_cap'] is False


def test_coordinator_alone_exceeding_total_budget_is_explicit(tmp_path, monkeypatch):
    tasks, _ = make_tasks(tmp_path, [20])
    monkeypatch.setattr(preparation, 'process_memory_mb', lambda pids: {os.getpid(): 100.})
    with pytest.raises(RuntimeError, match='Memory usage.*exceeds total memory budget'):
        list(preparation.preparation_results(tasks, 4, .05))


def make_cgroup_proc(tmp_path, membership, mount_root, mount, kind='cgroup2'):
    proc = tmp_path / 'proc'
    (proc / 'self').mkdir(parents=True)
    (proc / 'self/cgroup').write_text(membership + '\n')
    escaped = str(mount).replace(' ', r'\040')
    tail = 'cgroup memory rw,memory' if kind == 'cgroup' else 'cgroup2 cgroup rw'
    (proc / 'self/mountinfo').write_text(f'10 1 0:44 {mount_root} {escaped} rw - {tail}\n')
    return proc


def test_custom_slurm_cgroup_mount_finds_128_gib_step_below_600_gib_job(tmp_path, monkeypatch):
    mount = tmp_path / 'custom mounts' / 'memory'
    step = mount / 'job_1460918' / 'step_0'
    step.mkdir(parents=True)
    (step / 'memory.limit_in_bytes').write_text(str(128 * preparation.GIB))
    (step / 'memory.usage_in_bytes').write_text(str(120 * preparation.GIB))
    (step.parent / 'memory.limit_in_bytes').write_text(str(600 * preparation.GIB))
    proc = make_cgroup_proc(tmp_path, '7:memory:/slurm/job_1460918/step_0', '/slurm', mount, 'cgroup')
    limits = preparation._cgroup_memory_limits(proc)
    detected = limits + [{'source': 'node_ram', 'limit_gb': 768.},
                         {'source': 'SLURM_MEM_PER_NODE', 'limit_gb': 600.}]
    assert preparation.memory_budget_gb(detected=detected) == 96.
    assert preparation._cgroup_usage_mb(limits) == 120 * 1024
    with pytest.raises(ValueError, match='exceeds detected job/step limit 128 GiB'):
        preparation.memory_budget_gb(566.178, detected=detected)
    assert any(row['path'] == str(step / 'memory.limit_in_bytes') for row in limits)


def test_cgroup_v2_parent_limit_applies_to_unlimited_step(tmp_path):
    mount = tmp_path / 'unified'
    step = mount / 'job' / 'step'
    step.mkdir(parents=True)
    (step / 'memory.max').write_text('max')
    (step.parent / 'memory.max').write_text(str(128 * preparation.GIB))
    (step.parent / 'memory.current').write_text(str(64 * preparation.GIB))
    (mount / 'memory.max').write_text(str(768 * preparation.GIB))
    proc = make_cgroup_proc(tmp_path, '0::/job/step', '/', mount)
    limits = preparation._cgroup_memory_limits(proc)
    assert preparation.memory_budget_gb(detected=limits) == 96.
    assert preparation._cgroup_usage_mb(limits) == 64 * 1024


def test_cgroup_namespace_root_maps_to_mount_root(tmp_path):
    mount = tmp_path / 'namespace'
    mount.mkdir()
    (mount / 'memory.max').write_text(str(128 * preparation.GIB))
    # The host-side root differs from namespace-relative membership '/'.
    proc = make_cgroup_proc(tmp_path, '0::/', '/host/slurm/job_1460918/step_0', mount)
    assert preparation.memory_budget_gb(detected=preparation._cgroup_memory_limits(proc)) == 96.


def test_slurm_with_unknown_allocation_cannot_use_node_ram_as_job_limit(monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '1460918')
    detected = [{'source': 'node_ram', 'limit_gb': 754.904}]
    with pytest.raises(ValueError, match='node RAM is not the job limit'):
        preparation.memory_budget_gb(detected=detected)
    assert preparation.memory_budget_gb(96., detected=detected) == 96.


def test_cgroup_accounting_avoids_shared_rss_overcount_and_persists_runtime(tmp_path, monkeypatch):
    tasks, output = make_tasks(tmp_path, [20] * 3)
    usage = tmp_path / 'memory.current'
    usage.write_text(str(10 * 1024 ** 2))
    limits = [{'source': 'cgroup2', 'limit_gb': 1., 'usage_path': str(usage)}]
    monkeypatch.setattr(preparation, '_prepare_worker', slow_worker)
    monkeypatch.setattr(preparation, 'process_memory_mb', lambda pids: {
        pid: 1. if pid == os.getpid() else 40. for pid in pids})
    runtime = output / 'preparation_runtime.jsonl'
    results = list(preparation.preparation_results(tasks, 2, .03, memory_limits=limits, diagnostics_path=runtime))
    assert len(results) == 3
    assert all(result[2] is None for result, _ in results)
    assert all(metrics['memory_retries'] == 0 for _, metrics in results)
    assert all(metrics['memory_accounting'] == 'cgroup' for _, metrics in results)
    assert all(metrics['peak_accounted_memory_mb'] == 10. for _, metrics in results)
    assert max(metrics['total_peak_rss_mb'] for _, metrics in results) > 30.
    snapshots = [json.loads(line) for line in runtime.read_text().splitlines()]
    assert snapshots and snapshots[0]['accounted_memory_mb'] == 10.
    assert snapshots[0]['memory_accounting'] == 'cgroup'


def test_finite_node_cgroup_is_not_a_slurm_step_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '1460918')
    monkeypatch.delenv('SLURM_MEM_PER_NODE', raising=False)
    monkeypatch.delenv('SLURM_MEM_PER_CPU', raising=False)
    mount = tmp_path / 'node_cgroup'
    mount.mkdir()
    (mount / 'memory.max').write_text(str(768 * preparation.GIB))
    (mount / 'memory.current').write_text(str(500 * preparation.GIB))
    proc = make_cgroup_proc(tmp_path, '0::/', '/', mount)
    limits = preparation.detect_memory_limits(proc)
    assert any(row['source'] == 'node_cgroup' for row in limits)
    with pytest.raises(ValueError, match='job/step cgroup memory limit could not be read'):
        preparation.memory_budget_gb(detected=limits)
    assert preparation.memory_budget_gb(96., detected=limits) == 96.
    assert preparation._cgroup_usage_mb(limits) is None
