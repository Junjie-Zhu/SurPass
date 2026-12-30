from io import StringIO

import pytest

from src.utils.progress import tqdm


@pytest.mark.parametrize('job_key', ['SLURM_JOB_ID', 'SLURM_JOBID', 'SLURM_STEP_ID', None])
@pytest.mark.parametrize('rank', [0, 1])
def test_progress_visibility(monkeypatch, job_key, rank):
    for key in ('SLURM_JOB_ID', 'SLURM_JOBID', 'SLURM_STEP_ID'):
        monkeypatch.delenv(key, raising=False)
    if job_key:
        monkeypatch.setenv(job_key, '1234')
    stream = StringIO()
    assert list(tqdm(range(2), file=stream, disable=rank != 0)) == [0, 1]
    assert bool(stream.getvalue()) == (job_key is None and rank == 0)
