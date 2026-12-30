"""Keep terminal progress bars out of Slurm logs."""

import os

from tqdm.auto import tqdm as _tqdm


def tqdm(*args, **kwargs):
    if any(os.environ.get(key) for key in ('SLURM_JOB_ID', 'SLURM_JOBID', 'SLURM_STEP_ID')):
        kwargs['disable'] = True
    return _tqdm(*args, **kwargs)
