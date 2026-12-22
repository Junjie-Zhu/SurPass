"""Rank-zero W&B logging; JSONL/checkpoints remain the local source of truth."""

from omegaconf import OmegaConf


class WandbLogger:
    def __init__(self):
        self.run = None
        self.log_every = 10

    def start(self, config, output, saved_id=None):
        options = config.get('wandb', {})
        if not options.get('enabled', False) or options.get('mode', 'online') == 'disabled':
            return
        self.log_every = int(options.get('log_every_steps', 10))
        if self.log_every < 1:
            raise ValueError('wandb.log_every_steps must be positive')
        try:
            import wandb
        except ImportError as error:
            raise RuntimeError('W&B logging requires pip install -e .; set wandb.enabled=false to disable') from error
        mode = options.get('mode', 'online')
        kwargs = {}
        # W&B offline runs cannot resume; create a separately syncable segment.
        if saved_id and mode == 'online':
            kwargs.update(id=saved_id, resume='must')
        self.run = wandb.init(project=options.get('project', 'SurPass'), entity=options.get('entity'),
                              name=options.get('name') or output.name, dir=str(output), mode=mode,
                              tags=list(options.get('tags', [])),
                              config=OmegaConf.to_container(config, resolve=True), **kwargs)
        self.run.define_metric('optimizer_step')
        self.run.define_metric('*', step_metric='optimizer_step')
        if saved_id and mode == 'offline':
            self.run.summary['resumed_from_wandb_run_id'] = saved_id

    @property
    def run_id(self):
        return self.run.id if self.run is not None else None

    def log(self, metrics, step):
        if self.run is not None:
            self.run.log({'optimizer_step': step, **metrics})

    def finish(self, exit_code=0):
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
            self.run = None
