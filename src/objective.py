"""Training entry point: plain structural losses by default, annotations only by opt-in."""

from torch import nn

from src.losses.annotations import AnnotatedObjective, ca_lddt


class TrainingObjective(nn.Module):
    def __init__(self, network, method, auxiliary=None):
        super().__init__()
        self.network, self.method = network, method
        self.annotation_objective = AnnotatedObjective(network, method, auxiliary) if any((auxiliary or {}).values()) else None

    def forward(self, batch):
        if self.annotation_objective is not None:
            return self.annotation_objective(batch)
        if 'structure_weight' in batch and not (batch['structure_weight'] > 0).all():
            raise ValueError('Plain structural training requires only positive-weight structure targets')
        return self.method.loss(self.network, batch)
