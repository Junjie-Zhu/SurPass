"""Structure and sequence-only manifests with explicit, independently masked labels."""

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.cache import load_structure
from src.data.dataset import StructureDataset, inference_features
from src.data.sequence import clean_sequence


class MixedDataset(Dataset):
    """Optional extra manifests are empty until selected by the user.

    Structural crops keep positional labels aligned. Whole-chain PPI labels are
    masked if either labeled chain is cropped: a positive pair need not interact
    through every fragment. Sequence-only examples retain complete sequences.
    """
    def __init__(self, manifest, additional_manifests=(), sequence_max_length=2048, **kwargs):
        self.parts, self.rows = [], []
        self.sequence_max_length = sequence_max_length
        self.kwargs = kwargs
        for path in [manifest, *additional_manifests]:
            if not path:
                continue
            part = StructureDataset(path, **kwargs)
            self.parts.append(part)
            self.rows.extend((part, i) for i in range(len(part)))
        if not self.rows:
            raise ValueError('No training records')

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        for part in self.parts:
            part.set_epoch(epoch)

    def generation_sample(self, index, max_residues=512):
        part, row = self.rows[index]
        record = part.records[row]
        negative = any(label.get('label') == 0 for label in record.get('interactions', []))
        weight = float(record.get('structure_weight', float(bool(record.get('path')) and not negative)))
        if not record.get('path') or weight <= 0:
            return None
        return part.generation_sample(row, max_residues)

    def __getitem__(self, index):
        part, row = self.rows[index]
        record = part.records[row]
        structural = bool(record.get('path'))
        labels = record.get('interactions', [])
        negative = any(label.get('label') == 0 for label in labels)
        weight = float(record.get('structure_weight', float(structural and not negative)))
        if not np.isfinite(weight) or weight < 0 or (not structural and weight != 0):
            raise ValueError(f"{record['id']}: invalid structure_weight")
        if structural and weight > 0:
            sample = part[row]
            archive = load_structure(record, part.manifest.parent)
            sequences = archive['sequences'].tolist()
            original_chain = archive['chain_index']
            original_sequence_index = archive['sequence_index']
            complete = [set(original_sequence_index[original_chain == c].tolist())
                            == set(sample['sequence_index'][sample['chain_index'] == c].tolist())
                            for c in range(len(sequences))]
        else:
            if structural:
                sequences = load_structure(record, part.manifest.parent)['sequences'].tolist()
            else:
                sequences = [clean_sequence(s) for s in record['sequences']]
            if sum(map(len, sequences)) > self.sequence_max_length:
                raise ValueError(f"{record['id']}: sequence-only sample exceeds sequence_max_length; "
                                 'provide explicit domain sequences/labels rather than silently cropping a PPI')
            sample = inference_features(record['id'], sequences, self.kwargs.get('embedding_dir'),
                                        self.kwargs.get('plm_dim', 0))
            sample['coords'] = torch.zeros(len(sample['mask']), 3)
            complete = [True] * len(sequences)
        n = len(sample['mask'])
        sample['structure_weight'] = torch.tensor(weight)
        sample['source_kind'] = record.get('source_kind', 'structure' if structural else 'sequence')
        pairs, targets, weights = [], [], []
        for label in labels:
            a, b = label['chains']
            target, confidence = float(label['label']), float(label.get('weight', 1.))
            if a == b or min(a, b) < 0 or max(a, b) >= len(sequences):
                raise ValueError(f"{record['id']}: interactions require two distinct valid chain indices")
            if not 0 <= target <= 1 or not np.isfinite(confidence) or confidence < 0:
                raise ValueError('Interaction label/weight outside allowed range')
            pairs.append([a, b])
            targets.append(target)
            # Unresolved residues also make a structural chain incomplete for sequence supervision.
            fully_observed = all(int((sample['chain_index'] == c).sum()) == len(sequences[c]) for c in (a, b))
            weights.append(confidence if complete[a] and complete[b] and fully_observed else 0.)
        sample['interaction_pairs'] = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)
        sample['interaction_targets'] = torch.tensor(targets, dtype=torch.float32)
        sample['interaction_weights'] = torch.tensor(weights, dtype=torch.float32)
        for field in ('idr_labels', 'interface_labels'):
            annotation = record.get(field)
            values = torch.full((n,), float('nan'))
            if annotation is not None:
                if len(annotation) != len(sequences):
                    raise ValueError(f'{field} must have one list per chain')
                for c, (sequence, per_chain) in enumerate(zip(sequences, annotation)):
                    if per_chain is None:
                        continue
                    if len(per_chain) != len(sequence):
                        raise ValueError(f'{field} must align to the full chain sequence')
                    vector = torch.tensor([float('nan') if v is None else float(v) for v in per_chain])
                    if torch.isinf(vector).any() or ((vector[torch.isfinite(vector)] < 0) | (vector[torch.isfinite(vector)] > 1)).any():
                        raise ValueError(f'{field} labels must be in [0,1] or null')
                    selected = sample['chain_index'] == c
                    values[selected] = vector[sample['sequence_index'][selected]]
            sample[field] = values
        if weight == 0 and not (sample['interaction_weights'] > 0).any() and not any(
                torch.isfinite(sample[k]).any() for k in ('idr_labels', 'interface_labels')):
            raise ValueError(f"{record['id']}: no structure target or explicit usable annotations")
        return sample
