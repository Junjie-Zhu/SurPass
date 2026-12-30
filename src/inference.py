"""Generate Cα structures from FASTA, using the checkpoint's model and objective."""

import json
import re
from pathlib import Path

import torch
import numpy as np
from src.utils.progress import tqdm

from src.data.collate import collate_samples
from src.data.dataset import inference_features
from src.data.sequence import read_fasta, embedding_recipe
from src.generative import build_generative
from src.model.surpass import SurPass
from src.utils.config import load_config
from src.utils.structure_io import write_ca
from src.utils.training import seed_everything, to_device, prepare_output_dir


def run(config):
    seed_everything(config.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device)
    if config.num_samples < 1 or config.batch_size < 1 or config.output_format not in {"cif", "pdb"}:
        raise ValueError("num_samples and batch_size must be positive; output_format must be cif or pdb")
    if not config.checkpoint:
        raise ValueError('Set checkpoint=/path/to/the/timestamped/training/run/last.pt')
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "surpass_ca_v3":
        raise ValueError("Expected an angstrom SurPass v3 checkpoint; legacy nm checkpoints require their original code")
    recipe = checkpoint["config"]
    if recipe['model']['plm_dim']:
        current_recipe = embedding_recipe(config.embedding_dir, recipe['data'].get('embedding_backend', 'e1'))
        if current_recipe != checkpoint.get('embedding_recipe'):
            raise ValueError('Inference embeddings must use the training embedding recipe')
    model_options = dict(recipe['model'])
    if recipe.get('coordinate_units') != 'angstrom':
        raise ValueError('Checkpoint coordinate_units must be angstrom')
    model_options.setdefault('coordinate_scale_angstrom', 16.0)
    if config.get('attention_backend') is not None:
        model_options['attention_backend'] = config.attention_backend
    model = SurPass(**model_options).to(device).eval()
    if not config.use_ema and "model" not in checkpoint:
        raise ValueError("EMA-only checkpoint. Set use_ema=true or use last.pt for online weights")
    model.load_state_dict(checkpoint["ema"] if config.use_ema else checkpoint["model"])
    method = build_generative(recipe["generative"])
    steps = config.steps if config.steps is not None else (1 if recipe["generative"]["name"] == "beckmann" else 100)
    sequences = read_fasta(config.fasta)
    output = prepare_output_dir(config)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    used_names = set()
    supervision = checkpoint.get('supervision', {})
    weights = recipe.get('auxiliary', {})
    quality_trained = bool(supervision.get('quality_labels', 0) and weights.get('quality', 0))
    trained = {key: bool(supervision.get(f'{key}_labels', 0) and weights.get('interaction' if key == 'interaction' else key, 0))
               for key in ('interaction', 'idr', 'interface')}
    for name, chains in tqdm(sequences.items(), desc="Generating systems"):
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        if safe_name in used_names:
            raise ValueError(f"FASTA identifiers collide as output filenames: {name}")
        used_names.add(safe_name)
        features = inference_features(name, chains, config.embedding_dir, recipe["model"]["plm_dim"])
        scores, contact_sum = [], None
        for start in range(0, config.num_samples, config.batch_size):
            batch = collate_samples([features] * min(config.batch_size, config.num_samples - start))
            batch = to_device(batch, device)
            coords_angstrom = method.sample(model, batch, steps=steps, generator=generator).float()
            readout = None
            if config.get('score_samples', True):
                with torch.no_grad():
                    readout = model(batch, mode='auxiliary', candidate_coords=coords_angstrom)
            if config.get('write_contact_maps', False):
                occupancy = (torch.cdist(coords_angstrom, coords_angstrom) < 8.0).sum(0).cpu().numpy()
                contact_sum = occupancy if contact_sum is None else contact_sum + occupancy
            coords = coords_angstrom.cpu().numpy()
            for sample, ca in enumerate(coords, start + 1):
                write_ca(output / safe_name / f"sample_{sample:04d}.{config.output_format}", chains, ca)
                if readout is not None:
                    i = sample - start - 1
                    score = {'sample': sample,
                             'ca_quality': readout['quality_logits'][i].sigmoid().cpu().tolist() if quality_trained else None,
                             'quality_status': 'uncalibrated_ca_lddt_prediction' if quality_trained else 'untrained',
                             'interaction_status': 'uncalibrated' if trained['interaction'] else 'untrained_no_labels',
                             'chain_pairs': [{'chains': [a, b], 'interaction_score': float(readout['interaction_logits'][i, a, b].sigmoid())
                                              if trained['interaction'] else None}
                                             for a in range(len(chains)) for b in range(a + 1, len(chains))]}
                    for task in ('idr', 'interface'):
                        if trained[task]:
                            score[f'{task}_score'] = readout[f'{task}_logits'][i].sigmoid().cpu().tolist()
                    scores.append(score)
        if scores:
            (output / safe_name / 'scores.json').write_text(json.dumps(scores, indent=2) + '\n')
        if contact_sum is not None:
            frequency = contact_sum.astype(np.float32) / config.num_samples
            cross = features['chain_index'][:, None] != features['chain_index'][None, :]
            np.savez_compressed(output / safe_name / 'ensemble_contacts.npz',
                                frequency=frequency, inter_chain_mask=cross.numpy(),
                                chain_index=features['chain_index'].numpy(), residue_index=features['residue_index'].numpy(),
                                cutoff_angstrom=np.asarray(8.0), num_samples=np.asarray(config.num_samples))
    metadata = {"checkpoint": str(Path(config.checkpoint).resolve()), "method": recipe["generative"],
                "seed": config.seed, "num_samples": config.num_samples, "steps": steps,
                "use_ema": config.use_ema, "systems": len(sequences), "coordinate_units": "angstrom",
                'attention_backend': model.attention_backend}
    (output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {len(sequences) * config.num_samples} Cα structures in {output}")


def main(argv=None):
    run(load_config("inference", argv))


if __name__ == "__main__":
    main()
