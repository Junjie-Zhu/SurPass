"""Generate Cα structures from FASTA, using the checkpoint's model and objective."""

import json
import re
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.data.collate import collate_samples
from src.data.dataset import inference_features
from src.data.sequence import read_fasta
from src.generative import build_generative
from src.model.surpass import SurPass
from src.utils.config import load_config
from src.utils.structure_io import write_ca
from src.utils.training import seed_everything, to_device


def run(config):
    seed_everything(config.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if config.device == "auto" else config.device)
    if config.num_samples < 1 or config.batch_size < 1 or config.output_format not in {"cif", "pdb"}:
        raise ValueError("num_samples and batch_size must be positive; output_format must be cif or pdb")
    checkpoint = torch.load(config.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "surpass_ca_v1":
        raise ValueError("Expected a generative SurPass checkpoint (legacy PPI checkpoints are incompatible)")
    recipe = checkpoint["config"]
    model = SurPass(**recipe["model"]).to(device).eval()
    model.load_state_dict(checkpoint["ema"] if config.use_ema else checkpoint["model"])
    method = build_generative(recipe["generative"])
    steps = config.steps if config.steps is not None else (1 if recipe["generative"]["name"] == "beckmann" else 100)
    sequences = read_fasta(config.fasta)
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device=device).manual_seed(config.seed)
    used_names = set()
    for name, chains in tqdm(sequences.items(), desc="Generating systems"):
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", name)
        if safe_name in used_names:
            raise ValueError(f"FASTA identifiers collide as output filenames: {name}")
        used_names.add(safe_name)
        features = inference_features(name, chains, config.embedding_dir, recipe["model"]["plm_dim"])
        for start in range(0, config.num_samples, config.batch_size):
            batch = collate_samples([features] * min(config.batch_size, config.num_samples - start))
            batch = to_device(batch, device)
            coords = method.sample(model, batch, steps=steps, generator=generator).float().cpu().numpy() * 10
            for sample, ca in enumerate(coords, start + 1):
                write_ca(output / safe_name / f"sample_{sample:04d}.{config.output_format}", chains, ca)
    metadata = {"checkpoint": str(Path(config.checkpoint).resolve()), "method": recipe["generative"],
                "seed": config.seed, "num_samples": config.num_samples, "steps": steps,
                "use_ema": config.use_ema, "systems": len(sequences), "coordinate_units": "angstrom"}
    (output / "generation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Generated {len(sequences) * config.num_samples} Cα structures in {output}")


def main(argv=None):
    run(load_config("inference", argv))


if __name__ == "__main__":
    main()
