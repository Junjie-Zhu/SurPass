"""Cache per-sequence PLM features for structure preparation or colon-separated FASTA.

Run once per sequence; long sequences are encoded in overlapping windows without
truncation. Multiple independent GPU jobs can use --shard / --num-shards.
"""

import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import torch
from src.utils.progress import tqdm

from src.data.sequence import read_fasta, sequence_key


def load_encoder(backend, model_name, device):
    if backend == "esm2":
        import esm
        model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        model = model.to(device).eval()
        converter = alphabet.get_batch_converter()

        @torch.no_grad()
        def encode(sequence):
            _, _, tokens = converter([("protein", sequence)])
            output = model(tokens.to(device), repr_layers=[model.num_layers], return_contacts=False)
            return output["representations"][model.num_layers][0, 1:len(sequence) + 1].float().cpu().numpy()

    else:
        # Current ESMC API, also used by the previous SurPass embedding pipeline.
        from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer
        model = EsmcForMaskedLM.from_pretrained(model_name, device=device).eval()
        tokenizer = EsmcTokenizer()

        @torch.no_grad()
        def encode(sequence):
            inputs = {k: v.to(device) for k, v in tokenizer([sequence], return_tensors="pt").items()}
            output = model(**inputs)
            hidden = getattr(output, "embeddings", None)
            if hidden is None:
                hidden = getattr(output, "last_hidden_state", None)
            if hidden is None:
                raise ValueError("ESMC output must provide embeddings or last_hidden_state")
            return hidden[0, 1:len(sequence) + 1].float().cpu().numpy()

    return encode


def encode_windowed(sequence, encode, window=1000, overlap=128):
    if window < 1 or not 0 <= overlap < window:
        raise ValueError("Require window > overlap >= 0")
    count = np.zeros(len(sequence), dtype=np.float32)
    combined = None
    for start in range(0, len(sequence), window - overlap):
        end = min(start + window, len(sequence))
        embedding = encode(sequence[start:end])
        if embedding.ndim != 2 or len(embedding) != end - start:
            raise ValueError("PLM residue count differs from the input sequence")
        if combined is None:
            combined = np.zeros((len(sequence), embedding.shape[1]), dtype=np.float32)
        combined[start:end] += embedding
        count[start:end] += 1
        if end == len(sequence):
            break
    result = combined / count[:, None]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite PLM output")
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument('--backend', default='e1')
    backend, rest = selection.parse_known_args(argv)
    if backend.backend == 'e1':
        from scripts.prepare_e1_embeddings import main as prepare_e1
        return prepare_e1(rest)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["esm2", "esmc"], default="esm2")
    parser.add_argument("--model", help="Default: esm2_t33_650M_UR50D or biohub/ESMC-6B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--window", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=128)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.num_shards or not 0 <= args.overlap < args.window:
        parser.error("Invalid shard or window settings")
    if args.backend == "esm2" and args.window > 1022:
        parser.error("Use --window <= 1022 for ESM2")
    model_name = args.model or ("esm2_t33_650M_UR50D" if args.backend == "esm2" else "biohub/ESMC-6B")
    args.output.mkdir(parents=True, exist_ok=True)
    recipe = {"backend": args.backend, "model": model_name, "window": args.window,
              "overlap": args.overlap, "dtype": "float16"}
    # Lock the metadata while concurrent GPU shards agree on the cache recipe.
    metadata = args.output / "embedding_config.json"
    with metadata.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        existing = handle.read()
        if existing:
            if json.loads(existing) != recipe:
                raise ValueError("Embedding directory contains another PLM/window recipe; choose a different directory")
        else:
            json.dump(recipe, handle, indent=2)
            handle.flush()
    sequences = {sequence_key(sequence): sequence for chains in read_fasta(args.fasta).values() for sequence in chains}
    assigned = sorted(sequences.items())[args.shard::args.num_shards]
    pending = [(key, sequence) for key, sequence in assigned if not (args.output / f"{key}.npy").exists()]
    if not pending:
        print("All assigned sequences already cached")
        return
    encode = load_encoder(args.backend, model_name, args.device)
    dimension = None
    for key, sequence in tqdm(pending, desc=f"Embedding shard {args.shard + 1}/{args.num_shards}"):
        embedding = encode_windowed(sequence, encode, args.window, args.overlap)
        dimension = embedding.shape[1]
        with np.errstate(over="raise", invalid="raise"):
            embedding = embedding.astype(np.float16)
        temporary = args.output / f"{key}.{args.shard}.tmp"
        with temporary.open("wb") as handle:
            np.save(handle, embedding, allow_pickle=False)
        temporary.replace(args.output / f"{key}.npy")
    print(f"Cached {len(pending)} sequences; set model.plm_dim={dimension}")


if __name__ == "__main__":
    main()
