import json

import numpy as np
import pytest
import torch

from scripts.prepare_dataset import main as prepare
from scripts.split_dataset import main as split
from src.inference import run as infer
from src.train import run as train
from src.utils.config import load_config
from src.utils.structure_io import write_ca


def tiny_config(root, method):
    return load_config("train", [f"generative={method}", "device=cpu", f"output_dir={root}/run",
        f"data.train_manifest={root}/data/train.jsonl", f"data.val_manifest={root}/data/val.jsonl",
        "timestamp_output=false", "wandb.enabled=false", "data.num_workers=0", "data.crop_size=8", "model.plm_dim=0", "model.token_dim=32",
        "model.num_heads=4", "model.num_layers=1", "model.condition_dim=16", "model.time_dim=8",
        "model.index_dim=8", "model.distance_bins=8", "model.num_registers=1", "train.epochs=1",
        "train.batch_size=1", "train.accumulate_grad_batches=2", "train.precision=float32", "optimizer.warmup_steps=0"])


@pytest.mark.parametrize('method,remove_rigid', [('flow_matching', False), ('beckmann', False), ('beckmann', True)])
def test_prepare_train_resume_and_fasta_inference(tmp_path, method, remove_rigid):
    raw = tmp_path / "raw"
    raw.mkdir()
    for i, sequences in enumerate([["ACDE", "FGHI"], ["KLMNP"], ["QRSTVW"], ["WYACD"], ["AAAAA"]]):
        write_ca(raw / f"{i}.cif", sequences, np.random.default_rng(i).normal(size=(sum(map(len, sequences)), 3)) * 10)
    prepare(["--input", str(raw), "--output", str(tmp_path / "data"), "--workers", "1", "--structure-backend", "legacy", "--min-sequence-length", "1"])
    split(["--manifest", str(tmp_path / "data" / "manifest.jsonl"), "--val-fraction", "0.25"])
    config = tiny_config(tmp_path, method)
    if method == 'beckmann':
        config.generative.remove_transport_rigid_motion = remove_rigid
    train(config)
    summary = json.loads((tmp_path / 'run' / 'dataset_summary.json').read_text())
    assert summary['train']['records'] == 3 and summary['validation']['records'] == 1
    assert not summary['embedding']['enabled']
    assert summary['batching']['nominal_global_batch_size'] == 2
    assert summary['batching']['optimizer_steps_per_epoch'] == 2
    first = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    if method == 'beckmann':
        assert first['config']['generative']['remove_transport_rigid_motion'] is remove_rigid
    assert first["epoch"] == 0 and first["global_step"] == 2
    config.resume = str(tmp_path / "run" / "last.pt")
    config.train.epochs = 2
    train(config)
    resumed = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    assert resumed["epoch"] == 1 and resumed["global_step"] == 4
    # A resumed run must agree with the same two epochs trained continuously.
    config.resume = None
    config.output_dir = str(tmp_path / "continuous")
    train(config)
    continuous = torch.load(tmp_path / "continuous" / "last.pt", weights_only=False)
    for name in resumed["model"]:
        torch.testing.assert_close(resumed["model"][name], continuous["model"][name], rtol=0, atol=0)
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">mono\nACDE\n>three_chains\nACDE:FGH:IKL\n")
    inference = load_config("inference", [f"checkpoint={tmp_path}/run/last.pt", f"fasta={fasta}",
        f"output_dir={tmp_path}/samples", "timestamp_output=false", "device=cpu", "num_samples=3", "batch_size=2",
        f"steps={1 if method == 'beckmann' else 3}", 'write_contact_maps=true', 'attention_backend=sdpa'])
    infer(inference)
    snapshot = tmp_path / "run" / "epoch_0002.pt"
    slim = torch.load(snapshot, weights_only=False)
    assert not {"model", "optimizer", "scheduler", "rng_states"} & slim.keys()
    assert snapshot.stat().st_size < (tmp_path / "run" / "last.pt").stat().st_size / 2
    for name in resumed["ema"]:
        torch.testing.assert_close(slim["ema"][name], resumed["ema"][name], rtol=0, atol=0)
    inference.checkpoint = str(snapshot)
    inference.fasta = str(tmp_path / "data" / "test.fasta")
    inference.output_dir = str(tmp_path / "held_out")
    inference.steps = 4
    infer(inference)
    assert len(list((tmp_path / "held_out").rglob("*.cif"))) == 3
    inference.use_ema = False
    with pytest.raises(ValueError, match="EMA-only"):
        infer(inference)
    config.resume = str(snapshot)
    with pytest.raises(ValueError, match="last.pt"):
        train(config)
    paths = sorted((tmp_path / "samples").rglob("*.cif"))
    assert len(paths) == 6
    maps = list((tmp_path / 'samples').rglob('ensemble_contacts.npz'))
    assert len(maps) == 2
    with np.load(maps[0]) as archive:
        assert archive['num_samples'] == 3
        assert np.all((archive['frequency'] >= 0) & (archive['frequency'] <= 1))
    scores = list((tmp_path / 'samples').rglob('scores.json'))
    assert len(scores) == 2
    assert json.loads(scores[0].read_text())[0]['interaction_status'] == 'untrained_no_labels'
    assert json.loads((tmp_path / "samples" / "generation.json").read_text())["method"]["name"] == method
    assert json.loads((tmp_path / 'samples' / 'generation.json').read_text())['attention_backend'] == 'sdpa'


def test_config_rejects_misspelled_override():
    with pytest.raises(Exception, match="batchsize"):
        load_config("train", ["train.batchsize=4"])
