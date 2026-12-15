"""YAML plus strict key=value overrides, without changing directories or global state."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf


def load_config(name, argv=None):
    parser = argparse.ArgumentParser(description=f"SurPass {name}: YAML configuration and key=value overrides")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs" / f"{name}.yaml")
    parser.add_argument("--print-config", action="store_true")
    parser.add_argument("overrides", nargs="*", help="For example: generative=beckmann train.batch_size=4")
    args = parser.parse_args(argv)
    config = OmegaConf.load(args.config)
    overrides = []
    method = config.get("generative")
    for override in args.overrides:
        if "=" not in override:
            parser.error(f"Expected key=value, got {override}")
        if override.startswith("generative="):
            if "generative" not in config:
                parser.error("The checkpoint selects the inference method; generative is a training setting")
            method = override.split("=", 1)[1]
        else:
            overrides.append(override)
    if isinstance(method, str):
        if method not in {"flow_matching", "beckmann"}:
            parser.error("generative must be flow_matching or beckmann")
        config.generative = OmegaConf.load(args.config.parent / "generative" / f"{method}.yaml")
    OmegaConf.set_struct(config, True)
    if 'data' in config and 'source_weights' in config.data:
        # Source names are user-defined; keep the rest of the recipe strict.
        OmegaConf.set_struct(config.data.source_weights, False)
    if 'auxiliary' in config:
        OmegaConf.set_struct(config.auxiliary, False)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(overrides))
    OmegaConf.resolve(config)
    if args.print_config:
        print(OmegaConf.to_yaml(config))
        parser.exit()
    return config
