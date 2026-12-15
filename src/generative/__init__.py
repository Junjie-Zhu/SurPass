from src.generative.beckmann import BeckmannMap
from src.generative.flow_matching import FlowMatching


def build_generative(config, loss_config=None):
    config = dict(config)
    method = config.pop("name")
    constructors = {"flow_matching": FlowMatching, "beckmann": BeckmannMap}
    if method not in constructors:
        raise ValueError(f"Unknown generative method: {method}")
    return constructors[method](**config, loss_config=loss_config)
