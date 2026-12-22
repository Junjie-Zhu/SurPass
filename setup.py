#!/usr/bin/env python
from setuptools import find_packages, setup

setup(
    name="surpass-generative",
    version="0.4.0",
    description="Sequence-conditioned C-alpha flow matching and Beckmann maps.",
    author="junjie zhu",
    author_email="shiroyuki@sjtu.edu.cn",
    url="https://github.com/junjie-zhu/SurPass",
    python_requires=">=3.12",
    install_requires=[
        "numpy>=1.26",
        "omegaconf>=2.3",
        "torch>=2.5",
        "tqdm>=4.66",
        "wandb>=0.19,<1",
    ],
    extras_require={
        "structure": ["atomworks==3.1.2"],
        "e1": ["E1 @ git+https://github.com/Profluent-AI/E1@219c7c7a3a803b8552ae6a44ce6dd24f133fefbd"],
        "esm2": ["fair-esm>=2.0"], "esmc": ["esm>=3.4.1"], "test": ["pytest>=8"]},
    packages=find_packages(),
)
