#!/usr/bin/env python
from setuptools import find_packages, setup

setup(
    name="surpass-generative",
    version="0.2.0",
    description="Sequence-conditioned C-alpha flow matching and Beckmann maps.",
    author="junjie zhu",
    author_email="shiroyuki@sjtu.edu.cn",
    url="https://github.com/junjie-zhu/SurPass",
    python_requires=">=3.11",
    install_requires=[
        "numpy>=1.26",
        "omegaconf>=2.3",
        "torch>=2.5",
        "tqdm>=4.66",
    ],
    extras_require={"esm2": ["fair-esm>=2.0"], "esmc": ["esm>=3.4.1"], "test": ["pytest>=8"]},
    packages=find_packages(),
)
