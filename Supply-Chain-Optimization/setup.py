"""
setup.py — Package configuration for the Multi-Agent Supply Chain
Optimization System.

This makes ``src/`` importable as an installable package so that all
components can use absolute imports (``from src.logger import logger``)
regardless of where the script is invoked from.

Install in editable/dev mode:
    pip install -e .
"""

from pathlib import Path
from setuptools import find_packages, setup

# Read the long description from README if it exists
_here = Path(__file__).parent
readme = (_here / "README.md").read_text(encoding="utf-8") if (_here / "README.md").exists() else ""

setup(
    name="supply-chain-optimization",
    version="0.1.0",
    author="MLOps Team",
    description="Multi-Agent Supply Chain Optimization System",
    long_description=readme,
    long_description_content_type="text/markdown",
    packages=find_packages(),  # auto-discovers src/ and subpackages
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
    ],
)
