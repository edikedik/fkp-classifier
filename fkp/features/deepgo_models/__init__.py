"""
Local copy of DeepGO model components to avoid DGL dependency.

This package contains only the inference-required components from the DeepGO
repository, excluding GATConv-based models that require DGL.
"""

from .base import BaseDeepGOModel, MLPBlock, Residual
from .models import DeepGOModel, MLPModel
from .utils import NAMESPACES, Ontology, load_normal_forms

__all__ = [
    "BaseDeepGOModel",
    "DeepGOModel",
    "MLPBlock",
    "MLPModel",
    "NAMESPACES",
    "Ontology",
    "Residual",
    "load_normal_forms",
]
