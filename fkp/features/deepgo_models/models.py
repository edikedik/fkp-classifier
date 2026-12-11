"""
DeepGO model implementations for inference.

Adapted from deepgo2 repository. Only includes models that don't require DGL.
The DeepGOGATModel has been excluded to avoid dgl.nn.GATConv dependency.
"""

import torch as th
from torch import nn

from .base import BaseDeepGOModel, MLPBlock, Residual


class DeepGOModel(BaseDeepGOModel):
    """DeepGO model with ElEmbeddings loss functions."""

    def __init__(
        self,
        input_length,
        nb_gos,
        nb_zero_gos,
        nb_rels,
        device,
        hidden_dim: int = 2560,
        embed_dim: int = 2560,
        margin: float = 0.1,
    ):
        super().__init__(
            input_length, nb_gos, nb_zero_gos, nb_rels, device, hidden_dim, embed_dim, margin
        )
        # MLP Layers to project the input protein
        net = []
        net.append(MLPBlock(input_length, embed_dim))
        net.append(Residual(MLPBlock(embed_dim, embed_dim)))
        self.net = nn.Sequential(*net)

    def forward(self, features):
        """Forward pass of the DeepGO Model."""
        x = self.net(features)
        go_embed = self.go_embed(self.all_gos)
        hasFunc = self.rel_embed(self.hasFuncIndex)
        hasFuncGO = go_embed + hasFunc
        go_rad = th.abs(self.go_rad(self.all_gos).view(1, -1))
        x = th.matmul(x, hasFuncGO.T) + go_rad
        logits = th.sigmoid(x)
        return logits

    def forward_nf4(self, features):
        """Forward pass with Normal Form four."""
        x = self.net(features)
        go_embed = self.go_embed(self.all_gos)
        hasFunc = self.rel_embed(self.hasFuncIndex)
        hasFuncGO = go_embed + hasFunc
        go_rad = th.abs(self.go_rad(self.all_gos).view(1, -1))
        x = x.unsqueeze(dim=1).expand(-1, self.nb_gos, -1)
        dst = th.linalg.norm(x - hasFuncGO, dim=2)
        logits = th.relu(dst - go_rad - self.margin)
        return logits


class MLPModel(nn.Module):
    """Baseline MLP model with two fully connected layers with residual connection."""

    def __init__(self, input_length, nb_gos, device, nodes: list[int] | None = None):
        super().__init__()
        if nodes is None:
            nodes = [1024]
        self.nb_gos = nb_gos
        net = []
        for hidden_dim in nodes:
            net.append(MLPBlock(input_length, hidden_dim))
            net.append(Residual(MLPBlock(hidden_dim, hidden_dim)))
            input_length = hidden_dim
        net.append(nn.Linear(input_length, nb_gos))
        net.append(nn.Sigmoid())
        self.net = nn.Sequential(*net)

    def forward(self, features):
        return self.net(features)
