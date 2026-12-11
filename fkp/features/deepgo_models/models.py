"""DeepGO inference models adapted from the deepgo2 repository.

Only models that don't require DGL are included: ``DeepGOGATModel`` is excluded to avoid the
``dgl.nn.GATConv`` dependency.
"""

import torch as th
from torch import nn

from .base import BaseDeepGOModel, MLPBlock, Residual


class DeepGOModel(BaseDeepGOModel):
    """DeepGO model scoring GO classes against a projected protein embedding.

    The protein features pass through an MLP into the GO embedding space and are scored against
    each class as ``hasFunction some <class>``.

    Parameters
    ----------
    input_length
        Protein feature dimension (e.g., 2560 for ESM2-3B).
    nb_gos
        Number of predicted GO classes.
    nb_zero_gos
        Number of additional (zero-shot) GO classes that occur only in axioms.
    nb_rels
        Number of ontology relations.
    device
        Unused; buffers follow the module on ``.to(device)``.
    hidden_dim
        Unused.
    embed_dim
        Dimension of GO class and relation embeddings.
    margin
        Margin applied in the embedding losses.
    """

    def __init__(
        self,
        input_length: int,
        nb_gos: int,
        nb_zero_gos: int,
        nb_rels: int,
        device: str | th.device,
        hidden_dim: int = 2560,
        embed_dim: int = 2560,
        margin: float = 0.1,
    ) -> None:
        super().__init__(
            input_length, nb_gos, nb_zero_gos, nb_rels, device, hidden_dim, embed_dim, margin
        )
        # MLP Layers to project the input protein
        net = []
        net.append(MLPBlock(input_length, embed_dim))
        net.append(Residual(MLPBlock(embed_dim, embed_dim)))
        self.net = nn.Sequential(*net)

    def forward(self, features: th.Tensor) -> th.Tensor:
        """Predict GO class probabilities.

        Parameters
        ----------
        features
            Protein features of shape ``(B, input_length)``.

        Returns
        -------
        logits
            Sigmoid scores of shape ``(B, nb_gos)``.
        """
        x = self.net(features)
        go_embed = self.go_embed(self.all_gos)
        hasFunc = self.rel_embed(self.hasFuncIndex)
        hasFuncGO = go_embed + hasFunc
        go_rad = th.abs(self.go_rad(self.all_gos).view(1, -1))
        x = th.matmul(x, hasFuncGO.T) + go_rad
        logits = th.sigmoid(x)
        return logits

    def forward_nf4(self, features: th.Tensor) -> th.Tensor:
        """Score GO classes with the fourth normal form (C subClassOf hasFunction some D).

        Parameters
        ----------
        features
            Protein features of shape ``(B, input_length)``.

        Returns
        -------
        logits
            Margin-shifted distances to each class ball, shape ``(B, nb_gos)``; lower is closer.
        """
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
    """Baseline MLP mapping protein features directly to GO class probabilities.

    Each hidden size adds an ``MLPBlock`` followed by a residual ``MLPBlock``; a linear layer
    with sigmoid produces the output.

    Parameters
    ----------
    input_length
        Protein feature dimension.
    nb_gos
        Number of predicted GO classes.
    device
        Unused.
    nodes
        Hidden layer sizes; defaults to ``[1024]``.
    """

    def __init__(
        self,
        input_length: int,
        nb_gos: int,
        device: str | th.device,
        nodes: list[int] | None = None,
    ) -> None:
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

    def forward(self, features: th.Tensor) -> th.Tensor:
        """Predict GO class probabilities.

        Parameters
        ----------
        features
            Protein features of shape ``(B, input_length)``.

        Returns
        -------
        probabilities
            Sigmoid scores of shape ``(B, nb_gos)``.
        """
        return self.net(features)
