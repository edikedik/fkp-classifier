"""Base DeepGO modules: residual/MLP blocks and ELEmbeddings loss functions.

Adapted from the deepgo2 repository to avoid external dependencies.
"""

import math

import torch as th
from torch import nn


class Residual(nn.Module):
    """Residual layer computing ``x + fn(x)``.

    Parameters
    ----------
    fn
        Module whose output shape matches its input.
    """

    def __init__(self, fn: nn.Module) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Apply the residual connection.

        Parameters
        ----------
        x
            Input of shape ``(B, D)``.

        Returns
        -------
        out
            ``x + fn(x)``, same shape as ``x``.
        """
        return x + self.fn(x)


class MLPBlock(nn.Module):
    """Linear layer followed by activation, optional layer norm and optional dropout.

    Parameters
    ----------
    in_features
        Input dimension.
    out_features
        Output dimension.
    bias
        Add a bias term to the linear layer.
    layer_norm
        Apply ``nn.LayerNorm`` after the activation.
    dropout
        Dropout probability; ``0`` disables dropout.
    activation
        Activation module class, instantiated without arguments.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        layer_norm: bool = True,
        dropout: float = 0.1,
        activation: type[nn.Module] = nn.ReLU,
    ) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias)
        self.activation = activation()
        self.layer_norm = nn.LayerNorm(out_features) if layer_norm else None
        self.dropout = nn.Dropout(dropout) if dropout else None

    def forward(self, x: th.Tensor) -> th.Tensor:
        """Apply linear, activation, layer norm and dropout in order.

        Parameters
        ----------
        x
            Input of shape ``(B, in_features)``.

        Returns
        -------
        out
            Output of shape ``(B, out_features)``.
        """
        x = self.activation(self.linear(x))
        if self.layer_norm:
            x = self.layer_norm(x)
        if self.dropout:
            x = self.dropout(x)
        return x


class BaseDeepGOModel(nn.Module):
    """Base DeepGO model holding GO class/relation embeddings and ELEmbeddings losses.

    GO classes are embedded as n-balls (center and radius). Subclasses implement ``forward``.

    Parameters
    ----------
    input_length
        Protein feature dimension; unused here, consumed by subclasses.
    nb_gos
        Number of predicted GO classes.
    nb_zero_gos
        Number of additional (zero-shot) GO classes that occur only in axioms.
    nb_rels
        Number of ontology relations; one extra relation (``hasFunction``) is appended.
    device
        Unused; buffers follow the module on ``.to(device)``.
    hidden_dim
        Unused.
    embed_dim
        Dimension of GO class and relation embeddings.
    margin
        Margin applied in the embedding losses.

    Attributes
    ----------
    go_embed
        Class centers, ``(nb_gos + nb_zero_gos, embed_dim)``.
    go_rad
        Class radii, ``(nb_gos + nb_zero_gos, 1)``.
    rel_embed
        Relation embeddings, ``(nb_rels + 1, embed_dim)``.
    hasFuncIndex
        Index of the ``hasFunction`` relation (buffer).
    all_gos
        Indices ``0..nb_gos - 1`` of the predicted classes (buffer).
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
        super().__init__()
        self.nb_gos = nb_gos
        self.nb_zero_gos = nb_zero_gos
        self.nb_rels = nb_rels
        self.embed_dim = embed_dim
        self.margin = margin

        # Embedding layer for all classes in GO
        self.go_embed = nn.Embedding(nb_gos + nb_zero_gos, embed_dim)
        self.go_norm = nn.BatchNorm1d(embed_dim)

        # Initialize embedding layers
        k = math.sqrt(1 / embed_dim)
        nn.init.uniform_(self.go_embed.weight, -k, k)

        self.go_rad = nn.Embedding(nb_gos + nb_zero_gos, 1)
        nn.init.uniform_(self.go_rad.weight, -k, k)

        self.rel_embed = nn.Embedding(nb_rels + 1, embed_dim)
        nn.init.uniform_(self.rel_embed.weight, -k, k)

        # Register buffers for device-aware tensors
        # These will automatically move with the model when .to(device) is called
        self.register_buffer("hasFuncIndex", th.LongTensor([nb_rels]))
        self.register_buffer("all_gos", th.arange(self.nb_gos))

    def forward(self, features: th.Tensor) -> th.Tensor:
        """Compute GO class scores for protein features; implemented by subclasses.

        Parameters
        ----------
        features
            Protein features of shape ``(B, input_length)``.

        Returns
        -------
        scores
            Scores of shape ``(B, nb_gos)``.

        Raises
        ------
        NotImplementedError
            Always, in the base class.
        """
        raise NotImplementedError

    def el_loss(
        self, go_normal_forms: tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]
    ) -> th.Tensor:
        """Compute the ELEmbeddings loss over GO axioms.

        Parameters
        ----------
        go_normal_forms
            Index tensors ``nf1, nf2, nf3, nf4`` of shapes ``(n, 2)``, ``(n, 3)``, ``(n, 3)``
            and ``(n, 3)``. Empty ``nf2``-``nf4`` are skipped.

        Returns
        -------
        loss
            Scalar sum of the normal-form losses.
        """
        nf1, nf2, nf3, nf4 = go_normal_forms
        loss = self.nf1_loss(nf1)
        if len(nf2):
            loss += self.nf2_loss(nf2)
        if len(nf3):
            loss += self.nf3_loss(nf3)
        if len(nf4):
            loss += self.nf4_loss(nf4)
        return loss

    def class_dist(self, data: th.Tensor) -> th.Tensor:
        """Compute the signed distance between two n-balls.

        Parameters
        ----------
        data
            Class index pairs ``(C, D)`` of shape ``(n, 2)``.

        Returns
        -------
        dist
            ``||c - d|| + r_c - r_d`` of shape ``(n, 1)``.
        """
        c = self.go_norm(self.go_embed(data[:, 0]))
        d = self.go_norm(self.go_embed(data[:, 1]))
        rc = th.abs(self.go_rad(data[:, 0]))
        rd = th.abs(self.go_rad(data[:, 1]))
        dist = th.linalg.norm(c - d, dim=1, keepdim=True) + rc - rd
        return dist

    def nf1_loss(self, data: th.Tensor) -> th.Tensor:
        """Compute the first normal form (C subClassOf D) loss.

        Parameters
        ----------
        data
            Class index pairs ``(C, D)`` of shape ``(n, 2)``.

        Returns
        -------
        loss
            Scalar loss.
        """
        pos_dist = self.class_dist(data)
        loss = th.mean(th.relu(pos_dist - self.margin))
        return loss

    def nf2_loss(self, data: th.Tensor) -> th.Tensor:
        """Compute the second normal form (C and D subClassOf E) loss.

        Parameters
        ----------
        data
            Class indices ``(C, D, E)`` of shape ``(n, 3)``.

        Returns
        -------
        loss
            Scalar loss.
        """
        c = self.go_norm(self.go_embed(data[:, 0]))
        d = self.go_norm(self.go_embed(data[:, 1]))
        e = self.go_norm(self.go_embed(data[:, 2]))
        rc = th.abs(self.go_rad(data[:, 0]))
        rd = th.abs(self.go_rad(data[:, 1]))
        # re = th.abs(self.go_rad(data[:, 2]))

        sr = rc + rd
        dst = th.linalg.norm(c - d, dim=1, keepdim=True)
        dst2 = th.linalg.norm(e - c, dim=1, keepdim=True)
        dst3 = th.linalg.norm(e - d, dim=1, keepdim=True)
        loss = th.mean(
            th.relu(dst - sr - self.margin)
            + th.relu(dst2 - rc - self.margin)
            + th.relu(dst3 - rd - self.margin)
        )
        return loss

    def nf3_loss(self, data: th.Tensor) -> th.Tensor:
        """Compute the third normal form (R some C subClassOf D) loss.

        Parameters
        ----------
        data
            Indices ``(R, C, D)`` of shape ``(n, 3)``.

        Returns
        -------
        loss
            Scalar loss.
        """
        rE = self.rel_embed(data[:, 0])
        c = self.go_norm(self.go_embed(data[:, 1]))
        d = self.go_norm(self.go_embed(data[:, 2]))
        rc = th.abs(self.go_rad(data[:, 1]))
        rd = th.abs(self.go_rad(data[:, 2]))

        rSomeC = c + rE
        euc = th.linalg.norm(rSomeC - d, dim=1, keepdim=True)
        loss = th.mean(th.relu(euc + rc - rd - self.margin))
        return loss

    def nf4_loss(self, data: th.Tensor) -> th.Tensor:
        """Compute the fourth normal form (C subClassOf R some D) loss.

        Parameters
        ----------
        data
            Indices ``(C, R, D)`` of shape ``(n, 3)``.

        Returns
        -------
        loss
            Scalar loss.
        """
        c = self.go_norm(self.go_embed(data[:, 0]))
        rE = self.rel_embed(data[:, 1])
        d = self.go_norm(self.go_embed(data[:, 2]))

        rc = th.abs(self.go_rad(data[:, 1]))
        rd = th.abs(self.go_rad(data[:, 2]))
        sr = rc + rd
        # c should intersect with d + r
        rSomeD = d + rE
        dst = th.linalg.norm(c - rSomeD, dim=1, keepdim=True)
        loss = th.mean(th.relu(dst - sr - self.margin))
        return loss
