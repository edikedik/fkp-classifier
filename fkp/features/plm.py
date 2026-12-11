"""Unified interface for protein language model (PLM) embeddings.

Wraps ESM, ANKH3, DPLM2 and Profluent E1, extracting per-residue embeddings for full
sequences or for domains within (windowed) parent sequences.
"""

from __future__ import annotations

import gzip
import hashlib
import warnings
from abc import ABCMeta, abstractmethod
from collections import abc
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from pathlib import Path
from typing import Any, Literal, Self

import torch
from loguru import logger
from more_itertools import constrained_batches
from tqdm import tqdm


class PLMType(StrEnum):
    """Supported PLM model types."""

    ESM = "esm"
    ANKH3 = "ankh3"
    DPLM2 = "dplm2"
    PROFLUENT = "profluent"


@dataclass
class DomainInput:
    """Input data for domain embedding extraction.

    Attributes
    ----------
    seq
        The full parent sequence (possibly windowed).
    domain_start
        Start position (0-based) of domain in seq.
    domain_end
        End position (0-based, exclusive) of domain in seq.
    has_siblings
        True when another DomainInput shares the same windowed sequence (i.e.
        the parent protein has multiple detected domains).  When True, domain
        boundaries are included in the cache filename to prevent collisions.
    """

    seq: str
    domain_start: int
    domain_end: int
    has_siblings: bool = False

    @property
    def seq_hash(self) -> str:
        """Return a short hash of the windowed parent sequence."""
        return hashlib.sha256(self.seq.encode("utf-8")).hexdigest()[:16]

    @property
    def filename(self) -> str:
        """Return the filename for saving/loading cached embeddings.

        For single-domain parents the legacy ``{seq_hash}.pt.gz`` name is used
        so that existing caches remain valid.  For multi-domain parents
        ``{seq_hash}_{domain_start}_{domain_end}.pt.gz`` is used to avoid
        different domains colliding on the same cache file.
        """
        if self.has_siblings:
            return f"{self.seq_hash}_{self.domain_start}_{self.domain_end}.pt.gz"
        return f"{self.seq_hash}.pt.gz"

    @classmethod
    def make_windowed(
        cls, full_seq: str, domain_start: int, domain_end: int, max_len: int
    ) -> Self:
        """Window a full sequence around the provided domain boundaries.

        Namely, find domain center, take ``max_len // 2`` flanks around it and adjust start/end
        coordinates to be 0-based and correspond to the windowed sequence.

        Parameters
        ----------
        full_seq
            Full sequence string.
        domain_start
            Domain start position, 0-based.
        domain_end
            Domain end position, 0-based, exclusive.
        max_len
            Maximum length of a windowed sequence.

        Returns
        -------
        domain_input
            Input with domain boundaries relative to the window. The sequence is left
            intact if it is not longer than ``max_len``.
        """
        if len(full_seq) <= max_len:
            return cls(full_seq, domain_start, domain_end)

        domain_center = (domain_start + domain_end) // 2
        window_start = max(0, domain_center - max_len // 2)
        window_end = min(len(full_seq), window_start + max_len)

        if window_end - window_start < max_len:
            window_start = max(0, window_end - max_len)

        windowed_seq = full_seq[window_start:window_end]
        new_start = domain_start - window_start
        new_end = domain_end - window_start

        return cls(windowed_seq, new_start, new_end)


class PLM(metaclass=ABCMeta):
    """Abstract base class for protein language models.

    Subclasses implement model loading, tokenization, and embedding extraction. The model
    and tokenizer are loaded lazily on first access.

    Parameters
    ----------
    model_name
        HuggingFace model identifier. If not provided, falls back to :attr:`DEFAULT_MODEL`.
    device
        Device to run the model on (e.g., ``"cuda"``, ``"cuda:0"``, ``"cpu"``).
    max_seq_len
        Maximum sequence length for windowing.
    max_batch_tokens
        Maximum total sequence length per batch.
    """

    DEFAULT_MODEL: str = ""

    def __init__(
        self,
        model_name: str = "",
        device: str = "cuda",
        max_seq_len: int = 512,
        max_batch_tokens: int = 512 * 50,
    ) -> None:
        self.model_name = model_name or self.DEFAULT_MODEL
        self.device = device
        self.max_seq_len = max_seq_len
        self.max_batch_tokens = max_batch_tokens

        self._model: torch.nn.Module | None = None
        self._tokenizer = None

    @property
    def model(self) -> torch.nn.Module:
        """Lazy-load and return the model."""
        if self._model is None:
            self._load_model()
        assert self._model is not None
        return self._model

    @property
    def tokenizer(self) -> Any:
        """Lazy-load and return the tokenizer (its type varies across PLM families)."""
        if self._tokenizer is None:
            self._load_model()
        return self._tokenizer

    @abstractmethod
    def _load_model(self) -> torch.nn.Module:
        """Load the model and tokenizer."""
        ...

    @abstractmethod
    def _prepare_sequences(self, sequences: abc.Sequence[str]) -> list[str]:
        """Prepare sequences for tokenization (e.g., add special prefixes)."""
        ...

    @abstractmethod
    def _get_token_offset(self) -> int:
        """Return the offset for slicing embeddings (e.g., BOS token offset)."""
        ...

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Return the embedding dimension of the model."""
        ...

    def _tokenize(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        """Tokenize a batch of (prepared) sequences and move tensors to device.

        Override in subclasses that use non-standard tokenizers.

        Parameters
        ----------
        sequences
            Sequences after :meth:`_prepare_sequences`.

        Returns
        -------
        inputs
            Keyword arguments ready to be unpacked into the model forward call.
        """
        tokens = self.tokenizer(sequences, truncation=False, padding=True, return_tensors="pt")
        return {
            "input_ids": tokens["input_ids"].to(self.device),
            "attention_mask": tokens["attention_mask"].to(self.device),
        }

    @property
    def _forward_kwargs(self) -> dict[str, object]:
        """Extra keyword arguments forwarded to the model on each call.

        Override in subclasses that require additional flags (e.g.
        ``output_hidden_states=True``).
        """
        return {}

    def embed_sequences(
        self, sequences: abc.Iterable[str], no_pbar: bool = False
    ) -> abc.Iterator[torch.Tensor]:
        """Extract per-residue embeddings for sequences.

        Parameters
        ----------
        sequences
            Protein sequences.
        no_pbar
            Disable the progress bar.

        Yields
        ------
        embedding
            Tensor of shape ``(seq_len, embedding_dim)`` for each input sequence,
            with special-token positions already removed.
        """
        batches = list(constrained_batches(sequences, self.max_batch_tokens, get_len=len))
        iterator = batches if no_pbar else tqdm(batches, desc="Embedding batches")

        self.model.eval()
        offset = self._get_token_offset()
        with torch.no_grad():
            for batch in iterator:
                seqs = self._prepare_sequences(batch)
                token_kwargs = self._tokenize(seqs)
                outputs = self.model(**token_kwargs, **self._forward_kwargs)
                embeddings = outputs.last_hidden_state.cpu()
                for seq, emb in zip(batch, embeddings, strict=True):
                    yield emb[offset : offset + len(seq)]

    def embed_domains(
        self,
        domain_inputs: abc.Iterable[DomainInput],
        output_dir: Path | None = None,
        no_pbar: bool = False,
        full_precision: bool = False,
        agg: Literal["none", "mean", "median"] = "mean",
    ) -> abc.Iterator[torch.Tensor]:
        """Extract embeddings for domains within parent sequences.

        Groups domains by parent sequence, embeds unique parents via
        :meth:`embed_sequences`, slices out domain regions, and optionally
        aggregates across the sequence dimension.

        Parameters
        ----------
        domain_inputs
            Domains to embed, each with its (windowed) parent sequence and boundaries.
        output_dir
            If provided, save embeddings to this directory as gzipped tensors named
            by :attr:`DomainInput.filename`.
        no_pbar
            Disable the progress bar.
        full_precision
            Keep embeddings in model precision. Otherwise, convert to fp16.
        agg
            Aggregation applied to the domain slice before saving/yielding:

            - ``"mean"``   — mean pool → shape ``(embedding_dim,)``
            - ``"median"`` — median pool → shape ``(embedding_dim,)``
            - ``"none"``   — no aggregation → shape ``(domain_len, embedding_dim)``

        Yields
        ------
        embedding
            Domain embedding, aggregated or per-residue depending on ``agg``. Domains
            are yielded grouped by parent sequence in sorted order, not input order.
        """
        inputs = sorted(domain_inputs, key=lambda x: x.seq)
        groups = [
            (parent_seq, list(group)) for parent_seq, group in groupby(inputs, lambda x: x.seq)
        ]

        if output_dir is not None:
            output_dir.mkdir(exist_ok=True, parents=True)

        parent_seqs = (seq for seq, _ in groups)
        for (_, inputs), parent_emb in zip(
            groups, self.embed_sequences(parent_seqs, no_pbar=no_pbar), strict=True
        ):
            for inp in inputs:
                domain_emb = parent_emb[inp.domain_start : inp.domain_end]
                if agg == "mean":
                    domain_emb = domain_emb.mean(dim=0)
                elif agg == "median":
                    domain_emb = domain_emb.median(dim=0).values
                if not full_precision:
                    domain_emb = domain_emb.half()
                if output_dir is not None:
                    with gzip.open(output_dir / inp.filename, "wb") as f:
                        torch.save(domain_emb, f)
                yield domain_emb

    @classmethod
    def from_type(
        cls,
        plm_type: PLMType | Literal["esm", "ankh3"],
        model_name: str | None = None,
        **kwargs: Any,
    ) -> PLM:
        """Create a PLM instance from a type string.

        Parameters
        ----------
        plm_type
            The type of PLM to create.
        model_name
            Optional model name override. If None, uses the default for the type.
        **kwargs
            Additional arguments passed to the constructor.

        Returns
        -------
        plm
            Instance of the PLM subclass matching ``plm_type``.

        Raises
        ------
        ValueError
            If ``plm_type`` is not a supported PLM type.
        """
        if isinstance(plm_type, str):
            plm_type = PLMType(plm_type.lower())

        if plm_type == PLMType.ESM:
            return ESM(model_name=model_name, **kwargs)
        elif plm_type == PLMType.ANKH3:
            return ANKH3(model_name=model_name, **kwargs)
        elif plm_type == PLMType.DPLM2:
            return DPLM2(model_name=model_name, **kwargs)
        elif plm_type == PLMType.PROFLUENT:
            return ProfluentE1(model_name=model_name, **kwargs)
        else:
            raise ValueError(f"Unknown PLM type: {plm_type}")


class ESM(PLM):
    """ESM (Evolutionary Scale Modeling) protein language model.

    Wraps FastESM or standard ESM2 models from HuggingFace.
    """

    DEFAULT_MODEL = "Synthyra/FastESM2_650"

    def _load_model(self) -> None:
        """Load ESM model and tokenizer from HuggingFace."""
        from transformers import AutoModel

        logger.info(f"Loading ESM model: {self.model_name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            ).to(self.device)
            self._model.eval()

        # FastESM models have tokenizer attached
        self._tokenizer = self._model.tokenizer
        logger.info(f"ESM model loaded on {self.device}")

    def _prepare_sequences(self, sequences: list[str]) -> list[str]:
        """Return sequences unchanged; ESM needs no special prefixes."""
        return sequences

    def _get_token_offset(self) -> int:
        """Return 1: ESM has a BOS token at position 0."""
        return 1

    @property
    def embedding_dim(self) -> int:
        """Return ESM embedding dimension."""
        return self.model.config.hidden_size


class ANKH3(PLM):
    """ANKH3 protein language model.

    ANKH3 is based on T5 architecture and is trained for protein sequences.
    It uses [S2S] prefix for embedding extraction.
    """

    DEFAULT_MODEL = "ElnaggarLab/ankh3-large"

    def _load_model(self) -> None:
        """Load ANKH3 model and tokenizer from HuggingFace."""
        from transformers import T5EncoderModel, T5Tokenizer

        logger.info(f"Loading ANKH3 model: {self.model_name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._tokenizer = T5Tokenizer.from_pretrained(self.model_name)
            self._model = T5EncoderModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
            ).to(self.device)
            self._model.eval()
        logger.info(f"ANKH3 model loaded on {self.device}")

    def _prepare_sequences(self, sequences: list[str]) -> list[str]:
        """Prepend the ``[S2S]`` prefix recommended for embedding extraction."""
        return ["[S2S]" + seq for seq in sequences]

    def _get_token_offset(self) -> int:
        """Return 1: ANKH3 has the ``[S2S]`` token at position 0."""
        return 1

    @property
    def embedding_dim(self) -> int:
        """Return ANKH3 embedding dimension."""
        return self.model.config.d_model


class DPLM2(PLM):
    """DPLM2 diffusion protein language model.

    Uses the same tokenizer-on-model convention as FastESM; loaded via
    ``AutoModel`` with ``trust_remote_code=True``.
    """

    DEFAULT_MODEL = "Synthyra/DPLM2-650M"

    def _load_model(self) -> None:
        """Load DPLM2 model and tokenizer from HuggingFace."""
        from transformers import AutoModel

        logger.info(f"Loading DPLM2 model: {self.model_name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = AutoModel.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            ).to(self.device)
            self._model.eval()
        self._tokenizer = self._model.tokenizer
        logger.info(f"DPLM2 model loaded on {self.device}")

    def _prepare_sequences(self, sequences: list[str]) -> list[str]:
        """Return sequences unchanged; DPLM2 needs no special prefixes."""
        return sequences

    def _get_token_offset(self) -> int:
        """Return 1: DPLM2 has a BOS token at position 0."""
        return 1

    @property
    def embedding_dim(self) -> int:
        """Return DPLM2 embedding dimension."""
        return self.model.config.hidden_size


class ProfluentE1(PLM):
    """Profluent E1 masked protein language model.

    Uses a custom ``prep_tokens`` tokenizer attached to the model and requires
    ``output_hidden_states=True`` to expose ``last_hidden_state``.
    """

    DEFAULT_MODEL = "Synthyra/Profluent-E1-600M"

    def _load_model(self) -> None:
        """Load ProfluentE1 model from HuggingFace."""
        from transformers import AutoConfig, AutoModelForMaskedLM

        logger.info(f"Loading ProfluentE1 model: {self.model_name}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Load config and override max_num_positions_within_seq to reduce memory.
            # Add overhead for special tokens (4 tokens: CLS, SEP, etc.)
            config = AutoConfig.from_pretrained(self.model_name, trust_remote_code=True)
            special_tokens_overhead = 4
            config.max_num_positions_within_seq = self.max_seq_len + special_tokens_overhead
            logger.info(
                f"ProfluentE1: limiting max_num_positions_within_seq from 8192 to "
                f"{config.max_num_positions_within_seq} "
                f"(max_seq_len={self.max_seq_len} + {special_tokens_overhead} special tokens)"
            )

            self._model = AutoModelForMaskedLM.from_pretrained(
                self.model_name,
                config=config,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).to(self.device)
            self._model.eval()
        # Store prep_tokens as the nominal tokenizer so the lazy-load property
        # does not re-trigger _load_model.
        self._tokenizer = self._model.prep_tokens
        logger.info(f"ProfluentE1 model loaded on {self.device}")

    def _prepare_sequences(self, sequences: list[str]) -> list[str]:
        """Return sequences unchanged; ProfluentE1 needs no special prefixes."""
        return sequences

    def _tokenize(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        """Use the model's built-in ``prep_tokens`` helper for tokenization."""
        return self.model.prep_tokens.get_batch_kwargs(sequences, device=self.device)

    @property
    def _forward_kwargs(self) -> dict[str, object]:
        """Request ``output_hidden_states=True``, required for ProfluentE1 embeddings."""
        return {"output_hidden_states": True}

    def _get_token_offset(self) -> int:
        """Return 0: ProfluentE1 embeddings have no leading special token."""
        return 0

    @property
    def embedding_dim(self) -> int:
        """Return ProfluentE1 embedding dimension."""
        return self.model.config.hidden_size
