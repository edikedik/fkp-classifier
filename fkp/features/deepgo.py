"""DeepGO-SE GO-term predictions from ESM2 embeddings, used as classifier features."""

from __future__ import annotations

from collections import abc
from os import PathLike
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from tqdm import tqdm

from .deepgo_models import DeepGOModel, Ontology, load_normal_forms


class DeepGOFeatures:
    """Extract DeepGO-SE predictions as features for protein sequences.

    This class provides a cleaner alternative to subprocess-based prediction
    scripts, designed for large-scale feature extraction. Uses local copies of
    DeepGO models to avoid external dependencies like DGL.

    The extractor:
    1. Extracts ESM embeddings from protein sequences
    2. Loads pre-trained DeepGO-SE models for MF/BP/CC ontologies
    3. Generates GO term predictions using ensemble models
    4. Returns predictions as structured features

    Parameters
    ----------
    data_root
        Root directory containing GO ontology, models, and terms.
    device
        Torch device for computation.
    batch_size
        Batch size for model inference.
    threshold
        Score cutoff for GO term assignment.
    cache_dir
        Optional directory for caching ESM embeddings. If provided, embeddings
        will be saved per-sequence and reused on subsequent runs.

    Attributes
    ----------
    go
        Loaded Gene Ontology.
    ent_models
        Indices of the ensemble members used for each ontology.
    """

    def __init__(
        self,
        data_root: str | PathLike = "data",
        device: str = "cpu",
        batch_size: int = 32,
        threshold: float = 0.1,
        cache_dir: str | PathLike | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.device = device
        self.batch_size = batch_size
        self.threshold = threshold
        self.cache_dir = Path(cache_dir) if cache_dir else None

        # Load GO ontology
        self.go = self._load_ontology()

        # Model ensemble configuration per ontology
        self.ent_models = {
            "mf": [0, 1, 2, 5, 6, 8],
            "bp": [2, 5, 6, 7, 8, 9],
            "cc": [1, 3, 4, 5, 6, 7],
        }

        # Cache for loaded models and terms
        self._terms_cache: dict[str, dict] = {}
        self._model_cache: dict[str, list[DeepGOModel]] = {}

    def _load_ontology(self) -> Ontology:
        """Load the Gene Ontology from ``go.obo``."""
        go_file = self.data_root / "go.obo"
        if not go_file.exists():
            raise FileNotFoundError(f"GO ontology file not found: {go_file}")
        return Ontology(str(go_file), with_rels=True)

    def _load_terms(self, ontology: str) -> tuple[np.ndarray, dict[str, int]]:
        """Load (and cache) GO terms predicted for an ontology.

        Parameters
        ----------
        ontology
            One of ``"mf"``, ``"bp"``, ``"cc"``.

        Returns
        -------
        terms
            Array of GO term IDs.
        terms_dict
            Mapping from GO IDs to array indices.

        Raises
        ------
        FileNotFoundError
            If the ontology's ``terms.pkl`` is missing.
        """
        if ontology in self._terms_cache:
            cached = self._terms_cache[ontology]
            return cached["terms"], cached["terms_dict"]

        import pandas as pd

        terms_file = self.data_root / ontology / "terms.pkl"
        if not terms_file.exists():
            raise FileNotFoundError(f"Terms file not found: {terms_file}")

        terms_df = pd.read_pickle(terms_file)
        terms = terms_df["gos"].values.flatten()
        terms_dict = {v: i for i, v in enumerate(terms)}

        self._terms_cache[ontology] = {"terms": terms, "terms_dict": terms_dict}
        return terms, terms_dict

    def _load_normal_forms(self, ontology: str, terms_dict: dict[str, int]) -> tuple[
        list[tuple[int, int]],
        list[tuple[int, int, int]],
        list[tuple[int, int, int]],
        list[tuple[int, int, int]],
        dict[str, int],
        dict[str, int],
    ]:
        """Load GO normal forms (``go-plus.norm``) for EL embedding.

        Parameters
        ----------
        ontology
            One of ``"mf"``, ``"bp"``, ``"cc"``. Unused: the file is shared.
        terms_dict
            Mapping from predicted GO IDs to indices.

        Returns
        -------
        normal_forms
            ``nf1, nf2, nf3, nf4, relations, zero_classes`` as returned by
            ``load_normal_forms``.

        Raises
        ------
        FileNotFoundError
            If ``go-plus.norm`` is missing.
        """
        go_norm = self.data_root / "go-plus.norm"
        if not go_norm.exists():
            raise FileNotFoundError(f"GO normal forms file not found: {go_norm}")

        return load_normal_forms(str(go_norm), terms_dict)

    def _get_models(self, ontology: str, terms_dict: dict[str, int]) -> list[DeepGOModel]:
        """Load (and cache) the ensemble models for an ontology.

        Missing checkpoints are skipped with a warning.

        Parameters
        ----------
        ontology
            One of ``"mf"``, ``"bp"``, ``"cc"``.
        terms_dict
            Mapping from predicted GO IDs to indices.

        Returns
        -------
        models
            Ensemble members in eval mode on ``device``.

        Raises
        ------
        RuntimeError
            If no checkpoint could be loaded.
        """
        if ontology in self._model_cache:
            return self._model_cache[ontology]

        # Load normal forms
        _, _, _, _, relations, zero_classes = self._load_normal_forms(ontology, terms_dict)

        n_terms = len(terms_dict)
        n_rels = len(relations)
        n_zeros = len(zero_classes)

        models = []
        model_indices = self.ent_models[ontology]

        for mn in model_indices:
            model_file = self.data_root / ontology / f"deepgozero_esm_plus_{mn}.th"
            if not model_file.exists():
                logger.warning(f"Model file not found: {model_file}, skipping")
                continue

            # Load model on CPU first to avoid memory fragmentation
            model = DeepGOModel(2560, n_terms, n_zeros, n_rels, "cpu")

            state_dict = torch.load(model_file, map_location="cpu")
            # Handle backward compatibility: old checkpoints don't have buffer keys
            # These will be recreated by model.__init__ and moved to device
            model.load_state_dict(state_dict, strict=False)
            model = model.to(self.device)
            model.eval()
            models.append(model)

            # Clean up state dict to free memory
            del state_dict
            if self.device != "cpu":
                torch.cuda.empty_cache()

        if not models:
            raise RuntimeError(
                f"No models loaded for ontology '{ontology}'. "
                f"Check model files in {self.data_root / ontology}"
            )

        self._model_cache[ontology] = models
        logger.info(f"Loaded {len(models)} models for {ontology}")
        return models

    def _get_embedding_cache_path(self, seq: str) -> Path | None:
        """Return the cache path keyed by sequence hash, or ``None`` if caching is off."""
        if self.cache_dir is None:
            return None
        import hashlib

        seq_hash = hashlib.sha256(seq.encode()).hexdigest()[:16]
        return self.cache_dir / f"{seq_hash}.pt"

    def extract_esm_embeddings(
        self, sequences: abc.Sequence[str], nopbar: bool = False
    ) -> torch.Tensor:
        """Embed sequences with ESM2 (3B), mean-pooled over residues.

        Sequences are truncated to 1024 tokens. Special tokens are excluded from pooling.

        Parameters
        ----------
        sequences
            Protein sequences.
        nopbar
            Disable progress bar.

        Returns
        -------
        embeddings
            Mean-pooled embeddings with shape ``(N, 2560)``.
        """
        from transformers import EsmModel, EsmTokenizer

        # Check cache and identify sequences to compute
        embeddings = [None] * len(sequences)
        to_compute = []
        to_compute_idx = []

        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for i, seq in enumerate(sequences):
                cache_path = self._get_embedding_cache_path(seq)
                if cache_path.exists():
                    embeddings[i] = torch.load(cache_path)
                else:
                    to_compute.append(seq)
                    to_compute_idx.append(i)

            if len(to_compute) < len(sequences):
                logger.info(
                    f"Loaded {len(sequences) - len(to_compute)}/{len(sequences)} "
                    f"embeddings from cache"
                )
        else:
            to_compute = list(sequences)
            to_compute_idx = list(range(len(sequences)))

        # Compute missing embeddings
        if to_compute:
            # Load ESM model
            model_name = "facebook/esm2_t36_3B_UR50D"
            tokenizer = EsmTokenizer.from_pretrained(model_name)
            model = EsmModel.from_pretrained(model_name).to(self.device)
            model.eval()

            with torch.no_grad():
                iterator = tqdm(to_compute, desc="Extracting ESM embeddings", disable=nopbar)

                for idx, seq in zip(to_compute_idx, iterator, strict=True):
                    # Tokenize and encode
                    inputs = tokenizer(
                        seq,
                        return_tensors="pt",
                        padding=False,
                        truncation=True,
                        max_length=1024,
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # Get embeddings
                    outputs = model(**inputs)
                    # Mean pool over sequence length (exclude special tokens)
                    seq_len = inputs["attention_mask"].sum().item() - 2
                    mean_emb = outputs.last_hidden_state[0, 1 : seq_len + 1].mean(dim=0)
                    mean_emb = mean_emb.cpu()
                    embeddings[idx] = mean_emb

                    # Save to cache if enabled
                    if self.cache_dir is not None:
                        cache_path = self._get_embedding_cache_path(seq)
                        torch.save(mean_emb, cache_path)

            # Clean up ESM model to free GPU memory
            del model, tokenizer
            if self.device != "cpu":
                torch.cuda.empty_cache()

        return torch.stack(embeddings)

    def predict_ontology(
        self,
        embeddings: torch.Tensor,
        ontology: str,
        nopbar: bool = False,
    ) -> np.ndarray:
        """Predict GO term scores for one ontology, averaged over the model ensemble.

        Parameters
        ----------
        embeddings
            ESM embeddings with shape ``(N, 2560)``.
        ontology
            One of ``"mf"``, ``"bp"``, ``"cc"``.
        nopbar
            Disable progress bar.

        Returns
        -------
        predictions
            Scores with shape ``(N, num_terms)``.
        """
        _, terms_dict = self._load_terms(ontology)
        models = self._get_models(ontology, terms_dict)

        n_samples = embeddings.shape[0]
        n_terms = len(terms_dict)
        sum_preds = np.zeros((n_samples, n_terms), dtype=np.float32)

        for model in models:
            preds = []
            n_batches = int(np.ceil(n_samples / self.batch_size))

            iterator = tqdm(range(n_batches), desc=f"Predicting {ontology}", disable=nopbar)

            with torch.no_grad():
                for i in iterator:
                    start, end = i * self.batch_size, (i + 1) * self.batch_size
                    batch_features = embeddings[start:end].to(self.device)
                    logits = model(batch_features)
                    preds.append(logits.detach().cpu().numpy())

            sum_preds += np.concatenate(preds)

        # Average predictions across ensemble
        avg_preds = sum_preds / len(models)
        return avg_preds

    def extract_features(
        self,
        sequences: abc.Sequence[str],
        ontologies: abc.Sequence[str] = ("mf", "bp", "cc"),
        return_raw: bool = False,
        nopbar: bool = False,
    ) -> pl.DataFrame | dict[str, np.ndarray]:
        """Extract DeepGO predictions as features.

        Unknown ontologies are skipped with a warning. Cached models of each ontology are
        released after prediction to free memory.

        Parameters
        ----------
        sequences
            Protein sequences.
        ontologies
            Ontologies to predict, subset of ``("mf", "bp", "cc")``.
        return_raw
            Return raw predictions instead of a table.
        nopbar
            Disable progress bars.

        Returns
        -------
        features
            Table with one ``DeepGO_{ONT}_{GO_ID}`` column per term, or, if ``return_raw``,
            arrays of shape ``(N, num_terms)`` keyed by ontology.
        """
        # Extract ESM embeddings
        logger.info(f"Extracting features for {len(sequences)} sequences")
        embeddings = self.extract_esm_embeddings(sequences, nopbar=nopbar)

        # Generate predictions for each ontology
        predictions = {}
        for ont in ontologies:
            if ont not in ["mf", "bp", "cc"]:
                logger.warning(f"Unknown ontology '{ont}', skipping")
                continue

            logger.info(f"Predicting {ont} terms")
            preds = self.predict_ontology(embeddings, ont, nopbar=nopbar)
            predictions[ont] = preds

            # Free GPU memory between ontologies by clearing cached models
            if ont in self._model_cache:
                del self._model_cache[ont]
            if self.device != "cpu":
                torch.cuda.empty_cache()

        if return_raw:
            return predictions

        # Format as DataFrame
        dfs = []
        for ont, preds in predictions.items():
            terms, _ = self._load_terms(ont)
            n_terms = preds.shape[1]

            # Create column names
            col_names = [f"DeepGO_{ont.upper()}_{terms[i]}" for i in range(n_terms)]
            df = pl.from_numpy(preds, schema=col_names)
            dfs.append(df)

        return pl.concat(dfs, how="horizontal")

    def predict_terms_above_threshold(
        self,
        sequences: abc.Sequence[str],
        ontologies: abc.Sequence[str] = ("mf", "bp", "cc"),
    ) -> abc.Iterator[dict[str, list[tuple[str, str, float]]]]:
        """Predict GO terms scoring at or above ``threshold`` for each sequence.

        Parameters
        ----------
        sequences
            Protein sequences.
        ontologies
            Ontologies to predict.

        Yields
        ------
        result
            Per-sequence mapping from ontology to ``(term_id, term_name, score)`` tuples.
        """
        predictions = self.extract_features(sequences, ontologies, return_raw=True, nopbar=False)

        n_seqs = len(sequences)

        for i in range(n_seqs):
            result = {ont: [] for ont in ontologies}

            for ont, preds in predictions.items():
                terms, _ = self._load_terms(ont)
                above_threshold = np.argwhere(preds[i] >= self.threshold).flatten()

                for j in above_threshold:
                    term_id = terms[j]
                    term_name = self.go.get_term(term_id).get("name", "Unknown")
                    score = float(preds[i, j])
                    result[ont].append((term_id, term_name, score))

            yield result


if __name__ == "__main__":
    raise RuntimeError("This module should be imported, not executed directly")
