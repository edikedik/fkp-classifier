"""Shapley attribution pipeline for FKP ensembles, with feature and GO-term annotations."""

from __future__ import annotations

import json
import re
from collections import abc, defaultdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import lXtractor.chain as lxc
import numpy as np
import numpy.typing as npt
import polars as pl
from loguru import logger
from more_itertools import one
from toolz import valmap

from fkp.config import ConfigLoader
from fkp.constants import GO_TERMS_PATH, PSKD_NAME
from fkp.inference import extract_features, resolve_seqs
from fkp.ml.model import DEFAULT_MODELS_DIR, load_ensembles
from fkp.seq.pipeline import Pipeline

if TYPE_CHECKING:
    import shapiq

type SeqList = lxc.ChainList[lxc.ChainSequence]


_PFP_RE = re.compile(r"^PFP\(p=(\d+)_i=\d+\)$")
_GO_RE = re.compile(r".*(GO_\d+)$")  # matches bare GO_XXXXXXX and DeepGO_{ONT}_GO_XXXXXXX


def enrich_attributions(
    attr: pl.DataFrame,
    features_df: pl.DataFrame,
    domains: SeqList,
    predictions: pl.DataFrame,
    go_desc: bool = False,
) -> pl.DataFrame:
    """Add feature values and human-readable annotations to an attribution table.

    Columns added:

    * ``HitID`` — domain identifier from ``features_df``.
    * ``Proba`` — fold model's predicted probability joined on
      ``(ModelIdx, InstanceIdx)``.
    * ``FeatureValues`` — raw feature value(s) for the instance; ";"-joined for
      coalition (order-k > 1) entries.
    * ``Residue`` — for PFP features: the amino acid at the structural alignment
      position; ";"-joined for PFP coalitions; empty for non-PFP entries.
    * ``GOName`` — human-readable GO term name from ``go_terms.json``; empty
      for non-GO features or coalition entries.
    * ``GODescription`` — GO term definition string; only present when
      ``go_desc=True``.

    Parameters
    ----------
    attr
        Long-format attribution table from ``ModelEnsemble.explain``.
    features_df
        Feature table whose row order matches the ``InstanceIdx`` values
        in ``attr``; must include a ``HitID`` column.
    domains
        Domain sequences in the same order as ``features_df`` rows; used for
        PFP residue annotation.
    predictions
        Fold probabilities with 32-bit integer ``ModelIdx`` and ``InstanceIdx`` columns and
        a 32-bit float ``Proba`` column; joined to ``attr`` on ``(ModelIdx, InstanceIdx)``.
    go_desc
        When ``True``, add a ``GODescription`` column with the GO term's
        definition string.

    Returns
    -------
    enriched
        Attribution table with the columns listed above.
    """

    def _get_go(feat_name: str, term_mapping: dict[str, dict[str, str]]) -> tuple[str, str]:
        match = _GO_RE.match(feat_name)
        if match:
            term = match.group(1).replace("_", ":")
            if term in term_mapping:
                name = term_mapping[term].get("name", "")
                desc = term_mapping[term].get("definition", "")
                return name, desc
        return "", ""

    def _iter_go_data() -> abc.Iterator[dict[str, str]]:
        with GO_TERMS_PATH.open() as f:
            term_mapping = json.load(f)

        for coal in feat_strs:
            row_data = defaultdict(list)
            for feat_name in coal.split(";"):
                name, desc = _get_go(feat_name, term_mapping)
                row_data["GOName"].append(name)
                if go_desc:
                    row_data["GODescription"].append(desc)
            yield dict(valmap(lambda x: ";".join(x), row_data))

    @cache
    def _row(inst_idx: int) -> dict[str, Any]:
        return features_df.row(inst_idx, named=True)

    @cache
    def _dom_map(inst_idx: int) -> dict[abc.Hashable, Any]:
        return one(domains[hit_ids[inst_idx]]).get_map(PSKD_NAME, "seq1")

    def _feat_val(inst_idx: int, coal: str) -> str:
        def _fmt(v: object) -> str:
            return f"{v:.4f}" if isinstance(v, float) else str(v)

        return ";".join(_fmt(_row(inst_idx)[p]) for p in coal.split(";"))

    def _residue(inst_idx: int, coal: str) -> str | None:
        vals = []
        for p in coal.split(";"):
            match = _PFP_RE.match(p)
            if match is None:
                vals.append("")
            else:
                pos = int(match.group(1))
                vals.append(_dom_map(inst_idx).get(pos, ""))
        return ";".join(vals)

    hit_ids = features_df.get_column("HitID").to_list()
    inst_idxs = attr.get_column("InstanceIdx").to_list()
    feat_strs = attr.get_column("Features").to_list()

    hit_id_col = [hit_ids[i] for i in inst_idxs]

    feat_val_col = [_feat_val(i, f) for i, f in zip(inst_idxs, feat_strs, strict=True)]

    result = attr.with_columns(
        pl.Series("HitID", hit_id_col, dtype=pl.Utf8),
        pl.Series("FeatureValues", feat_val_col, dtype=pl.Utf8),
    )

    result = result.join(predictions, on=["ModelIdx", "InstanceIdx"], how="left")

    result = result.with_columns(
        pl.Series(
            "Residue",
            [_residue(i, f) for i, f in zip(inst_idxs, feat_strs, strict=True)],
            dtype=pl.Utf8,
        )
    )

    if any("GO_" in x for x in feat_strs):
        result = pl.concat([result, pl.DataFrame(_iter_go_data())], how="horizontal")

    base_cols = ["ModelIdx", "InstanceIdx", "HitID"]
    if "Proba" in result.columns:
        base_cols.append("Proba")
    base_cols += ["Features", "FeatureValues", "Attribution"]
    extra_cols = [c for c in ("Residue", "GOName", "GODescription") if c in result.columns]
    return result.select(base_cols + extra_cols)


def explain_pipeline(
    seqs: abc.Iterable[tuple[str, str]] | Path | str | SeqList,
    model_key: str = "lxt_deepgo",
    models_dir: Path = DEFAULT_MODELS_DIR,
    pipeline: Pipeline = Pipeline(ConfigLoader().pipeline()),
    deepgo_data_path: Path | None = None,
    deepgo_cache_dir: Path | None = None,
    ankh3_cache_dir: Path | None = None,
    device: str = "cuda",
    max_batch_tokens: int = 1024 * 10,
    background: pl.DataFrame | npt.NDArray[np.floating] | Literal["default"] = "default",
    max_order: int = 1,
    index: str = "auto",
    budget: int = 512,
    model_ind: int | list[int] | None = None,
    nopbar: bool = False,
    go_desc: bool = False,
) -> tuple[pl.DataFrame, list[shapiq.Explainer]]:
    """Run the FKP explanation pipeline on a set of protein sequences.

    Discovers PSKD domains, extracts features, computes per-fold Shapley
    attributions via ``ModelEnsemble.explain``, and enriches the result with
    feature values and optional annotations.

    Parameters
    ----------
    seqs
        Sequences or pre-discovered domains; same accepted forms as
        ``fkp.inference.inference_pipeline``.
    model_key
        Key identifying the ensemble under ``models_dir``.
    models_dir
        Directory containing model ensemble sub-directories.
    pipeline
        Domain discovery pipeline (ignored for pre-discovered chains).
    deepgo_data_path
        DeepGO data directory; required when the model uses deepgo features.
    deepgo_cache_dir
        Cache directory for DeepGO ESM embeddings.
    ankh3_cache_dir
        Cache directory for ANKH3 ``.pt.gz`` embeddings.
    device
        Torch device string, e.g. ``"cuda"`` or ``"cpu"``.
    max_batch_tokens
        Maximum tokens per batch for PLM inference.
    background
        Reference distribution for Shapley estimates; passed through to
        ``ModelEnsemble.explain``.
    max_order
        Maximum interaction order (1 = standard Shapley values).
    index
        shapiq interaction index; ``"auto"`` selects ``"SV"`` / ``"k-SII"``.
    budget
        Coalition evaluation budget for ``TabularExplainer``.
    model_ind
        Fold index or list of indices to explain; ``None`` explains all folds.
    nopbar
        Suppress the tqdm progress bar.
    go_desc
        When ``True``, add a ``GODescription`` column with the GO term's
        definition string (passed through to ``enrich_attributions``).

    Returns
    -------
    attributions
        Enriched long-format attribution table (see ``enrich_attributions`` for column
        details). Empty if no domains were discovered.
    explainers
        Fitted shapiq explainers, one per explained fold model, for downstream shapiq
        plotting.
    """
    domains = resolve_seqs(seqs, pipeline)
    model = load_ensembles(models_dir)[model_key]
    feature_types = set(model.config.feature_type.split("+"))
    logger.info(
        f"Loaded ensemble '{model_key}' ({len(model.models)} folds, features: {feature_types})"
    )

    if len(domains) == 0:
        logger.warning("No domains discovered — returning empty attribution table.")
        return pl.DataFrame(), []

    features_df = extract_features(
        domains,
        feature_types,
        deepgo_data_path=deepgo_data_path,
        deepgo_cache_dir=deepgo_cache_dir,
        ankh3_cache_dir=ankh3_cache_dir,
        device=device,
        max_batch_tokens=max_batch_tokens,
    )

    attr, explainers = model.explain(
        features_df,
        background=background,
        max_order=max_order,
        index=index,
        budget=budget,
        model_ind=model_ind,
        nopbar=nopbar,
    )

    # Resolve which fold indices were explained (mirrors logic in ModelEnsemble.explain).
    explained_indices = (
        list(range(len(model.models)))
        if model_ind is None
        else [model_ind] if isinstance(model_ind, int) else list(model_ind)
    )
    fold_probas = model.predict_proba_folds(features_df)  # (n_folds, n_instances)
    n_instances = len(domains)
    predictions = pl.DataFrame(
        {
            "ModelIdx": np.repeat(np.array(explained_indices, dtype=np.int32), n_instances),
            "InstanceIdx": np.tile(np.arange(n_instances, dtype=np.int32), len(explained_indices)),
            "Proba": np.concatenate([fold_probas[i] for i in explained_indices]),
        }
    )

    enriched = enrich_attributions(
        attr, features_df, predictions=predictions, domains=domains, go_desc=go_desc
    )
    return enriched, explainers
