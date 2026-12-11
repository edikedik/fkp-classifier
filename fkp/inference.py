"""Domain discovery, feature extraction, and ensemble inference for FKP predictions."""

import gzip
import typing as t
from collections import abc
from pathlib import Path

import lXtractor.chain as lxc
import numpy as np
import polars as pl
import torch
from loguru import logger
from lXtractor.util import read_fasta
from more_itertools.recipes import consume

from fkp.config import ConfigLoader
from fkp.constants import PSKD_NAME
from fkp.features.deepgo import DeepGOFeatures
from fkp.features.lxt import lXFeatures
from fkp.features.plm import ANKH3, DomainInput
from fkp.ml.model import DEFAULT_MODELS_DIR, load_ensembles, sanitize_feature_names
from fkp.seq.pipeline import Pipeline
from fkp.seq.proteome import read_fasta_gz

MAX_SEQ_LENGTH = 1024
type SeqList = lxc.ChainList[lxc.ChainSequence]


def _iter_domain_inputs(domains: SeqList) -> abc.Iterator[DomainInput]:
    """Yield a windowed PLM input (up to ``MAX_SEQ_LENGTH`` residues) per domain."""
    for domain in domains:
        # lXtractor uses 1-based inclusive coordinates; DomainInput.make_windowed
        # expects 0-based [start, end) so subtract 1 from start only.
        yield DomainInput.make_windowed(
            domain.parent.seq1, domain.start - 1, domain.end, MAX_SEQ_LENGTH
        )


def features_lxt(domains: SeqList) -> tuple[pl.DataFrame, list[str]]:
    """Extract lXt / PFP features for a list of domains.

    Parameters
    ----------
    domains
        Domain sequences with their parents attached.

    Returns
    -------
    features
        Table with a ``HitID`` column followed by the PFP feature columns.
    feature_names
        Names of the PFP feature columns.
    """
    lxf = lXFeatures(ConfigLoader().lxt_features())
    df = pl.from_pandas(lxf.extract_features(domains)).rename({"ObjectID": "HitID"})
    feature_names = [c for c in df.columns if c.startswith("PFP")]
    return df, feature_names


def features_ankh3(
    domains: SeqList,
    max_batch_tokens: int = 1024 * 10,
    device: str = "cuda",
    cache_dir: Path | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Embed domains with ANKH3 (mean-pooled over the domain residues).

    Parameters
    ----------
    domains
        Domain sequences with their parents attached.
    max_batch_tokens
        Maximum tokens per batch for PLM inference.
    device
        Torch device string.
    cache_dir
        Directory with cached ``.pt.gz`` embeddings. Cached entries are loaded instead of
        recomputed, and newly computed embeddings are saved there.

    Returns
    -------
    features
        Table with one ``ankh3_<i>`` column per embedding dimension and a ``HitID`` column.
    feature_names
        Names of the embedding columns.
    """
    inputs = list(_iter_domain_inputs(domains))
    hit_ids = [d.id for d in domains]

    # Mark inputs whose windowed sequence appears more than once so their cache
    # filenames include domain boundaries (prevents cache collisions for
    # multi-domain proteins while keeping legacy filenames for single-domain ones).
    seq_counts: dict[str, int] = {}
    for inp in inputs:
        seq_counts[inp.seq] = seq_counts.get(inp.seq, 0) + 1
    for inp in inputs:
        if seq_counts[inp.seq] > 1:
            inp.has_siblings = True

    embeddings: list[np.ndarray | None] = [None] * len(inputs)

    if cache_dir is not None:
        n_cached = sum(
            _try_load_cached_embedding(inp, cache_dir, embeddings, i)
            for i, inp in enumerate(inputs)
        )
        logger.info(f"Loaded {n_cached}/{len(inputs)} ANKH3 embeddings from cache.")

    missing_idx = [i for i, e in enumerate(embeddings) if e is None]
    if missing_idx:
        plm = ANKH3(device=device, max_seq_len=MAX_SEQ_LENGTH, max_batch_tokens=max_batch_tokens)
        missing_inputs = [inputs[i] for i in missing_idx]

        # embed_domains sorts by sequence internally; pre-sort to match output order.
        order = sorted(range(len(missing_inputs)), key=lambda j: missing_inputs[j].seq)
        sorted_missing = [missing_inputs[j] for j in order]
        sorted_live = list(
            plm.embed_domains(iter(sorted_missing), agg="mean", output_dir=cache_dir)
        )

        restore = [0] * len(order)
        for sorted_pos, orig_pos in enumerate(order):
            restore[orig_pos] = sorted_pos
        for k, orig_idx in enumerate(missing_idx):
            embeddings[orig_idx] = sorted_live[restore[k]].float().numpy()

    emb_matrix = np.stack(embeddings, axis=0)  # type: ignore[arg-type]
    feature_names = [f"ankh3_{i}" for i in range(emb_matrix.shape[1])]
    df = pl.DataFrame(emb_matrix, schema=feature_names).with_columns(pl.Series("HitID", hit_ids))
    return df, feature_names


def _try_load_cached_embedding(
    inp: DomainInput, cache_dir: Path, out: list[np.ndarray | None], idx: int
) -> bool:
    """Load the cached embedding of ``inp`` into ``out[idx]`` if it exists.

    Parameters
    ----------
    inp
        Domain input whose ``filename`` identifies the cache entry.
    cache_dir
        Directory with cached ``.pt.gz`` embeddings.
    out
        Embedding slots, modified in place.
    idx
        Slot in ``out`` to fill.

    Returns
    -------
    loaded
        Whether the cache entry was found.
    """
    path = cache_dir / inp.filename
    if not path.exists():
        return False
    with gzip.open(path, "rb") as f:
        out[idx] = torch.load(f, map_location="cpu").float().numpy()
    return True


def features_deepgo(
    domains: SeqList,
    deepgo_data_path: Path,
    device: str = "cuda",
    cache_dir: Path | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Extract DeepGO GO-term prediction features for a list of domains.

    Runs DeepGO on unique parent sequences for efficiency, then expands
    results back to cover every domain (multiple domains may share a parent).

    Parameters
    ----------
    domains
        Domain sequences; each must have a populated ``.parent`` attribute
        whose ``.seq1`` gives the full protein amino-acid string.
    deepgo_data_path
        DeepGO data directory (``go.obo``, ``go-plus.norm``, model files).
    device
        Torch device string, e.g. ``"cuda"`` or ``"cpu"``.
    cache_dir
        Optional directory for caching intermediate ESM embeddings used by
        DeepGO to speed up repeated runs.

    Returns
    -------
    features
        Table with a leading ``HitID`` column followed by one column per GO-term feature.
    feature_names
        Names of the GO-term feature columns.
    """
    # Build per-domain (HitID, parent sequence) pairs in one pass.
    hit_ids = [d.id for d in domains]
    parent_seqs = [d.parent.seq1 for d in domains]

    # Deduplicate parent sequences while preserving order (dict.fromkeys is O(n)).
    unique_seqs = list(dict.fromkeys(parent_seqs))

    logger.info(f"[DeepGO] Predicting GO terms for {len(unique_seqs)} unique parent sequences.")

    extractor = DeepGOFeatures(
        data_root=deepgo_data_path,
        device=device,
        cache_dir=cache_dir,
    )
    preds_df = extractor.extract_features(unique_seqs)

    # Attach the parent sequence so we can join back to the per-domain table.
    preds_df = pl.concat(
        [pl.Series("HitParentSeq", unique_seqs).to_frame(), preds_df],
        how="horizontal",
    )

    # Expand: one row per domain, matched to its parent's predictions.
    domain_df = pl.DataFrame({"HitID": hit_ids, "HitParentSeq": parent_seqs})
    result = domain_df.join(preds_df, on="HitParentSeq", how="left").drop("HitParentSeq")

    feature_names = [c for c in result.columns if c != "HitID"]
    logger.info(
        f"[DeepGO] Extracted {len(feature_names)} GO-term features for {len(result)} domains."
    )
    return result, feature_names


def discover(
    seqs: abc.Iterable[tuple[str, str]] | Path | str,
    pipeline: Pipeline = Pipeline(ConfigLoader().pipeline()),
) -> tuple[SeqList, SeqList]:
    """Discover PSKD domains in the input sequences.

    Parameters
    ----------
    seqs
        ``(header, sequence)`` pairs, or a path to a FASTA file (plain or ``.gz``).
    pipeline
        Discovery pipeline; only discovery is run (no annotation).

    Returns
    -------
    chains
        Parent chains with discovered domains attached as children.
    domains
        Discovered PSKD domains; both lists are empty if no chains were read.
    """
    if isinstance(seqs, (str, Path)):
        if Path(seqs).name.endswith(".gz"):
            seqs = read_fasta_gz(seqs)
        else:
            seqs = read_fasta(seqs, strip_id=False)

    chains = lxc.ChainList(map(lxc.ChainSequence.from_tuple, seqs))
    if len(chains) == 0:
        logger.warning("No chains initialized from the provided input.")
        return lxc.ChainList([]), lxc.ChainList([])

    logger.info(f"Running discovery pipeline on {len(chains)} chains.")
    consume(pipeline.run(chains, is_plant=False, just_discover=True))
    domains = chains.collapse_children()[PSKD_NAME]
    logger.info(f"Discovered {len(domains)} domains in {len(chains)} chains.")

    return chains, domains


def resolve_seqs(
    seqs: abc.Iterable[tuple[str, str]] | Path | str | lxc.ChainList,
    pipeline: Pipeline = Pipeline(ConfigLoader().pipeline()),
) -> lxc.ChainList[lxc.ChainSequence]:
    """Obtain PSKD domains from any supported input, discovering them only if needed.

    Parameters
    ----------
    seqs
        ``(header, sequence)`` pairs, a FASTA path, a directory of lXtractor chain files,
        or a chain list with domains already attached. Discovery is skipped for the last two.
    pipeline
        Discovery pipeline, used only when discovery is run.

    Returns
    -------
    domains
        PSKD domains with their parents attached.
    """
    if isinstance(seqs, lxc.ChainList):
        chains = seqs
        domains = chains.collapse_children()[PSKD_NAME]
        logger.info(f"Using {len(domains)} pre-discovered domains from {len(chains)} chains.")
    elif isinstance(seqs, (str, Path)) and Path(seqs).is_dir():
        chains = lxc.ChainList(
            lxc.ChainIO(verbose=False).read(lxc.ChainSequence, Path(seqs), search_children=True)
        )
        domains = chains.collapse_children()[PSKD_NAME]
        logger.info(f"Loaded {len(domains)} domains from {len(chains)} lXt chains in {seqs}.")
    else:
        _, domains = discover(seqs, pipeline)
    return domains


def prepare_lxt_deepgo(
    domains: lxc.ChainList[lxc.ChainSequence],
    deepgo_data_path: Path,
    deepgo_cache_dir: Path | None = None,
    device: str = "cuda",
) -> pl.DataFrame:
    """Build the combined lXt + DeepGO feature table.

    Parameters
    ----------
    domains
        Domain sequences with their parents attached.
    deepgo_data_path
        DeepGO data directory.
    deepgo_cache_dir
        Cache directory for DeepGO ESM embeddings.
    device
        Torch device string.

    Returns
    -------
    features
        Table with a ``HitID`` column followed by the lXt and DeepGO feature columns.
    """
    df_lxt, _ = features_lxt(domains)
    ddf, _ = features_deepgo(domains, deepgo_data_path, device=device, cache_dir=deepgo_cache_dir)
    return pl.concat([df_lxt, ddf.drop("HitID")], how="horizontal")


def extract_features(
    domains: SeqList,
    feature_types: set[str],
    deepgo_data_path: Path | None = None,
    deepgo_cache_dir: Path | None = None,
    ankh3_cache_dir: Path | None = None,
    device: str = "cuda",
    max_batch_tokens: int = 1024 * 10,
) -> pl.DataFrame:
    """Assemble and sanitize a feature DataFrame for the given feature types.

    Parameters
    ----------
    domains
        Discovered PSKD domain sequences.
    feature_types
        Set of feature type identifiers, e.g. ``{"lxt", "deepgo"}``.
    deepgo_data_path
        DeepGO data directory; required when ``"deepgo"`` is in ``feature_types``.
    deepgo_cache_dir
        Cache directory for DeepGO ESM embeddings.
    ankh3_cache_dir
        Cache directory for ANKH3 ``.pt.gz`` embeddings.
    device
        Torch device string.
    max_batch_tokens
        Maximum tokens per batch for PLM inference.

    Returns
    -------
    features
        Horizontally concatenated, sanitized feature table with a leading ``HitID`` column.

    Raises
    ------
    ValueError
        If ``"deepgo"`` is in ``feature_types`` but ``deepgo_data_path`` is
        ``None``, or if no extractor matched any type in ``feature_types``.
    """
    dfs: list[pl.DataFrame] = []

    if "lxt" in feature_types:
        logger.info("Extracting lXt / PFP features...")
        # TODO: constrain to only those needed to speed up
        dfs.append(features_lxt(domains)[0])

    if "ankh3" in feature_types:
        logger.info("Extracting ANKH3 embeddings...")
        dfs.append(
            features_ankh3(
                domains,
                max_batch_tokens=max_batch_tokens,
                device=device,
                cache_dir=ankh3_cache_dir,
            )[0]
        )

    if "deepgo" in feature_types:
        if deepgo_data_path is None:
            raise ValueError("deepgo features require deepgo_data_path, but it was not provided.")
        ddf, _ = features_deepgo(
            domains, deepgo_data_path, device=device, cache_dir=deepgo_cache_dir
        )
        dfs.append(ddf)

    if not dfs:
        raise ValueError(f"No feature extractor matched feature types: {feature_types}.")

    # Stack columns directly to avoid join row-explosion for non-unique HitIDs.
    features_df = pl.concat([dfs[0]] + [df.drop("HitID") for df in dfs[1:]], how="horizontal")
    sanitized = sanitize_feature_names(features_df.columns)
    return features_df.rename(dict(zip(features_df.columns, sanitized, strict=True)))


def inference_pipeline(
    seqs: abc.Iterable[tuple[str, str]] | Path | str | lxc.ChainList,
    model_key: str = "lxt_deepgo",
    models_dir: Path = DEFAULT_MODELS_DIR,
    pipeline: Pipeline = Pipeline(ConfigLoader().pipeline()),
    deepgo_data_path: Path | None = None,
    deepgo_cache_dir: Path | None = None,
    ankh3_cache_dir: Path | None = None,
    device: str = "cuda",
    max_batch_tokens: int = 1024 * 10,
    include_seqs: bool = False,
    include_hit_data: bool = False,
) -> pl.DataFrame:
    """Run the full FKP inference pipeline on a set of protein sequences.

    Discovers PSKD domains, extracts features required by the chosen model
    ensemble, and returns per-domain predictions from every fold as well as a
    consensus label.

    Parameters
    ----------
    seqs
        One of:

        * an iterable of ``(header, sequence)`` string pairs,
        * a path/string pointing to a FASTA file (plain or ``.gz``),
        * a path/string pointing to an **existing directory** of lXtractor
          chain files (as written by ``fkp discover --fmt lxt``),
        * a ``lxc.ChainList`` whose members already carry PSKD child
          domains.

        In the last two cases domain discovery is skipped entirely.
    model_key
        Key identifying the ensemble to load from ``models_dir``.
    models_dir
        Directory containing model ensemble sub-directories.
    pipeline
        Domain discovery pipeline (ignored when pre-discovered chains are
        passed via ``seqs``).
    deepgo_data_path
        DeepGO data directory — required when the chosen model uses deepgo
        features.
    deepgo_cache_dir
        Optional cache directory for DeepGO ESM embeddings.
    ankh3_cache_dir
        Optional directory of pre-computed ANKH3 ``.pt.gz`` embeddings (keyed
        by windowed-sequence hash).  When provided, cached embeddings are
        loaded directly instead of running the model, falling back to live
        computation for any sequences not found in the cache.
    device
        Torch device string (e.g. ``"cuda"`` or ``"cpu"``).
    max_batch_tokens
        Maximum number of tokens per batch for PLM inference.
    include_seqs
        If ``True``, add a ``HitSeq`` column with the extracted domain
        sequence.
    include_hit_data
        If ``True``, add ``HitScore``, ``HitCovHmm``, ``HitCovSeq``, and
        ``HitPvalue`` columns from the HMM hit metadata.

    Returns
    -------
    predictions
        One row per discovered domain with columns: ``ParentID``,
        ``ParentHeader``, ``HitID``, optional hit/seq columns,
        ``Model_N_proba`` per fold, ``proba`` (mean), ``label``
        (``proba >= 0.5``). Empty if no domains were discovered.
    """
    domains = resolve_seqs(seqs, pipeline)
    model = load_ensembles(models_dir)[model_key]
    feature_types = set(model.config.feature_type.split("+"))
    logger.info(
        f"Loaded ensemble '{model_key}' ({len(model.models)} folds, features: {feature_types})"
    )

    if len(domains) == 0:
        logger.warning("No domains discovered — returning empty predictions.")
        return pl.DataFrame()

    # --- assemble features ---------------------------------------------------
    features_df = extract_features(
        domains,
        feature_types,
        deepgo_data_path=deepgo_data_path,
        deepgo_cache_dir=deepgo_cache_dir,
        ankh3_cache_dir=ankh3_cache_dir,
        device=device,
        max_batch_tokens=max_batch_tokens,
    )

    # --- predict -------------------------------------------------------------
    # fold_probas: (n_folds, n_domains)
    fold_probas = model.predict_proba_folds(features_df)
    n_folds = fold_probas.shape[0]
    mean_proba = fold_probas.mean(axis=0)

    rows: dict[str, t.Any] = {
        "ParentID": [d.parent.id for d in domains],
        "ParentHeader": [d.parent.meta.get("header", d.parent.id) for d in domains],
        "HitID": [d.id for d in domains],
    }
    if include_seqs:
        rows["HitSeq"] = [d.seq1 for d in domains]
    if include_hit_data:
        rows["HitScore"] = [d.meta.get(f"{PSKD_NAME}_score") for d in domains]
        rows["HitCovHmm"] = [d.meta.get(f"{PSKD_NAME}_cov_hmm") for d in domains]
        rows["HitCovSeq"] = [d.meta.get(f"{PSKD_NAME}_cov_seq") for d in domains]
        rows["HitPvalue"] = [d.meta.get(f"{PSKD_NAME}_pvalue") for d in domains]
    rows |= {f"Model_{i}_proba": fold_probas[i - 1] for i in range(1, n_folds + 1)}
    rows["proba"] = mean_proba
    rows["label"] = (mean_proba >= 0.5).astype(np.int8)
    return pl.DataFrame(rows)


if __name__ == "__main__":
    # inference_pipeline(
    #     Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/seed_seqs.fasta"),
    #     Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/seed_preds_tmp"),
    #     deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #     deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/deepgo-cache"),
    #     ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/ankh3-cache"),
    # )
    # fp = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_KFPs_seqs.fasta")
    # seqs = ((h.split('|')[0], s) for h, s in read_fasta(fp, strip_id=False))
    # inference_pipeline(
    #     seqs,
    #     Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_KFPs_seqs-predictions"),
    #     deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #     deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/deepgo"),
    #     ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/ankh3"),
    # )
    # fp = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_parent_seqs.fasta")
    # inference_pipeline(
    #     fp,
    #     Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_parent_seqs-predictions"),
    #     deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #     deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/deepgo"),
    #     ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/ankh3"),
    #     max_batch_tokens=1024 * 5
    # )
    # fp = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/tmp_test.fasta")
    # seqs = ((h.split('|')[0], s) for h, s in read_fasta(fp, strip_id=False))
    # inference_pipeline(
    #     seqs,
    #     Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_KFPs_seqs-predictions--tmp-test"),
    #     deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #     deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/deepgo"),
    #     ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/ankh3"),
    # )
    # bp = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_parent_seqs_split")
    # ob = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_parent_seqs-predictions_v2_270426")
    # for fp in tqdm(bp.glob("*.fasta"), "Done fasta"):
    #     op = ob / fp.stem
    #     logger.info(f"Input: {fp.name}. Output: {op}")
    #     op.mkdir(exist_ok=True, parents=True)
    #     inference_pipeline(
    #         fp,
    #         op,
    #         model_key="lxt_deepgo",
    #         deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #         deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/deepgo"),
    #         ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/ankh3"),
    #         max_batch_tokens=1024 * 5,
    #     )
    # seqs = (("4TKP", "MSPHKQFDHLRIPLKEIVSATDNFSDANFIRYDGFGKEYKGQLLQSGRLVDIVARRLDDKNGIGIKEFWMEVSMLCTLEHQNIVSIVGFCDDGDDGEKIVINKLETRGSLRNYLRDPSLTWMRRLQICVGVARALNYIHYDEGRDFSVIHRDIKSSKILLDDNWEAKLYGFELSMNQAAAERNCPCQLSRFYGTEGYMDPTYFKTGSVSHKSDMFSFGVVLIEVLCGKVTEAVNEGEDYLYELAKSHIENGRLYDMVNPGLWKQMDPQSFKIFSEIAYCCLKAEPSERPSIDQILIQLEKALESQQEQENHQEKIEGATSKSLKLAHLQIPLEEIVLATNNFSDANLIGRDGFGKEYKGQLLRSHQSVNIVARRFLSDNSRRESKEFFMEVSMLSKLKHKNLVSIIGFCDENGEKIVINKHEIHGSLYHYLQDPTVTWMRRLQICVGAAHALSYIYYDKRRDFSIIHRNIKSSKILLDEQWEAKLSGFELSITQTASRRDRLCIPADVCGTIGYCDPTYIHSGIVTHKSDIYSFGIVLLEVMCGKPSYDDKLLAPSARSFYEEGRLEDMIDPVLWKQMDPKSFKIFSETAYYCVKEQRQQRPNIHQIVIQLEKALEFQWKHQNPDFISKAHSMVKGMTSKSLKGKNLKHLEIPLIDIQLATENFGKTYLIGSGGYGEVYKAELDHFDSKNLLPLEEKKTREHTKKRATVAIKRILNREDKQGIQGFLAEIEMLTNCKHPNIISLLGFCKEGDHMILVYEHASKGSLSDYLGSIGGKLTNLTWVQRIKICIDIARGLNYLHTKIEDDRRIIHRDIKSDNILLTENWQAKIADFGLSRLRSVKKSQQANKTLNTETLAGTDFYWDPEYFKTGRLKNESDIYSFGVVLFEILSGKLANDEIYTKENINGIAPVARRRFNEGTIREMVDPKLMEETHDNIFTSSRGPDKDSLDTFTKIAYQCVAESQTNRPTAEVIIKELEEALSLQENIKDHLKFSLDDIKTATQDFSHNNLIGHGGFGNVYKGEVTHAKGRSTIAAKRWHGEYEQGEHEFLMELQILLEYKHENCIGLLGYCNEMGEKIIAYEYASRGSLDRYLKDKGLMWMKRLEICIDIASGLDFLHGGGVAQEPVMHRDIKSSNVLLTNDWKGKISDFGLSLISPLNKDIDFVIDNLCGTIGYIDPLYLKLGFLTKESDIYSLGVVLFEILSGRDAYVDYNTHGHLSVLVKNNFNEGKLDEMVFEGIKEQIAPKSLATFQIIAYQCLHDDNKKRPTSRDVLLQLKKSLEFQEDYEIWERKLPNDYEQIFKMSKFSEIYSTEKKKDLHNLLSKGIILQKGTEWFLVGANGKRNQMISAWKFLYKQRQSYKWGYVPYSRFQKVAEMLDFSNLKIKMKIKTQLLSSGVNYGIHLIFRICGPRKSLAKQMYVNLKYKKGRGSETLHAYFATWREDDWMMIELCRFSNDKENIDLEFLLESLSRYYCGSHGIYVEGIEFRAIDNVKHEETDEIQEVQQVLKSDSNMNLMQQLPTNLEEIFKRSENEDGDEKLFLLNEVNGKKYLMLSAKAAVYNYSDVKLFKTKPSIQSRFLEVIELLPQQVLRINCKIKSQMLSRDTDYTCYLVFKLSEKCRGLHCPVKVRNLLHRNKKEVEIIYFRTPNAWNLHDTNQAPQQRPDGWMEVKVWKFNLNHELIKNDSFRVNLKLISYEGTLSGLILCGLEFRPL"), )
    # op = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/4TKP_predictions")
    # inference_pipeline(
    #     seqs,
    #     op,
    #     model_key="lxt_deepgo",
    #     deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #     deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/deepgo"),
    #     ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/ankh3"),
    #     max_batch_tokens=1024 * 5,
    # )
    # bp = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_parent_seqs_split_full_060926")
    # ob = Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/all_parent_seqs-predictions_v3_060926")
    # for fp in tqdm(bp.glob("*.fasta"), "Done fasta"):
    #     op = ob / fp.stem
    #     logger.info(f"Input: {fp.name}. Output: {op}")
    #     op.mkdir(exist_ok=True, parents=True)
    #     df = inference_pipeline(
    #         fp,
    #         model_key="lxt_deepgo",
    #         deepgo_data_path=Path("/home/edik/Projects/Toma/fkp-data/deepgo2/data"),
    #         deepgo_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/deepgo"),
    #         ankh3_cache_dir=Path("/home/edik/Projects/Toma/fkp-data/FKP-paper/cache/ankh3"),
    #         max_batch_tokens=1024 * 5,
    #     )
    #     df.write_csv(op / "predictions.csv")
    pass
