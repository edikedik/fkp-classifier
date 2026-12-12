"""Stage 1: build the seed PSKD dataset from curated UniProt IDs.

Steps
-----
1. Fetch the sequences of ``initial/train_uniprot_ids_updated.csv`` from UniProt
   (``category`` ``psk`` → label 1, ``pk`` → label 0).
2. Run the FKP pipeline: PSKD discovery + fragment joining, post-join filter, Pfam /
   KinCore / plant PK-family annotation, overlap resolution.
3. Resolve proteins with >1 PSKD (:func:`resolve_multiple_hits`).
4. Cluster PSKDs with CD-HIT at 50–99 % identity (CV grouping).

Outputs (``train/dataset/``)
----------------------------
- ``sequence_dataset.csv`` one row per seed PSKD: sequences, label, cluster columns
- ``domain_info.csv``      all annotated segments per parent protein
- ``hit_chains/``          lXt dumps of seed PSKDs (read by ``orthologs/featurize.py``)
- ``hit_chains_offset/``   PSKDs extended N-terminally (see :func:`get_offset_parent`)
- ``full_chains/``         parent proteins with all annotated children

Not reproducible at HEAD: the frozen ``sequence_dataset.csv`` (561 IDs → 509 PSKDs)
was made with pre-refactor discovery thresholds; a rerun gives 496 PSKDs, and 17 input
accessions have since been removed from UniProt.
"""

from __future__ import annotations

import operator as op
import sys
from collections import abc
from functools import reduce
from os import PathLike
from pathlib import Path

import lXtractor.chain as lxc
import polars as pl
from easydict import EasyDict
from loguru import logger
from more_itertools import consume

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fkp.config import ConfigLoader
from fkp.constants import PSKD_NAME, data_root
from fkp.seq.annotation import Annotator
from fkp.seq.clustering import cluster_cdhit
from fkp.seq.discovery import PKDiscoverer
from fkp.seq.pipeline import Pipeline
from fkp.seq.util import init_chains_from_uniprot_ids

# Pseudokinases with >1 PSKD (e.g., JAK pseudokinase + kinase tandems) → index (by start)
# of the PSKD that keeps the PSK label; the other PSKDs are relabeled as functional.
PSK_MULTI_HITS = {
    "A8DYP0": 0,
    "P15442": 0,
    "P23458": 0,
    "P29597": 0,
    "P52333": 0,
    "Q8L3P8": 0,
    "Q9QZ05": 0,
}


def load_input_chains(ds_path: Path) -> lxc.ChainList[lxc.ChainSequence]:
    df = parse_ids(ds_path)
    logger.info(
        f"Loaded dataset with {len(df)} records and {df['UniProt_ID'].n_unique()} "
        f"unique UniProt IDs. Categories: {df['category'].value_counts()}. "
        f"Labels: {df['label'].value_counts()}. "
    )
    chain_groups = (
        init_chains_from_uniprot_ids(gg["UniProt_ID"].to_list(), g[0])
        for g, gg in df.group_by("category")
    )
    chains = reduce(op.add, chain_groups)
    for c in chains:
        c.meta["label"] = int(c.meta["tag"] == "psk")
    logger.info(f"Initialized {len(chains)} chains.")
    return chains


def parse_ids(path: Path):
    return pl.read_csv(path).with_columns(
        pl.col("category").eq("psk").cast(pl.Int32).alias("label")
    )


def resolve_multiple_hits(chains: lxc.ChainList[lxc.ChainSequence]):
    # Multi-PSKD pseudokinases: relabel non-pseudokinase PSKDs per PSK_MULTI_HITS.
    # Multi-PSKD functional kinases: drop the whole protein (ambiguous labels).
    chains_multi_hits = chains.filter(lambda x: len(x.children[PSKD_NAME]) > 1)
    logger.info(f"{len(chains_multi_hits)} chains with multiple hits: {chains_multi_hits}")
    multi_hit_ids = {c.name for c in chains_multi_hits}
    overlap = set(PSK_MULTI_HITS) & multi_hit_ids
    logger.info(f"Found {len(overlap)} known multi-hit chains: {overlap}")
    for c in chains_multi_hits:
        if c.meta["tag"] == "psk":
            children = sorted(c.children[PSKD_NAME], key=lambda x: x.start)
            for i, hit in enumerate(children):
                if PSK_MULTI_HITS[c.name] != i:
                    hit.meta["tag"] = "pk"
                    hit.meta["label"] = 0
                    logger.info(f"Tagged {hit} from a multi-hit chain {c} as `PK`")
        else:
            chains.remove(c)
            logger.info(f"Removed an unknown multi-hit chain {c}")


def run_pipeline(
    chains: abc.Sequence[lxc.ChainSequence],
) -> lxc.ChainList[lxc.ChainSequence]:
    chains = lxc.ChainList(chains)
    cfg = ConfigLoader().pipeline()
    cfg["annotation"]["num_proc"] = 20
    pipeline = Pipeline(cfg)
    chains = pipeline.run(chains, is_plant=True)
    resolve_multiple_hits(chains)
    return chains


# run_discovery / run_annotation: older two-step variant of run_pipeline; unused.
def run_discovery(
    chains: abc.Sequence[lxc.ChainSequence],
) -> lxc.ChainList[lxc.ChainSequence]:
    chains = lxc.ChainList(chains)
    # for i, c in enumerate(chains):
    #     logger.info(f"Chain example {i}. ID={c.id}. Tag={c.meta['tag']}, Seq={c.seq1}")
    cfg = ConfigLoader().discovery()
    discoverer = PKDiscoverer(cfg, pyhmm=None)
    consume(discoverer.annotate(chains))
    resolve_multiple_hits(chains)
    hits = chains.get_level(1)[PSKD_NAME]
    return hits


def run_annotation(chains: abc.Sequence[lxc.ChainSequence]) -> None:
    chains = lxc.ChainList(chains)
    cfg = EasyDict({"min_cov_hmm": 0.7, "max_pvalue": 1e-3})
    annotator = Annotator(cfg)
    ann_keys = ["pfam_domain", "pfam_family", "pfam_motif", "plant_pkfam"]
    consume(annotator.annotate(ann_keys, chains))


def get_offset_parent(hit: lxc.ChainSequence, offset: int = 100):
    # NB: the end is min(hit.end, ...) == hit.end, so the extension is N-terminal only.
    # Spawned as a parent child, so it also shows up in domain_info.csv and full_chains/.
    assert hit.parent is not None
    return hit.parent.spawn_child(
        start=max(1, hit.start - offset),
        end=min(hit.end, hit.end + offset),
        name=PSKD_NAME,
        # keep=False,
    )


def agg_domain_info(chains: abc.Iterable[lxc.ChainSequence]) -> pl.DataFrame:
    def iter_rows():
        for c in chains:
            for cc in c.children:
                cat = cc.categories[0] if cc.categories else "NA"
                yield {
                    "ParentID": c.id,
                    "ParentName": c.name,
                    "ParentLabel": c.meta["label"],
                    "SegmentID": cc.id,
                    "SegmentName": cc.name,
                    "SegmentCategory": cat,
                }

    return pl.DataFrame(iter_rows())


def run(ids_ds_path: Path, output_base: PathLike[str] | str | Path):

    chains = load_input_chains(ids_ds_path)
    initial_psk_ids = {c.name for c in chains if c.meta["label"] == 1}

    chains = run_pipeline(chains)
    hits = chains.get_level(1)[PSKD_NAME]

    # hits = run_discovery(chains)
    # run_annotation(chains)
    labels = [c.meta["label"] for c in hits]

    processed_psk_ids = {
        c.parent.name for c in hits if c.meta["label"] == 1 and c.parent is not None
    }
    not_processed_psk = initial_psk_ids - processed_psk_ids
    if not_processed_psk:
        logger.warning(
            f"{len(not_processed_psk)} PSK chains failed "
            f"at discovery stage: {not_processed_psk}"
        )

    hits_offset = hits.apply(get_offset_parent)  # pyrefly: ignore

    df = pl.DataFrame(
        {
            "HitID": [x.id for x in hits],
            "HitOffsetID": [x.id for x in hits_offset],
            "HitSeq": [x.seq1 for x in hits],
            "HitOffsetSeq": [x.seq1 for x in hits_offset],
            "HitParentSeq": [x.parent.seq1 for x in hits if x.parent is not None],
            "Label": labels,
        }
    )

    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
    for threshold in thresholds:
        for group_name, group in (("Hits", hits), ("HitsOffset", hits_offset)):
            ts_perc = int(threshold * 100)
            col_name = f"C{ts_perc}_{group_name}"
            clusters = cluster_cdhit(group, threshold)
            df = df.with_columns(pl.Series(col_name, clusters))

            logger.info(
                f"{len(set(clusters))} clusters in group {group_name} " f"at threshold {threshold}"
            )

    dfd = agg_domain_info(chains)

    output_base = Path(output_base)
    output_base.mkdir(parents=True, exist_ok=True)

    df.write_csv(output_base / "sequence_dataset.csv")
    dfd.write_csv(output_base / "domain_info.csv")

    io = lxc.ChainIO()
    consume(io.write(hits, output_base / "hit_chains", overwrite=True))
    consume(io.write(hits_offset, output_base / "hit_chains_offset", overwrite=True))
    consume(io.write(chains, output_base / "full_chains", overwrite=True, write_children=True))

    logger.info(f"Done processing. Wrote results to {output_base}")


if __name__ == "__main__":

    root = data_root()
    ids_path = root / "initial" / "train_uniprot_ids_updated.csv"
    out_path = root / "train" / "dataset"
    run(ids_path, out_path)
