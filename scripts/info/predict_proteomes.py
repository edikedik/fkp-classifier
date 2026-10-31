"""Predict pseudokinase status for every PSKD domain in the processed proteomes.

Reads the per-protein lXtractor dumps under ``proteomes_processed/<source>/<proteome>/`` and
runs the ``lxt_deepgo`` ensemble on their pre-discovered PSKD children (no re-discovery), one
CSV per proteome. The output feeds ``build_compositions.py``.

Resumable: proteomes whose CSV already exists and is non-empty are skipped.
"""

from __future__ import annotations

import sys
from pathlib import Path

import lXtractor.chain as lxc
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fkp.constants import PSKD_NAME, data_root
from fkp.inference import inference_pipeline


def proteome_chain_paths(proteome_dir: Path) -> list[Path]:
    """Protein dumps in *proteome_dir* that carry at least one PSKD segment."""
    return [
        p.parent.parent
        for p in proteome_dir.glob(f"*/segments/*{PSKD_NAME}*")
        if (p.parent.parent / "sequence.tsv").is_file()
    ]


def run(
    proteomes_dir: Path,
    output_dir: Path,
    deepgo_data_path: Path,
    deepgo_cache_dir: Path,
    model_key: str = "lxt_deepgo",
    num_proc: int = 10,
    max_batch_tokens: int = 1024 * 5,
) -> None:
    """Write ``<output_dir>/<proteome>.csv`` predictions for each proteome.

    Parameters
    ----------
    proteomes_dir
        ``proteomes_processed`` root with ``<source>/<proteome>/`` sub-directories.
    output_dir
        Destination for per-proteome prediction CSVs.
    deepgo_data_path
        DeepGO-SE data directory.
    deepgo_cache_dir
        Cache for DeepGO ESM embeddings (shared across runs).
    model_key
        Model ensemble to use.
    num_proc
        Workers for reading chain dumps.
    max_batch_tokens
        Maximum tokens per PLM batch.
    """
    io = lxc.ChainIO(num_proc=num_proc)
    output_dir.mkdir(exist_ok=True, parents=True)
    logger.add(output_dir / "log.txt")

    for proteome_dir in tqdm(list(proteomes_dir.glob("*/*")), desc="Proteomes"):
        if not proteome_dir.is_dir():
            continue
        out = output_dir / f"{proteome_dir.name}.csv"
        if out.is_file() and out.stat().st_size > 0:
            logger.info(f"Skipping processed {out.name}")
            continue
        paths = proteome_chain_paths(proteome_dir)
        logger.info(f"{proteome_dir.name}: {len(paths)} input paths: {paths[:10]}...")
        chains = lxc.ChainList(io.read_chain_seq(paths, search_children=True))
        logger.info(f"{proteome_dir.name}: {len(chains)} input chains: {chains[:10]}...")
        inference_pipeline(
            chains,
            model_key=model_key,
            deepgo_data_path=deepgo_data_path,
            deepgo_cache_dir=deepgo_cache_dir,
            max_batch_tokens=max_batch_tokens,
        ).write_csv(out)


if __name__ == "__main__":
    root = data_root()
    paper = root / "FKP-paper"
    run(
        proteomes_dir=root / "proteomes_processed",
        output_dir=paper / "proteomes_processed-predictions",
        deepgo_data_path=root / "deepgo2" / "data",
        deepgo_cache_dir=paper / "cache" / "deepgo",
    )
