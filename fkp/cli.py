"""Command-line interface: ``discover``, ``infer``, ``explain``, and ``fetch-hmms`` commands."""

from __future__ import annotations

import gzip
import sys
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING

import click
import lXtractor.chain as lxc
import lXtractor.ext.hmm as lxh
import polars as pl
from loguru import logger
from more_itertools import consume
from pyhmmer.plan7 import HMMFile

from fkp.config import ConfigLoader
from fkp.constants import CACHE_DIR, DEFAULT_CONFIG_PATH, HMM_DIR_ENV, MSA_PATH, PSKD_NAME
from fkp.seq.pipeline import Pipeline

if TYPE_CHECKING:
    from collections import abc

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_fasta_text(path: Path) -> str:
    """Read FASTA text, decompressing ``.gz`` files."""
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read().decode()
    return path.read_text()


def _iter_chains(fasta_path: Path) -> abc.Iterator[lxc.ChainSequence]:
    """Read a FASTA file (optionally gzipped) into sequence chains.

    Parameters
    ----------
    fasta_path
        Path to a FASTA file; ``.gz`` is decompressed transparently.

    Yields
    ------
    chain
        Chain named after the first header token; the full header is stored in
        ``meta["header"]``.
    """
    from lXtractor.util import read_fasta

    text = _read_fasta_text(fasta_path)
    for header, seq in read_fasta(StringIO(text), strip_id=False):
        cs = lxc.ChainSequence.from_string(seq, name=header.split()[0])
        cs.meta["header"] = header
        yield cs


def _decode(b: bytes | str | None) -> str:
    """Decode bytes to ``str``, mapping ``None`` to an empty string."""
    if b is None:
        return ""
    return b.decode() if isinstance(b, bytes) else b


def _load_hmm(spec: str, domain_name: str = "") -> tuple[lxh.PyHMMer, str]:
    """Resolve an HMM spec into a ``PyHMMer`` object and an assign name.

    Accepts a path to a FASTA/MSA (builds HMM), a ``.hmm`` file (loads
    directly), or a Pfam accession string such as ``PF00069``.

    Name resolution order (``domain_name`` overrides all):

    - FASTA/MSA: default MSA → ``PSKD_NAME``; custom → file stem
    - .hmm file: HMM name → HMM accession → file stem
    - Pfam accession: HMM name → HMM accession → the accession string

    Parameters
    ----------
    spec
        Path to a FASTA/MSA or ``.hmm`` file, or a Pfam accession.
    domain_name
        Explicit name for discovered domains; empty to derive it from ``spec``.

    Returns
    -------
    hmm
        Profile HMM wrapper used for discovery.
    name
        Name assigned to discovered domains.

    Raises
    ------
    click.BadParameter
        If ``spec`` is an existing file with an unsupported extension.
    """
    from lXtractor.util import read_fasta

    p = Path(spec)
    if p.exists():
        sfx = p.suffix.lower()
        if sfx in (".fasta", ".fa", ".msa"):
            derived = PSKD_NAME if p == MSA_PATH else p.stem
            name = domain_name or derived
            return lxh.PyHMMer.from_msa(read_fasta(p, strip_id=False), name, "amino"), name
        if sfx == ".hmm":
            with HMMFile(p) as f:
                pyhmm = lxh.PyHMMer(next(iter(f)))
            derived = _decode(pyhmm.hmm.name) or _decode(pyhmm.hmm.accession) or p.stem
            return pyhmm, domain_name or derived
        raise click.BadParameter(f"Unsupported HMM file extension: {p.suffix!r}")

    from lXtractor.ext import Pfam

    pyhmm = Pfam()[spec]
    derived = _decode(pyhmm.hmm.name) or _decode(pyhmm.hmm.accession) or spec
    return pyhmm, domain_name or derived


def _iter_domain_records(chains: lxc.ChainList) -> abc.Iterator[dict[str, object]]:
    """Flatten discovered domains into per-domain table rows.

    Parameters
    ----------
    chains
        Parent chains with discovered domains as children.

    Yields
    ------
    record
        Row with parent and domain IDs, domain boundaries and sequence, and hit statistics.
    """
    for parent in chains:
        parent_id = parent.meta.get("header", parent.id)
        for domain in parent.children:
            name = domain.name
            yield {
                "parent_id": parent_id,
                "domain_id": domain.id,
                "is_target": domain.meta.get("is_target", False),
                "domain_start": domain.start,
                "domain_end": domain.end,
                "domain_seq": domain.seq1,
                "score": domain.meta.get(f"{name}_score"),
                "cov_hmm": domain.meta.get(f"{name}_cov_hmm"),
                "cov_seq": domain.meta.get(f"{name}_cov_seq"),
                "pvalue": domain.meta.get(f"{name}_pvalue"),
                "merged": domain.meta.get("merged", False),
            }


def _warn_if_output_exists(output: Path, fmt: str) -> None:
    """Warn when ``output`` already exists and may be overwritten.

    Parameters
    ----------
    output
        Intended output path.
    fmt
        Output format; ``"lxt"`` means ``output`` is a directory.
    """
    if fmt == "lxt":
        if output.is_dir() and any(output.iterdir()):
            logger.warning(
                f"Output directory {output} is not empty; existing files may be overwritten."
            )
    elif output.exists():
        logger.warning(f"Output file {output} already exists; will overwrite.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@click.group()
def fkp() -> None:
    """FKP Classifier: protein kinase domain discovery and classification."""


@fkp.command("discover")
@click.argument("fasta", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option(
    "--fmt",
    type=click.Choice(["csv", "fasta", "lxt"]),
    default="csv",
    show_default=True,
    help="Output format. 'lxt' writes a directory of lXtractor chain files.",
)
@click.option(
    "-c",
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=str(DEFAULT_CONFIG_PATH),
    show_default=True,
    help="YAML config file.",
)
@click.option(
    "--hmm",
    metavar="HMM",
    default=str(MSA_PATH),
    show_default=True,
    help=(
        "HMM source: path to a FASTA/MSA (builds HMM from alignment), "
        "path to a .hmm file, or a Pfam accession such as PF00069."
    ),
)
@click.option("--is-plant", is_flag=True, help="Enable plant-specific PKfam annotation.")
@click.option(
    "--skip-annotation",
    is_flag=True,
    help="Skip Pfam/KinCore annotation; run PK domain discovery only.",
)
@click.option(
    "--num-proc",
    type=int,
    default=1,
    show_default=True,
    help="Parallel workers. Pass 0 to use all available CPUs.",
)
@click.option(
    "--min-domains",
    type=int,
    default=1,
    show_default=True,
    help="Minimum PKD domains per sequence to be retained.",
)
@click.option(
    "--domain-name",
    default="",
    show_default=False,
    help=(
        "Override the internal name assigned to discovered domains. "
        "Defaults: default MSA → 'PSKD'; custom MSA → file stem; "
        ".hmm/.Pfam → name/accession stored in the HMM."
    ),
)
def discover_cmd(
    fasta: Path,
    output: Path,
    fmt: str,
    config: Path,
    hmm: str,
    is_plant: bool,
    skip_annotation: bool,
    num_proc: int,
    min_domains: int,
    domain_name: str,
) -> None:
    """Discover target domains (default: protein kinase) in FASTA and write results to OUTPUT.

    OUTPUT is a file path for --fmt csv/fasta, or a directory for --fmt lxt.
    """
    _warn_if_output_exists(output, fmt)

    cfg = ConfigLoader(config).pipeline()
    cfg.num_proc = num_proc
    cfg.min_domains = min_domains
    cfg.PKD_HMM, cfg.PKD_ASSIGN_NAME = _load_hmm(hmm, domain_name)

    pipeline = Pipeline(cfg)

    chains = lxc.ChainList(_iter_chains(fasta))
    logger.info(f"Loaded {len(chains)} sequences from {fasta.name}.")

    result = pipeline.run(chains, is_plant=is_plant, just_discover=skip_annotation)
    logger.info(f"{len(result)} chains with PKD hits.")

    match fmt:
        case "csv":
            records = list(_iter_domain_records(result))
            pl.DataFrame(records).write_csv(output)
            logger.info(f"Wrote {len(records)} domain rows → {output}")
        case "fasta":
            result.collapse_children().to_fasta(output)
            logger.info(f"Wrote domain FASTA → {output}")
        case "lxt":
            output.mkdir(parents=True, exist_ok=True)
            consume(lxc.ChainIO(verbose=False).write(result, output, write_children=True))
            logger.info(f"Wrote lXtractor chains → {output}")


@fkp.command("infer")
@click.argument("input_path", default="-", metavar="INPUT")
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output CSV path. Writes to stdout if omitted.",
)
@click.option(
    "--deepgo-data",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="DeepGO data directory (go.obo, model files, etc.).",
)
@click.option(
    "--deepgo-cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Cache dir for DeepGO ESM embeddings. Defaults to ~/.cache/fkp/deepgo.",
)
@click.option(
    "--lxt-save",
    type=click.Path(path_type=Path),
    default=None,
    help="Save discovery results in lXtractor format to this directory.",
)
@click.option("--include-seqs", is_flag=True, help="Add a HitSeq column with domain sequences.")
@click.option("--include-hit-data", is_flag=True, help="Add hit score and coverage columns.")
@click.option(
    "-c",
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=str(DEFAULT_CONFIG_PATH),
    show_default=True,
    help="YAML config file.",
)
@click.option(
    "--num-proc",
    type=int,
    default=1,
    show_default=True,
    help="Parallel workers for discovery. Pass 0 to use all available CPUs.",
)
@click.option("--device", default="cuda", show_default=True, help="Torch device string.")
def infer_cmd(
    input_path: str,
    output: Path | None,
    deepgo_data: Path,
    deepgo_cache: Path | None,
    lxt_save: Path | None,
    include_seqs: bool,
    include_hit_data: bool,
    config: Path,
    num_proc: int,
    device: str,
) -> None:
    """Run FKP inference on protein sequences and write per-domain predictions.

    INPUT can be a FASTA file path, '-' for stdin, or a directory of lXtractor
    chain files produced by 'fkp discover --fmt lxt' (domain discovery is
    skipped in the latter case).
    """

    from fkp.inference import discover, inference_pipeline

    if deepgo_cache is None:
        deepgo_cache = Path.home() / ".cache" / "fkp" / "deepgo"
    deepgo_cache.mkdir(parents=True, exist_ok=True)

    cfg = ConfigLoader(config).pipeline()
    cfg.num_proc = num_proc
    pipeline = Pipeline(cfg)

    # Resolve input: lxt dir bypasses discovery; file/stdin runs it.
    input_p = None if input_path == "-" else Path(input_path)

    if input_p is not None and input_p.is_dir():
        seqs_arg = input_p  # inference_pipeline handles lxt dir dispatch
    else:
        if input_p is None:
            from lXtractor.util import read_fasta as _read_fasta

            seqs_input = _read_fasta(sys.stdin, strip_id=False)
        else:
            seqs_input = input_p  # discover handles .gz internally

        chains_for_save, _ = discover(seqs_input, pipeline)

        if lxt_save is not None:
            lxt_save.mkdir(parents=True, exist_ok=True)
            consume(
                lxc.ChainIO(verbose=False).write(chains_for_save, lxt_save, write_children=True)
            )
            logger.info(f"Saved {len(chains_for_save)} chains → {lxt_save}")

        seqs_arg = chains_for_save  # ChainList; inference_pipeline skips rediscovery

    result = inference_pipeline(
        seqs=seqs_arg,
        pipeline=pipeline,
        deepgo_data_path=deepgo_data,
        deepgo_cache_dir=deepgo_cache,
        device=device,
        include_seqs=include_seqs,
        include_hit_data=include_hit_data,
    )

    if output is None:
        result.write_csv(sys.stdout)
    else:
        _warn_if_output_exists(output, "csv")
        result.write_csv(output)
        logger.info(f"Wrote {len(result)} predictions → {output}")


@fkp.command("explain")
@click.argument("input_path", default="-", metavar="INPUT")
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output CSV path. Writes to stdout if omitted.",
)
@click.option(
    "--model-key",
    default="lxt_deepgo",
    show_default=True,
    help="Ensemble key under the models directory.",
)
@click.option(
    "--deepgo-data",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="DeepGO data directory. Required for models with deepgo features.",
)
@click.option(
    "--deepgo-cache",
    type=click.Path(path_type=Path),
    default=None,
    help="Cache dir for DeepGO ESM embeddings. Defaults to ~/.cache/fkp/deepgo.",
)
@click.option(
    "-c",
    "--config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=str(DEFAULT_CONFIG_PATH),
    show_default=True,
    help="YAML config file.",
)
@click.option(
    "--num-proc",
    type=int,
    default=1,
    show_default=True,
    help="Parallel workers for discovery. Pass 0 to use all available CPUs.",
)
@click.option("--device", default="cpu", show_default=True, help="Torch device string.")
@click.option("--go-desc", is_flag=True, help="Add GODescription column for GO features.")
@click.option("--nopbar", is_flag=True, help="Suppress progress bar.")
def explain_cmd(
    input_path: str,
    output: Path | None,
    model_key: str,
    deepgo_data: Path | None,
    deepgo_cache: Path | None,
    config: Path,
    num_proc: int,
    device: str,
    go_desc: bool,
    nopbar: bool,
) -> None:
    """Compute per-feature Shapley attributions for protein sequences.

    INPUT can be a FASTA file path, '-' for stdin, or a directory of lXtractor
    chain files produced by 'fkp discover --fmt lxt' (domain discovery is
    skipped in the latter case).
    """
    from fkp.explain import explain_pipeline

    if deepgo_cache is None:
        deepgo_cache = Path.home() / ".cache" / "fkp" / "deepgo"
    deepgo_cache.mkdir(parents=True, exist_ok=True)

    cfg = ConfigLoader(config).pipeline()
    cfg.num_proc = num_proc
    pipeline = Pipeline(cfg)

    input_p = None if input_path == "-" else Path(input_path)
    if input_p is not None and input_p.is_dir():
        seqs_arg = input_p
    elif input_p is None:
        from lXtractor.util import read_fasta as _read_fasta

        seqs_arg = list(_read_fasta(sys.stdin, strip_id=False))
    else:
        seqs_arg = input_p

    result, _ = explain_pipeline(
        seqs=seqs_arg,
        model_key=model_key,
        pipeline=pipeline,
        deepgo_data_path=deepgo_data,
        deepgo_cache_dir=deepgo_cache,
        device=device,
        go_desc=go_desc,
        nopbar=nopbar,
    )

    if output is None:
        result.write_csv(sys.stdout)
    else:
        _warn_if_output_exists(output, "csv")
        result.write_csv(output)
        logger.info(f"Wrote {len(result)} attribution rows → {output}")


@fkp.command("fetch-hmms")
@click.option(
    "--dest",
    type=click.Path(file_okay=False, path_type=Path),
    default=str(CACHE_DIR / "hmm"),
    show_default=True,
    help=f"Target directory. Non-default locations must be exported as ${HMM_DIR_ENV}.",
)
@click.option("--overwrite", is_flag=True, help="Re-download even if the HMMs are present.")
def fetch_hmms_cmd(dest: Path, overwrite: bool) -> None:
    """Download the annotation HMMs (Pfam, KinCore, plant PK families) used by 'discover'.

    Otherwise, they are fetched automatically on first annotation; 'infer' and 'explain'
    do not need them.
    """
    from fkp.assets import fetch_hmms

    path = fetch_hmms(dest, overwrite=overwrite)
    click.echo(path)
    if path != CACHE_DIR / "hmm":
        click.echo(f"export {HMM_DIR_ENV}={path}", err=True)
