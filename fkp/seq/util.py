"""Helpers for reading ``lXtractor`` chains from disk and initializing them from UniProt."""

from __future__ import annotations

from collections import abc
from io import StringIO
from os import PathLike
from pathlib import Path

from loguru import logger
from lXtractor import chain as lxc
from lXtractor.ext import fetch_uniprot
from lXtractor.util import read_fasta


def read_lxt_chains(
    inp: Path | abc.Iterable[Path], as_chain_list: bool = False, verbose: bool = False
) -> abc.Iterator[lxc.ChainSequence] | lxc.ChainList[lxc.ChainSequence]:
    """Read serialized chain sequences, recovering parent-child links.

    Parameters
    ----------
    inp
        Path(s) to serialized chain sequences.
    as_chain_list
        Materialize the chains into a ``ChainList`` instead of returning a lazy iterator.
    verbose
        Show a progress bar while reading.

    Returns
    -------
    chains
        Chain sequences read from ``inp``.
    """
    io = lxc.ChainIO(verbose=verbose)
    chain_iter = io.read_chain_seq(inp, callbacks=[lxc.recover])
    if as_chain_list:
        return lxc.ChainList(chain_iter)
    else:
        return chain_iter


def init_chains_from_uniprot_ids(
    ids: PathLike | str | list[str], tag: str
) -> lxc.ChainList[lxc.ChainSequence]:
    """Fetch sequences from UniProt and wrap them into chains.

    Parameters
    ----------
    ids
        UniProt accessions, or a path to a text file with one accession per line. A ``str``
        is always interpreted as a path.
    tag
        Label stored in each chain's ``meta["tag"]``.

    Returns
    -------
    chains
        One chain per fetched sequence, named by its UniProt accession.
    """
    if isinstance(ids, (PathLike, str)):
        ids = list(filter(bool, Path(ids).read_text().splitlines()))
    logger.info(f"Parsed {len(ids)} with tag {tag}.")
    fetched = fetch_uniprot(ids)
    fasta = read_fasta(StringIO(fetched))
    fasta = ((x[0].split("|")[1], x[1]) for x in fasta)
    chains = lxc.ChainList(map(lxc.ChainSequence.from_tuple, fasta))
    logger.info(f"Fetched {len(chains)} chains with tag {tag} from UniProt.")
    for c in chains:
        c.meta["tag"] = tag
    return chains


if __name__ == "__main__":
    raise RuntimeError
