from __future__ import annotations

from collections import abc
from io import StringIO
from os import PathLike
from pathlib import Path

from lXtractor import chain as lxc
from lXtractor.ext import fetch_uniprot
from lXtractor.util import read_fasta
from loguru import logger


def read_lxt_chains(
    inp: Path | abc.Iterable[Path], as_chain_list: bool = False, verbose: bool = False
) -> abc.Iterator[lxc.ChainSequence] | lxc.ChainList[lxc.ChainSequence]:
    io = lxc.ChainIO(verbose=verbose)
    chain_iter = io.read_chain_seq(inp, callbacks=[lxc.recover])
    if as_chain_list:
        return lxc.ChainList(chain_iter)
    else:
        return chain_iter


def spawn_offset_child(
    parent: lxc.ChainSequence, domain: lxc.ChainSequence
) -> lxc.ChainSequence:
    start = max(domain.start - BOUNDARY_OFFSET, parent.start)
    end = min(domain.end + BOUNDARY_OFFSET, parent.end)
    return parent.spawn_child(start, end, name=domain.name)


def init_chains_from_uniprot_ids(
    ids: PathLike | str | list[str], tag: str
) -> lxc.ChainList[lxc.ChainSequence]:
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
