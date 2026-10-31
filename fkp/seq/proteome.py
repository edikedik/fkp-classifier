from __future__ import annotations

import gzip
import re
import typing as t
from abc import abstractmethod, ABCMeta
from collections import abc
from io import StringIO
from itertools import chain
from pathlib import Path

import lXtractor.chain as lxc
from lXtractor.util import read_fasta
from loguru import logger
from more_itertools import partition

_T = t.TypeVar("_T")


def read_fasta_gz(p: Path):
    """Read FASTA file from gzip archive."""
    with gzip.open(p, "rb") as f:
        text = f.read().decode("utf-8")
        yield from read_fasta(StringIO(text), strip_id=False)


def select_transcripts_by_meta(
    chains: abc.Iterable[lxc.ChainSequence],
) -> abc.Iterable[lxc.ChainSequence]:
    """Select longest transcript for each gene."""

    def get_transcript(c: lxc.ChainSequence) -> str:
        return c.meta.get("transcript", c.name)

    chains = lxc.ChainList(chains)
    for g, gg in chains.sort(get_transcript).groupby(get_transcript):
        sel_transcript = max(gg, key=len)
        sel_transcript.meta["num_transcripts"] = len(gg)
        yield sel_transcript


def normalize_name(name: str) -> str:
    """Normalize sequence name by replacing problematic characters."""
    return name.replace("|", "_").replace("\\", "_").replace(" ", "_")


def validate_sequence(seq: str) -> str:
    """Validate and clean protein sequence."""
    seq = seq.removesuffix("*")
    valid_aa = set("ACDEFGHIKLMNPQRSTVWYX")
    invalid_chars = set(seq.upper()) - valid_aa
    if invalid_chars:
        logger.warning(f"Invalid characters in sequence: {invalid_chars}")
    return seq.upper()


class Proteome(metaclass=ABCMeta):
    def __init__(self, fasta_path: Path):
        self.fasta_path = fasta_path
        self.file_meta: dict[str, t.Any] = self.parse_filename(fasta_path.name)
        self.file_meta["filename"] = fasta_path.name
        self.file_meta["parent_filename"] = fasta_path.parent.name
        self._prefix = f"Proteome({fasta_path.name})"

    @abstractmethod
    def init_chain_sequence(
        self, fasta_item: tuple[str, str]
    ) -> lxc.ChainSequence | None: ...

    @staticmethod
    @abstractmethod
    def parse_filename(filename: str) -> dict[str, t.Any]: ...

    @staticmethod
    def select_transcripts(chains: _T) -> _T:
        return chains

    def preprocess(self) -> lxc.ChainList[lxc.ChainSequence]:
        if self.fasta_path.name.endswith(".gz"):
            fasta_iter = read_fasta_gz(self.fasta_path)
        else:
            fasta_iter = read_fasta(self.fasta_path, strip_id=False)
        chains = list(map(self.init_chain_sequence, fasta_iter))
        logger.info(f"{self._prefix} initial chains = {len(chains)}")
        chains = lxc.ChainList(self.select_transcripts(chains))
        logger.info(f"{self._prefix} selected transcripts; chains = {len(chains)}")
        return chains


class EnsemblProteome(Proteome):
    """Proteome from Ensembl database."""

    @staticmethod
    def parse_filename(filename: str) -> dict[str, t.Any]:
        parts = filename.split(".")
        organism = parts[0] if parts else filename

        meta = {"organism": organism, "source": "Ensembl"}

        if len(parts) > 1:
            meta["genome_version"] = parts[1]

        return meta

    @staticmethod
    def select_transcripts(
        chains: abc.Iterable[lxc.ChainSequence],
    ) -> abc.Iterator[lxc.ChainSequence]:
        w_gene, wo_gene = partition(lambda x: x.meta["gene"] is None, chains)
        w_gene = lxc.ChainList(w_gene).sort(lambda x: x.meta['gene'])
        groups = w_gene.groupby(lambda x: x.meta['gene'])
        w_gene_selected = (max(gg, key=len) for _, gg in groups)
        yield from chain(w_gene_selected, wo_gene)

    def init_chain_sequence(
        self, fasta_item: tuple[str, str]
    ) -> lxc.ChainSequence | None:
        header, seq = fasta_item

        seq = validate_sequence(seq)
        if len(seq) == 0:
            return None

        try:
            gene = re.findall(r"gene:(\S+)", header)[0]
        except IndexError:
            gene = None

        try:
            transcript = re.findall(r"transcript:(\S+)", header)[0]
        except IndexError:
            transcript = None

        try:
            protein_id = re.findall(r"protein_id:(\S+)", header)[0]
        except IndexError:
            protein_id = None

        description = None
        desc_match = re.search(r"description:([^[]+)", header)
        if desc_match:
            description = desc_match.group(1).strip()

        seq_id = normalize_name(header.split()[0])
        cs = lxc.ChainSequence.from_string(seq, name=seq_id)
        cs.meta.update(self.file_meta)
        cs.meta.update(
            dict(
                gene=gene,
                transcript=transcript,
                protein_id=protein_id,
                description=description,
                header=header,
            )
        )
        return cs


class NCBIProteome(Proteome):
    """Proteome from NCBI database."""

    @staticmethod
    def parse_filename(filename: str) -> dict[str, t.Any]:
        parts = filename.split("_")
        organism = parts[0] if parts else filename

        meta = {"organism": organism, "source": "NCBI"}

        if len(parts) > 1:
            meta["assembly_accession"] = "_".join(parts[:2])

        return meta

    def init_chain_sequence(
        self, fasta_item: tuple[str, str]
    ) -> lxc.ChainSequence | None:
        header, seq = fasta_item

        seq = validate_sequence(seq)
        if len(seq) == 0:
            return None

        seq_id = normalize_name(header.split()[0].split(':')[0])
        cs = lxc.ChainSequence.from_string(seq, name=seq_id)
        cs.meta.update(self.file_meta)
        cs.meta.update(dict(header=header))
        return cs

    def preprocess(self) -> lxc.ChainList[lxc.ChainSequence]:
        chains = super().preprocess()
        initial_count = len(chains)
        chains = chains.filter(lambda c: "partial" not in c.meta["header"].lower())
        filtered_count = initial_count - len(chains)
        if filtered_count > 0:
            logger.info(f"{self._prefix} filtered {filtered_count} partial sequences")
        return chains


class PhytozomeProteome(Proteome):
    """Proteome from Phytozome database."""

    @staticmethod
    def parse_filename(filename: str) -> dict[str, t.Any]:
        parts = filename.split("_")
        organism = parts[0] if parts else filename

        meta = {"organism": organism, "source": "Phytozome"}

        if len(parts) > 2:
            meta["annotation_version"] = parts[2].split(".")[0]

        return meta

    @staticmethod
    def select_transcripts(
        chains: abc.Iterable[lxc.ChainSequence],
    ) -> abc.Iterator[lxc.ChainSequence]:
        yield from select_transcripts_by_meta(chains)

    def init_chain_sequence(
        self, fasta_item: tuple[str, str]
    ) -> lxc.ChainSequence | None:
        header, seq = fasta_item
        seq_id_original = header.split()[0]
        seq_id = normalize_name(seq_id_original)

        seq = validate_sequence(seq)
        if len(seq) == 0:
            return None

        meta = {"name_original": seq_id_original}

        transcript = None
        if "transcript" in header:
            try:
                transcript = re.findall(r"transcript=(\S+)", header)[0]
            except IndexError:
                pass
        if transcript is None:
            transcript = seq_id

        meta["transcript"] = transcript

        if "locus" in header:
            try:
                locus = re.findall(r"locus=(\S+)", header)[0]
                meta["locus"] = locus
            except IndexError:
                pass

        if "pacid" in header:
            try:
                pacid = re.findall(r"pacid=(\S+)", header)[0]
                meta["pacid"] = pacid
            except IndexError:
                pass

        if "geneName" in header:
            try:
                gene_name = re.findall(r"geneName=(\S+)", header)[0]
                meta["gene_name"] = gene_name
            except IndexError:
                pass

        meta["header"] = header
        cs = lxc.ChainSequence.from_string(seq, name=seq_id)
        cs.meta.update(self.file_meta)
        cs.meta.update(meta)
        return cs


class UniProtProteome(Proteome):
    """Proteome from UniProt database."""

    @staticmethod
    def parse_filename(filename: str) -> dict[str, t.Any]:
        if "UP0000" in filename:
            parts = filename.split("_")
            proteome_id = parts[0]
            taxon_id = parts[1].split(".")[0] if len(parts) > 1 else None
            return {
                "proteome_id": proteome_id,
                "taxon_id": taxon_id,
                "source": "UniProt",
            }
        else:
            return {"source": "UniProt"}

    def init_chain_sequence(
        self, fasta_item: tuple[str, str]
    ) -> lxc.ChainSequence | None:
        header, seq = fasta_item

        seq = validate_sequence(seq)
        if len(seq) == 0:
            return None

        parts = header.split("|")
        if len(parts) >= 3:
            database = parts[0][1:]
            accession = parts[1]
            entry_name = parts[2].split()[0]
        else:
            database = "unknown"
            accession = header.split()[0][1:]
            entry_name = accession

        organism = None
        gene_name = None
        protein_name = None

        os_match = re.search(r"OS=([^=]+?)(?:\s+[A-Z]{2}=|$)", header)
        if os_match:
            organism = os_match.group(1).strip()

        gn_match = re.search(r"GN=([^=]+?)(?:\s+[A-Z]{2}=|$)", header)
        if gn_match:
            gene_name = gn_match.group(1).strip()

        name_match = re.search(rf"{re.escape(entry_name)}\s+(.+?)\s+OS=", header)
        if name_match:
            protein_name = name_match.group(1).strip()

        seq_id = normalize_name(accession)
        cs = lxc.ChainSequence.from_string(seq, name=seq_id)
        cs.meta.update(self.file_meta)
        cs.meta.update(
            dict(
                database=database,
                accession=accession,
                entry_name=entry_name,
                organism=organism,
                gene_name=gene_name,
                protein_name=protein_name,
                header=header,
            )
        )
        return cs


def get_proteome_class(fasta_path: Path) -> type[Proteome]:
    """Automatically determine proteome type from file path."""
    filename = fasta_path.name.lower()

    if "ensembl" in filename or "pep.all" in filename:
        return EnsemblProteome
    elif "uniprot" in filename or filename.startswith("up00"):
        return UniProtProteome
    elif "phytozome" in filename or "protein.fa" in filename:
        return PhytozomeProteome
    elif "ncbi" in filename or "gcf_" in filename or "gca_" in filename:
        return NCBIProteome
    else:
        logger.warning(
            f"Could not automatically determine proteome type for "
            f"{filename}, using NCBIProteome"
        )
        return NCBIProteome


if __name__ == "__main__":
    raise RuntimeError
