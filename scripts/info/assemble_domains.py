"""Assemble all annotated domains from lXtractor protein-wise dumps.
For ensemble proteomes, deduplicates genes by selecting the largest
transcript per gene.
"""
from collections import abc
from pathlib import Path

import lXtractor.chain as lxc
import polars as pl
from lXtractor.util import apply


def extract_organism_from_path(proteome_path: Path) -> str:
    """Extract organism name from proteome path structure."""
    parent_name = proteome_path.parent.name
    name = proteome_path.name

    if "ensembl" in parent_name.lower():
        return name.split(".")[0].replace("_", " ")
    elif "ncbi" in parent_name.lower():
        return name.replace("_", " ")
    elif "phytozome" in parent_name.lower():
        return name.split("_")[0]

    return name.replace("_", " ")


def find_proteome_directories(results_base: Path) -> list[Path]:
    """Find all proteome directories."""
    proteome_dirs = []
    # Look for directories that contain protein subdirectories with '|' in their names
    for db_dir in results_base.iterdir():
        if db_dir.is_dir():  # e.g., Phytozome, EnsemblPlants, etc.
            for proteome_dir in db_dir.iterdir():
                if proteome_dir.is_dir():
                    # Check if this directory contains protein directories with '|' in names
                    if any(
                        subdir.is_dir() and "|" in subdir.name for subdir in proteome_dir.iterdir()
                    ):
                        proteome_dirs.append(proteome_dir)
    return sorted(set(proteome_dirs))


def select_largest_transcript(
    chains: lxc.ChainList[lxc.ChainSequence],
) -> abc.Iterator[lxc.ChainSequence]:
    groups = chains.sort(lambda x: x.meta["gene"]).groupby(lambda x: x.meta["gene"])
    for g, gg in groups:
        # g: str # Gene name
        # gg: list[lxc.ChainSequence] # a list of grouped chain sequencesL
        if len(gg) == 1:
            yield gg[0]
        else:
            yield max(sorted(gg, key=lambda x: x.name), key=len)


def get_meta_field(meta: dict, name: str) -> str:
    for k, v in meta.items():
        if name in k:
            return v
    return ""


def make_summary(chains: lxc.ChainList[lxc.ChainSequence]) -> pl.DataFrame:
    def iter_rows():
        for c in chains.collapse_children():
            category = "PSKD" if "PSKD" in c.name else c.meta["category"]
            yield {
                "Source": c.meta["source"],
                "PathName": c.parent.meta["path_name"],
                "Organism": c.parent.meta["organism"],
                "Gene": get_meta_field(c.meta, "gene"),
                "ParentID": c.parent.id,
                "ParentName": c.parent.name,
                "DomainID": c.id,
                "DomainName": c.name,
                "DomainCategory": category,
                "DomainScore": float(get_meta_field(c.meta, "score")),
                "DomainHmmCov": float(get_meta_field(c.meta, "cov_hmm")),
                "DomainPval": float(get_meta_field(c.meta, "pval")),
                "DomainStart": c.start,
                "DomainEnd": c.end,
                "DomainSeq": c.seq1
            }

    return pl.DataFrame(iter_rows())


def process_proteome(proteome_path: Path) -> pl.DataFrame:
    """Process a single proteome."""

    # Read chains
    io = lxc.ChainIO()
    paths = [p.parent for p in proteome_path.glob("*/sequence.tsv")]

    chains: lxc.ChainList[lxc.ChainSequence] = lxc.ChainList(
        filter(lambda x: x is not None, io.read_chain_seq(paths, search_children=True))
    )

    # filter alternative transcripts for ensembl proteins
    if "ensembl" in str(proteome_path).lower():
        chains = lxc.ChainList(select_largest_transcript(chains))
        # logger.info(f"Filtered ensemble proteome to {len(chains)}")

    # Extract organism for header (no need to store in metadata)
    organism = extract_organism_from_path(proteome_path)

    for c in chains:
        c.meta["organism"] = organism
        c.meta["path_name"] = proteome_path.name
        c.meta["proteome_category"] = proteome_path.parent.name

    return make_summary(chains)


def assemble(base_dir: Path) -> pl.DataFrame:
    assert base_dir.is_dir()

    prot_dirs = find_proteome_directories(base_dir)
    # valid_proteome_names = [
    #     x.name.removesuffix(".fasta") for x in Path("../results/processed_fastas/").iterdir()
    # ]
    # valid_prot_dirs = [
    #     p for p in prot_dirs if p.name in valid_proteome_names or "animal" in str(p).lower()
    # ]
    results = apply(
        process_proteome,
        prot_dirs,
        desc="Processing proteomes",
        verbose=True,
        num_proc=10,
        use_joblib=False,
    )
    return pl.concat(results)


if __name__ == "__main__":

    base_out = Path("/home/edik/Projects/Toma/fkp-data/postprocessed_proteomes")
    base_out.mkdir(parents=True, exist_ok=True)
    assemble(Path("/home/edik/Projects/Toma/fkp-data/proteomes_processed")).write_csv(
        base_out / "assembled_domains.csv"
    )
