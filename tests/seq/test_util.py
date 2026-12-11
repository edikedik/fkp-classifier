"""Tests for `fkp.seq.util.init_chains_from_uniprot_ids` (UniProt access is faked)."""

from __future__ import annotations

import pytest

from fkp.seq import util
from fkp.seq.util import init_chains_from_uniprot_ids

UNIPROT_FASTA = """\
>sp|P00001|AAA_HUMAN Kinase A OS=Homo sapiens OX=9606 GN=AAA PE=1 SV=1
ACDEFGHIKL
MNPQRSTVWY
>sp|Q00002|BBB_HUMAN Kinase B OS=Homo sapiens OX=9606 GN=BBB PE=1 SV=1
KLMNPQ
"""


@pytest.fixture
def fetched(monkeypatch) -> list[list[str]]:
    """Replace `fetch_uniprot`; returns the list of ID lists it was called with."""
    calls: list[list[str]] = []

    def fake_fetch(ids):
        calls.append(list(ids))
        return UNIPROT_FASTA

    monkeypatch.setattr(util, "fetch_uniprot", fake_fetch)
    return calls


def test_builds_chains_named_by_accession(fetched):
    chains = init_chains_from_uniprot_ids(["P00001", "Q00002"], tag="seed")

    assert [c.name for c in chains] == ["P00001", "Q00002"]
    assert [c.seq1 for c in chains] == ["ACDEFGHIKLMNPQRSTVWY", "KLMNPQ"]
    assert fetched == [["P00001", "Q00002"]]


def test_tags_every_chain(fetched):
    chains = init_chains_from_uniprot_ids(["P00001", "Q00002"], tag="pseudo")

    assert all(c.meta["tag"] == "pseudo" for c in chains)


@pytest.mark.parametrize("as_str", [False, True], ids=["Path", "str"])
def test_reads_ids_from_file_skipping_blank_lines(fetched, tmp_path, as_str):
    path = tmp_path / "ids.txt"
    path.write_text("P00001\n\nQ00002\n\n")

    init_chains_from_uniprot_ids(str(path) if as_str else path, tag="seed")

    assert fetched == [["P00001", "Q00002"]]


def test_missing_ids_file_raises(fetched, tmp_path):
    with pytest.raises(FileNotFoundError):
        init_chains_from_uniprot_ids(tmp_path / "nope.txt", tag="seed")
