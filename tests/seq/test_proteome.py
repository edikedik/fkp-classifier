"""Tests for `fkp.seq.proteome.read_fasta_gz` (the only part of the module still in use)."""

from __future__ import annotations

import gzip
import inspect

import pytest

from fkp.seq.proteome import read_fasta_gz

FASTA = """\
>sp|P00001|AAA_HUMAN Kinase A OS=Homo sapiens OX=9606
ACDEFGHIKL
MNPQRSTVWY
>tr|Q00002|BBB_HUMAN Kinase B
KLMNPQ
"""


@pytest.fixture
def write_gz(tmp_path):
    def write(text: str, name: str = "proteome.fasta.gz"):
        path = tmp_path / name
        with gzip.open(path, "wt") as f:
            f.write(text)
        return path

    return write


def test_reads_records_with_full_headers(write_gz):
    records = list(read_fasta_gz(write_gz(FASTA)))

    assert records == [
        ("sp|P00001|AAA_HUMAN Kinase A OS=Homo sapiens OX=9606", "ACDEFGHIKLMNPQRSTVWY"),
        ("tr|Q00002|BBB_HUMAN Kinase B", "KLMNPQ"),
    ]


def test_is_lazy(write_gz):
    assert inspect.isgenerator(read_fasta_gz(write_gz(FASTA)))


def test_empty_archive(write_gz):
    assert list(read_fasta_gz(write_gz(""))) == []


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(read_fasta_gz(tmp_path / "nope.fasta.gz"))


def test_not_gzip_raises(tmp_path):
    plain = tmp_path / "plain.fasta.gz"
    plain.write_text(FASTA)

    with pytest.raises(gzip.BadGzipFile):
        list(read_fasta_gz(plain))
