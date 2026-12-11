"""Tests for `fkp.seq.clustering`: cd-hit output parsing and the `cluster_cdhit` wrapper.

Most tests replace the cd-hit call with a fake that writes a `.clstr` file; the integration
tests at the end run the real executable and are skipped if it isn't installed.
"""

from __future__ import annotations

import re
from collections import abc
from pathlib import Path

import lXtractor.chain as lxc
import pytest

from fkp.seq import clustering
from fkp.seq.clustering import cluster_cdhit, parse_cdhit


def clstr_text(clusters: list[list[str]]) -> str:
    """Render clusters of sequence IDs in cd-hit's `.clstr` format (first ID = representative)."""
    lines = []
    for i, ids in enumerate(clusters):
        lines.append(f">Cluster {i}")
        for j, seq_id in enumerate(ids):
            note = "*" if j == 0 else "at 98.00%"
            lines.append(f"{j}\t250aa, >{seq_id}... {note}")
    return "\n".join(lines) + "\n"


@pytest.fixture(autouse=True)
def isolated_tmp(tmp_path, monkeypatch):
    """Keep temp files (and cd-hit outputs) of `cluster_cdhit` inside pytest's tmp dir."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))


@pytest.fixture
def fake_cdhit(monkeypatch) -> abc.Callable[[list[list[str]]], list[str]]:
    """Install a cd-hit stand-in reporting given clusters; returns the list of commands run."""

    def install(clusters: list[list[str]]) -> list[str]:
        commands: list[str] = []

        def fake_run(cmd: str, *args, **kwargs):
            commands.append(cmd)
            out = re.search(r"-o (\S+)", cmd).group(1)
            Path(f"{out}.clstr").write_text(clstr_text(clusters))

        monkeypatch.setattr(clustering, "run_sp", fake_run)
        return commands

    return install


@pytest.fixture
def chains(make_noise) -> list[lxc.ChainSequence]:
    return [
        lxc.ChainSequence.from_string(make_noise(60, seed), name=name)
        for seed, name in enumerate("abc")
    ]


class TestParseCdhit:
    def test_parses_clusters(self, tmp_path):
        path = tmp_path / "out.clstr"
        path.write_text(clstr_text([["a", "b", "c"], ["d"], ["e", "f"]]))

        assert parse_cdhit(path) == [["a", "b", "c"], ["d"], ["e", "f"]]

    def test_keeps_hit_ids_intact(self, tmp_path):
        hit_id = "PSKD|4-236<-(Q00535|1-292)"
        path = tmp_path / "out.clstr"
        path.write_text(clstr_text([[hit_id, "PSKD|1-250<-(P1|1-300)"]]))

        assert parse_cdhit(path) == [[hit_id, "PSKD|1-250<-(P1|1-300)"]]

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.clstr"
        path.touch()

        assert parse_cdhit(path) == []


class TestClusterCdhitWithFake:
    def test_maps_clusters_back_to_inputs_in_order(self, chains, fake_cdhit):
        a, b, c = chains
        fake_cdhit([[c.id], [a.id, b.id]])

        assert cluster_cdhit(chains, 0.9) == [2, 2, 1]

    def test_accepts_id_sequence_tuples(self, fake_cdhit):
        items = [("x", "ACDEFGHIKL"), ("y", "ACDEFGHIKL"), ("z", "MNPQRSTVWY")]
        fake_cdhit([["x", "y"], ["z"]])

        assert cluster_cdhit(items, 0.9) == [1, 1, 2]

    def test_stores_cluster_in_meta(self, chains, fake_cdhit):
        a, b, c = chains
        fake_cdhit([[a.id], [b.id, c.id]])

        cluster_cdhit(chains, 0.9)

        assert [x.meta["C_90"] for x in chains] == [1, 2, 2]

    def test_store_false_leaves_meta_alone(self, chains, fake_cdhit):
        fake_cdhit([[c.id] for c in chains])

        cluster_cdhit(chains, 0.9, store=False)

        assert all("C_90" not in c.meta for c in chains)

    def test_tuples_get_no_meta_and_do_not_fail(self, fake_cdhit):
        fake_cdhit([["x"]])
        assert cluster_cdhit([("x", "ACDEFGHIKL")], 0.9, store=True) == [1]

    def test_unreported_sequence_raises(self, chains, fake_cdhit):
        a, b, _ = chains
        fake_cdhit([[a.id, b.id]])

        with pytest.raises(KeyError):
            cluster_cdhit(chains, 0.9)

    @pytest.mark.parametrize(
        "ts, word_length",
        [
            (1.0, 5),
            (0.9, 5),
            (0.71, 5),
            (0.7, 4),
            (0.65, 4),
            (0.6, 3),
            (0.55, 3),
            (0.5, 2),
            (0.4, 2),
        ],
    )
    def test_word_length_follows_threshold(self, chains, fake_cdhit, ts, word_length):
        commands = fake_cdhit([[c.id] for c in chains])

        cluster_cdhit(chains, ts)

        (cmd,) = commands
        assert f"-n {word_length}" in cmd
        assert f"-c {round(ts, 2)}" in cmd

    def test_command_options(self, chains, fake_cdhit):
        commands = fake_cdhit([[c.id] for c in chains])

        cluster_cdhit(chains, 0.9, cdhit_exec="/opt/cd-hit", threads=4)

        (cmd,) = commands
        assert cmd.startswith("/opt/cd-hit -i ")
        assert "-T 4" in cmd
        assert "-g 1" in cmd
        assert "-M 0" in cmd
        assert "-d 0" in cmd

    def test_input_fasta_has_all_sequences(self, chains, fake_cdhit, monkeypatch):
        fasta_text = []

        def fake_run(cmd: str):
            inp, out = re.search(r"-i (\S+) -o (\S+)", cmd).groups()
            fasta_text.append(Path(inp).read_text())
            Path(f"{out}.clstr").write_text(clstr_text([[c.id] for c in chains]))

        monkeypatch.setattr(clustering, "run_sp", fake_run)

        cluster_cdhit(chains, 0.9)

        (text,) = fasta_text
        assert [line[1:] for line in text.splitlines() if line.startswith(">")] == [
            c.id for c in chains
        ]
        assert chains[0].seq1 in text


class TestClusterCdhitIntegration:
    @pytest.fixture
    def near_duplicates(self, domain_seqs) -> list[lxc.ChainSequence]:
        base, other = domain_seqs["JAK1_JH2"], domain_seqs["ULK4"]
        mutated = base[:50] + ("A" if base[50] != "A" else "G") + base[51:]
        return [
            lxc.ChainSequence.from_string(seq, name=name)
            for name, seq in [("base", base), ("mutated", mutated), ("other", other)]
        ]

    def test_groups_near_identical_sequences(self, cdhit_exec, near_duplicates):
        ids = cluster_cdhit(near_duplicates, 0.9, cdhit_exec=cdhit_exec, threads=1)

        assert ids[0] == ids[1]
        assert ids[2] != ids[0]

    def test_threshold_one_separates_mutant(self, cdhit_exec, near_duplicates):
        ids = cluster_cdhit(near_duplicates, 1.0, cdhit_exec=cdhit_exec, threads=1)

        assert len(set(ids)) == 3

    def test_ids_are_one_based_and_stored(self, cdhit_exec, near_duplicates):
        ids = cluster_cdhit(near_duplicates, 0.9, cdhit_exec=cdhit_exec, threads=1)

        assert min(ids) == 1
        assert [c.meta["C_90"] for c in near_duplicates] == ids
