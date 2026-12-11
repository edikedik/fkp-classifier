"""Tests for `fkp.seq.pipeline`: setup, discovery-only runs, overlaps, and the full run.

Tests using `annotating_pipeline` need the (untracked) annotation HMMs.
"""

from __future__ import annotations

import multiprocessing
from itertools import pairwise
from types import SimpleNamespace

import lXtractor.chain as lxc
import pytest
from lXtractor.core.exceptions import LengthMismatch

from fkp.constants import HIT_SEP, PSKD_NAME
from fkp.seq.discovery import get_pskd_hmm
from fkp.seq.pipeline import Pipeline, _hmm_assign_name


def add_child(
    parent: lxc.ChainSequence, name: str, start: int, end: int, category: str | None = None
) -> lxc.ChainSequence:
    """Attach a child with a `{name}_score` equal to its length."""
    child = parent.spawn_child(start, end, name, category=category)
    child.meta[f"{name}_score"] = float(end - start + 1)
    return child


class TestHmmAssignName:
    @pytest.mark.parametrize(
        "hmm_name, expected",
        [("KIN", "KIN"), (b"KIN", "KIN"), ("", PSKD_NAME), (b"", PSKD_NAME)],
    )
    def test_uses_hmm_name(self, hmm_name, expected):
        assert _hmm_assign_name(SimpleNamespace(hmm=SimpleNamespace(name=hmm_name))) == expected

    def test_none_falls_back_to_default(self):
        assert _hmm_assign_name(None) == PSKD_NAME


class TestInit:
    def test_default_hmm_and_name(self, pipeline_cfg):
        p = Pipeline(pipeline_cfg)
        assert p.discoverer.assign_name == PSKD_NAME

    def test_assign_name_follows_hmm_name(self, pipeline_cfg):
        pipeline_cfg.PKD_HMM = get_pskd_hmm(name="CUSTOM")
        assert Pipeline(pipeline_cfg).discoverer.assign_name == "CUSTOM"

    def test_explicit_assign_name_wins(self, pipeline_cfg):
        pipeline_cfg.PKD_HMM = get_pskd_hmm(name="CUSTOM")
        pipeline_cfg.PKD_ASSIGN_NAME = "EXPLICIT"
        assert Pipeline(pipeline_cfg).discoverer.assign_name == "EXPLICIT"

    def test_missing_num_proc_defaults_to_one(self, pipeline_cfg, pskd_hmm):
        del pipeline_cfg["num_proc"]
        pipeline_cfg.PKD_HMM = pskd_hmm
        assert Pipeline(pipeline_cfg).cfg.num_proc == 1

    def test_zero_num_proc_means_all_cores(self, pipeline_cfg, pskd_hmm):
        pipeline_cfg.num_proc = 0
        pipeline_cfg.PKD_HMM = pskd_hmm
        assert Pipeline(pipeline_cfg).cfg.num_proc == multiprocessing.cpu_count()

    def test_explicit_num_proc_is_kept(self, pipeline_cfg, pskd_hmm):
        pipeline_cfg.num_proc = 3
        pipeline_cfg.PKD_HMM = pskd_hmm
        assert Pipeline(pipeline_cfg).cfg.num_proc == 3

    def test_annotator_is_not_loaded_eagerly(self, pipeline):
        assert "annotator" not in vars(pipeline)


class TestDiscoverOne:
    def test_adds_pskd_child(self, pipeline, kinase):
        out = pipeline.discover_one(kinase.chain)

        assert out is kinase.chain
        assert [c.name for c in out.children] == [PSKD_NAME]

    def test_merges_split_domain(self, pipeline, make_kinase):
        k = make_kinase(insert_len=60, seed=0)  # fragments joined by the non-overlapping route

        out = pipeline.discover_one(k.chain)

        assert len(out.children) == 1
        assert out.children[0].meta["merged"] is True

    def test_no_hits(self, pipeline, noise_chain):
        assert len(pipeline.discover_one(noise_chain).children) == 0

    def test_length_mismatch_drops_children(self, pipeline, kinase, monkeypatch):
        def fail(chains, **kwargs):
            next(iter(chains)).spawn_child(1, 10, "junk")
            raise LengthMismatch("boom")

        monkeypatch.setattr(pipeline.discoverer, "annotate", fail)

        out = pipeline.discover_one(kinase.chain)

        assert out is kinase.chain
        assert len(out.children) == 0

    def test_other_errors_propagate(self, pipeline, kinase, monkeypatch):
        def fail(chains, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(pipeline.discoverer, "annotate", fail)

        with pytest.raises(RuntimeError, match="boom"):
            pipeline.discover_one(kinase.chain)


class TestRunDiscoveryOnly:
    def test_keeps_only_chains_with_domains(self, pipeline, kinase, noise_chain):
        out = pipeline.run([kinase.chain, noise_chain], just_discover=True)

        assert [c.id for c in out] == [kinase.chain.id]

    def test_tags_target_domains(self, pipeline, kinase):
        (chain,) = pipeline.run([kinase.chain], just_discover=True)

        assert all(d.meta["is_target"] is True for d in chain.children[PSKD_NAME])

    def test_does_not_load_annotator(self, pipeline, kinase):
        pipeline.run([kinase.chain], just_discover=True)
        assert "annotator" not in vars(pipeline)

    def test_empty_input(self, pipeline):
        assert len(pipeline.run([], just_discover=True)) == 0

    def test_min_domains(self, pipeline, make_kinase):
        pipeline.cfg.min_domains = 2
        single, tandem = make_kinase(name="single"), make_kinase(n_domains=2, name="tandem")

        out = pipeline.run([single.chain, tandem.chain], just_discover=True)

        assert [c.id for c in out] == [tandem.chain.id]
        assert len(out[0].children[PSKD_NAME]) == 2

    def test_post_join_filter_is_applied(self, pipeline, kinase):
        pipeline.discoverer.cfg.min_size = 10_000
        assert len(pipeline.run([kinase.chain], just_discover=True)) == 0

    def test_accepts_one_shot_iterables(self, pipeline, kinase, noise_chain):
        out = pipeline.run(iter([kinase.chain, noise_chain]), just_discover=True)
        assert len(out) == 1

    def test_full_run_skips_annotation_when_nothing_is_found(self, pipeline, noise_chain):
        assert len(pipeline.run([noise_chain])) == 0
        assert "annotator" not in vars(pipeline)


class TestResolveOverlaps:
    @pytest.fixture
    def chain(self, make_noise) -> lxc.ChainSequence:
        return lxc.ChainSequence.from_string(make_noise(300), name="parent")

    def test_keeps_best_scoring_hit_per_category(self, chain):
        add_child(chain, "A", 10, 100, "c1").meta["A_score"] = 10.0
        add_child(chain, "B", 50, 150, "c1").meta["B_score"] = 50.0
        add_child(chain, "C", 200, 250, "c1")
        add_child(chain, "E", 60, 120, "c2")  # overlaps B, but in another category

        Pipeline.resolve_overlaps(chain)

        assert [c.name for c in chain.children] == ["B", "E", "C"]

    def test_returns_same_chain(self, chain):
        add_child(chain, "A", 10, 100, "c1")
        assert Pipeline.resolve_overlaps(chain) is chain

    def test_non_overlapping_hits_are_kept(self, chain):
        for name, start, end in [("A", 10, 20), ("B", 30, 40), ("C", 50, 60)]:
            add_child(chain, name, start, end, "c1")

        Pipeline.resolve_overlaps(chain)

        assert [c.name for c in chain.children] == ["A", "B", "C"]

    def test_no_children(self, chain):
        assert len(Pipeline.resolve_overlaps(chain).children) == 0

    def test_custom_value_function(self, chain):
        add_child(chain, "A", 1, 120, "c1").meta["A_score"] = 10.0
        add_child(chain, "B", 100, 150, "c1").meta["B_score"] = 50.0

        Pipeline.resolve_overlaps(chain, value_fn=len)

        assert [c.name for c in chain.children] == ["A"]


class TestFmtHitComposition:
    @pytest.fixture
    def chain(self, make_noise) -> lxc.ChainSequence:
        return lxc.ChainSequence.from_string(make_noise(100), name="parent")

    def test_lists_hits_by_start_overall_and_per_category(self, pipeline, chain):
        add_child(chain, "P2", 30, 40, "c1")
        add_child(chain, "P1", 5, 20, "c1")
        add_child(chain, "P3", 10, 35, "c2")
        add_child(chain, "PSKD", 1, 3)

        out = pipeline.fmt_hit_composition(chain)

        assert out is chain
        assert chain.meta["c1_hits"] == HIT_SEP.join(["<5-P1-20>", "<30-P2-40>"])
        assert chain.meta["c2_hits"] == "<10-P3-35>"
        assert chain.meta["hits"] == HIT_SEP.join(
            ["<1-PSKD-3>", "<5-P1-20>", "<10-P3-35>", "<30-P2-40>"]
        )

    def test_without_hits(self, pipeline, chain):
        assert pipeline.fmt_hit_composition(chain).meta["hits"] == ""


class TestRunWithAnnotation:
    def test_annotates_discovered_domains(self, annotating_pipeline, kinase):
        (chain,) = annotating_pipeline.run([kinase.chain])

        categories = {tuple(c.categories) for c in chain.children}
        assert () in categories  # the PSKD hit itself carries no category
        assert ("pfam_domain",) in categories
        assert PSKD_NAME in chain.meta["hits"]
        assert "pfam_domain_hits" in chain.meta

    def test_target_domain_is_tagged(self, annotating_pipeline, kinase):
        (chain,) = annotating_pipeline.run([kinase.chain])

        assert [d.meta.get("is_target") for d in chain.children[PSKD_NAME]] == [True]

    def test_no_overlaps_within_a_category(self, annotating_pipeline, kinase):
        (chain,) = annotating_pipeline.run([kinase.chain])

        for _, group in chain.children.groupby(lambda x: tuple(x.categories)):
            ordered = sorted(group, key=lambda x: x.start)
            assert all(a.end < b.start for a, b in pairwise(ordered))

    @pytest.mark.parametrize("is_plant", [False, True])
    def test_plant_profiles_only_for_plants(
        self, annotating_pipeline, kinase, monkeypatch, is_plant
    ):
        annotator = annotating_pipeline.annotator
        seen: list[list[str]] = []
        original = annotator.annotate

        def spy(keys, chains, **kwargs):
            seen.append(list(keys))
            return original(keys, chains, **kwargs)

        monkeypatch.setattr(annotator, "annotate", spy)

        annotating_pipeline.run([kinase.chain], is_plant=is_plant)

        assert seen
        assert ("plants_pkfam" in seen[0]) is is_plant
