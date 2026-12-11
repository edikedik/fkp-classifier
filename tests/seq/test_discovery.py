"""Tests for `fkp.seq.discovery`: PSKD HMM, hit joining, and the post-join filter."""

from __future__ import annotations

from itertools import count

import lXtractor.chain as lxc
import pytest
from easydict import EasyDict

from fkp.seq.discovery import (
    PKDiscoverer,
    get_pskd_hmm,
    join_non_overlapping_hits,
    join_overlapping_hits,
    populate_from_segments,
    take_n_filtered,
    unlink_from_parent,
)

# Fixed-seed scenarios (see `make_kinase`): a domain split by a random insert. Which
# joining route is taken depends on how the HMM splits the fragments, so seeds are pinned.
NON_OVERLAPPING = {"insert_len": 60, "seed": 0}
OVERLAPPING = {"insert_len": 120, "seed": 2}
TOO_LONG = {"insert_len": 400, "seed": 0}  # exceeds `max_insert` (300)


def spans(chains) -> list[tuple[int, int]]:
    return [(c.start, c.end) for c in chains]


class TestPopulateFromSegments:
    def test_fills_gaps_with_none(self):
        segments = [(0, 2, [101, 102, 103]), (4, 6, [104, 105, 106]), (8, 9, [107, 108])]
        assert populate_from_segments(10, segments) == [
            101,
            102,
            103,
            None,
            104,
            105,
            106,
            None,
            107,
            108,
        ]

    def test_custom_fill(self):
        assert populate_from_segments(5, [(1, 2, [7, 8])], fill=0) == [0, 7, 8, 0, 0]

    def test_no_segments(self):
        assert populate_from_segments(3, []) == [None, None, None]


class TestTakeNFiltered:
    def test_takes_first_n_matches(self):
        assert list(take_n_filtered(lambda x: x % 2 == 0, range(100), 3)) == [0, 2, 4]

    def test_is_lazy(self):
        assert list(take_n_filtered(lambda x: x > 10, count(), 2)) == [11, 12]

    def test_fewer_matches_than_n(self):
        assert list(take_n_filtered(lambda x: x > 7, range(10), 5)) == [8, 9]


class TestGetPskdHmm:
    def test_default_name(self, pskd_hmm):
        assert pskd_hmm.hmm.name in ("PSKD", b"PSKD")
        assert pskd_hmm.hmm.M > 100

    def test_custom_name(self):
        assert get_pskd_hmm(name="OTHER").hmm.name in ("OTHER", b"OTHER")


class TestAnnotate:
    def test_finds_embedded_domain(self, discoverer, kinase, overlap):
        hits = list(discoverer.annotate([kinase.chain]))

        assert len(hits) == 1
        (hit,) = hits
        assert hit.name == "PSKD"
        span = kinase.span
        assert overlap((hit.start, hit.end), span) >= 0.9 * (span[1] - span[0] + 1)
        assert hit in kinase.chain.children

    def test_hit_meta(self, discoverer, kinase, pskd_hmm):
        (hit,) = discoverer.annotate([kinase.chain])

        for key in ("score", "pvalue", "bias", "cov_hmm", "cov_seq"):
            assert f"PSKD_{key}" in hit.meta
        assert float(hit.meta["PSKD_score"]) > 30
        assert 0.33 <= float(hit.meta["PSKD_cov_hmm"]) <= 1
        assert 0 < float(hit.meta["PSKD_cov_seq"]) <= 1
        assert float(hit.meta["PSKD_pvalue"]) < 1e-5
        # HMM numbering is stored as a sequence aligned to the hit
        nums = [x for x in hit["PSKD"] if x is not None]
        assert len(hit["PSKD"]) == len(hit)
        assert nums == sorted(nums)
        assert 1 <= nums[0] and nums[-1] <= pskd_hmm.hmm.M

    def test_no_hits_in_noise(self, discoverer, noise_chain):
        assert list(discoverer.annotate([noise_chain])) == []
        assert len(noise_chain.children) == 0

    def test_score_threshold(self, discoverer, kinase):
        discoverer.ann_cfg.min_score = 10_000
        assert list(discoverer.annotate([kinase.chain])) == []

    def test_keeps_hmm_order_suffix_if_asked(self, discoverer, kinase):
        (hit,) = discoverer.annotate([kinase.chain], strip_hmm_ord=False)
        assert hit.name == "PSKD_1"

    def test_silent_flag_does_not_change_hits(self, discoverer, kinase):
        (hit,) = discoverer.annotate([kinase.chain], silent=False)
        assert hit.name == "PSKD"

    def test_tandem_domains_give_ordered_hits(self, discoverer, make_kinase, overlap):
        k = make_kinase(n_domains=2)
        hits = list(discoverer.annotate([k.chain]))

        assert len(hits) == 2
        for hit, piece in zip(hits, k.pieces, strict=True):
            assert overlap((hit.start, hit.end), piece) >= 0.9 * (piece[1] - piece[0] + 1)

    def test_respects_chain_start(self, discoverer, make_kinase, overlap):
        k = make_kinase(start=101)
        (hit,) = discoverer.annotate([k.chain])

        assert hit.start > 101
        assert overlap((hit.start, hit.end), k.span) >= 0.9 * (k.span[1] - k.span[0] + 1)


class TestJoinHits:
    def test_single_hit_is_untouched(self, discoverer, kinase):
        list(discoverer.annotate([kinase.chain]))
        before = spans(kinase.chain.children)

        discoverer.join_hits(kinase.chain)

        assert spans(kinase.chain.children) == before
        assert "merged" not in kinase.chain.children[0].meta

    def test_non_overlapping_fragments_are_merged(self, discoverer, make_kinase, pskd_hmm):
        k = make_kinase(**NON_OVERLAPPING)
        fragments = list(discoverer.annotate([k.chain]))
        assert len(fragments) == 2
        scores = [float(f.meta["PSKD_score"]) for f in fragments]
        pvalues = [float(f.meta["PSKD_pvalue"]) for f in fragments]
        frag_span = (fragments[0].start, fragments[-1].end)

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        assert merged.name == "PSKD"
        assert (merged.start, merged.end) == frag_span
        assert merged.meta["merged"] is True
        assert merged.meta["merge_kind"] == "non-overlapping"
        assert merged.meta["PSKD_score"] == pytest.approx(sum(scores))
        assert merged.meta["PSKD_pvalue"] == pytest.approx(max(pvalues))
        covered = sum(x is not None for x in merged["PSKD"])
        assert merged.meta["PSKD_cov_hmm"] == pytest.approx(covered / pskd_hmm.hmm.M)
        assert merged.meta["PSKD_cov_seq"] == pytest.approx(covered / len(merged))

    def test_merged_numbering_is_monotonic_with_gap(self, discoverer, make_kinase):
        k = make_kinase(**NON_OVERLAPPING)
        first, second = discoverer.annotate([k.chain])
        gap = (first.end - first.start + 1, second.start - first.start)

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        numbering = merged["PSKD"]
        assert len(numbering) == len(merged)
        assert all(x is None for x in numbering[slice(*gap)])
        nums = [x for x in numbering if x is not None]
        assert nums == sorted(set(nums))

    def test_overlapping_fragments_are_merged(self, discoverer, make_kinase):
        k = make_kinase(**OVERLAPPING)
        fragments = list(discoverer.annotate([k.chain]))
        assert len(fragments) == 2

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        assert merged.name == "PSKD"
        assert merged.meta["merged"] is True
        assert merged.meta["merge_kind"] == "overlapping"
        assert merged.start <= fragments[0].start
        assert merged.end >= fragments[-1].end

    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason=(
            "join_overlapping_hits starts the merged hit 17-46 residues upstream of the "
            "first fragment (e.g., 26 vs 52); the non-overlapping route is exact"
        ),
    )
    def test_overlapping_merge_start_stays_near_first_fragment(self, discoverer, make_kinase):
        k = make_kinase(**OVERLAPPING)
        first, *_ = discoverer.annotate([k.chain])

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        assert merged.start >= first.start - 5  # the default `boundary_offset`

    def test_insert_above_max_insert_is_not_joined(self, discoverer, make_kinase):
        k = make_kinase(**TOO_LONG)
        fragments = list(discoverer.annotate([k.chain]))
        assert len(fragments) == 2

        discoverer.join_hits(k.chain)

        assert spans(k.chain.children) == spans(fragments)

    def test_tandem_domains_are_not_joined(self, discoverer, make_kinase):
        k = make_kinase(n_domains=2)
        hits = list(discoverer.annotate([k.chain]))

        discoverer.join_hits(k.chain)

        assert spans(k.chain.children) == spans(hits)


class TestJoinFunctions:
    def test_join_non_overlapping_hits(self, discoverer, make_kinase):
        k = make_kinase(**NON_OVERLAPPING)
        hits = lxc.ChainList(discoverer.annotate([k.chain]))

        merged = join_non_overlapping_hits(k.chain, hits, "PSKD")

        assert [c.id for c in k.chain.children] == [merged.id]
        assert merged.parent is k.chain
        assert (merged.start, merged.end) == (hits[0].start, hits[-1].end)
        assert merged.id not in hits.ids

    def test_join_overlapping_hits(self, discoverer, make_kinase, pskd_hmm):
        k = make_kinase(**OVERLAPPING)
        hits = lxc.ChainList(discoverer.annotate([k.chain]))

        merged = join_overlapping_hits(k.chain, hits, "PSKD", pskd_hmm)

        assert merged is not None
        assert [c.id for c in k.chain.children] == [merged.id]
        assert merged.meta["merge_kind"] == "overlapping"

    def test_join_overlapping_hits_returns_none_if_merge_is_ambiguous(
        self, discoverer, make_kinase, pskd_hmm
    ):
        # Two complete domains re-annotate to two hits, not one -> nothing is merged
        k = make_kinase(n_domains=2)
        hits = lxc.ChainList(discoverer.annotate([k.chain]))

        assert join_overlapping_hits(k.chain, hits, "PSKD", pskd_hmm) is None
        assert spans(k.chain.children) == spans(hits)


class TestUnlinkFromParent:
    @pytest.mark.xfail(
        strict=True,
        raises=AttributeError,
        reason="`chain.parent` is set to None before `chain.parent.children` is accessed",
    )
    def test_removes_chains_from_parent_children(self, discoverer, kinase):
        hits = lxc.ChainList(discoverer.annotate([kinase.chain]))

        unlink_from_parent(hits)

        assert len(kinase.chain.children) == 0
        assert all(h.parent is None for h in hits)


class TestPostJoinFilter:
    @staticmethod
    def add_fake_hit(chain: lxc.ChainSequence, start: int, end: int) -> lxc.ChainSequence:
        """A hit with passing quality metrics but a given (possibly too small) size."""
        hit = chain.spawn_child(start, end, "PSKD")
        hit.meta.update(PSKD_cov_hmm=1.0, PSKD_cov_seq=1.0, PSKD_score=500.0, PSKD_pvalue=1e-100)
        return hit

    def test_keeps_chains_with_good_hits(self, discoverer, kinase):
        list(discoverer.annotate([kinase.chain]))
        discoverer.join_hits(kinase.chain)

        kept = discoverer.post_join_filter([kinase.chain])

        assert [c.id for c in kept] == [kinase.chain.id]
        assert len(kept[0].children) == 1

    def test_drops_chains_without_accepted_hits(self, discoverer, kinase, noise_chain):
        list(discoverer.annotate([kinase.chain]))
        discoverer.cfg.min_size = 10_000

        assert len(discoverer.post_join_filter([kinase.chain, noise_chain])) == 0

    @pytest.mark.parametrize(
        "key, strict_value",
        [
            ("min_cov_hmm", 1.01),
            ("min_cov_seq", 1.01),
            ("min_score", 1e6),
            ("min_size", 1e6),
            ("max_pvalue", 1e-300),
        ],
    )
    def test_each_threshold_rejects_unless_disabled(self, discoverer, kinase, key, strict_value):
        list(discoverer.annotate([kinase.chain]))
        discoverer.cfg[key] = strict_value
        assert len(discoverer.post_join_filter([kinase.chain])) == 0

        discoverer.cfg[key] = None  # `None` switches the criterion off
        assert len(discoverer.post_join_filter([kinase.chain])) == 1

    def test_only_rejected_hits_are_removed(self, discoverer, kinase):
        (good,) = discoverer.annotate([kinase.chain])
        small = self.add_fake_hit(kinase.chain, 1, 20)
        assert len(kinase.chain.children) == 2

        (kept,) = discoverer.post_join_filter([kinase.chain])

        assert [c.id for c in kept.children] == [good.id]
        assert small.id not in kept.children.ids

    def test_missing_meta_raises(self, discoverer, kinase):
        (hit,) = discoverer.annotate([kinase.chain])
        del hit.meta["PSKD_score"]

        with pytest.raises(KeyError, match="PSKD_score"):
            discoverer.post_join_filter([kinase.chain])


class TestInit:
    def test_builds_default_hmm_when_none(self, discovery_cfg):
        d = PKDiscoverer(discovery_cfg, None)
        assert d.assign_name == "PSKD"
        assert d.pyhmm.hmm.M > 100

    def test_wraps_raw_hmm(self, discovery_cfg, pskd_hmm):
        d = PKDiscoverer(discovery_cfg, pskd_hmm.hmm)
        assert isinstance(d.pyhmm, type(pskd_hmm))

    def test_custom_assign_name_names_hits_and_meta(self, discovery_cfg, pskd_hmm, kinase):
        d = PKDiscoverer(discovery_cfg, pskd_hmm, assign_name="KIN")

        (hit,) = d.annotate([kinase.chain])

        assert hit.name == "KIN"
        assert "KIN_score" in hit.meta

    def test_annotation_cfg_section_is_used_for_initial_hits(self, discovery_cfg, pskd_hmm):
        d = PKDiscoverer(discovery_cfg, pskd_hmm)
        assert d.ann_cfg is discovery_cfg.annotation

    def test_flat_cfg_is_its_own_annotation_cfg(self, pskd_hmm):
        cfg = EasyDict({"min_size": 50})
        assert PKDiscoverer(cfg, pskd_hmm).ann_cfg is cfg
