"""Tests for `fkp.seq.discovery`: PSKD HMM, hit joining, and the post-join filter."""

from __future__ import annotations

import lXtractor.chain as lxc
import polars as pl
import pytest
from easydict import EasyDict

from fkp.seq import discovery as discovery_module
from fkp.seq.annotation import get_score
from fkp.seq.discovery import (
    PKDiscoverer,
    get_pskd_hmm,
    join_non_overlapping_hits,
    join_overlapping_hits,
    populate_from_segments,
)

# Fixed-seed scenarios (see `make_kinase`): a domain split by a random insert. Which
# joining route is taken depends on how the HMM splits the fragments, so seeds are pinned.
NON_OVERLAPPING = {"insert_len": 60, "seed": 0}
OVERLAPPING = {"insert_len": 120, "seed": 2}
TOO_LONG = {"insert_len": 400, "seed": 0}  # exceeds `max_insert` (300)
# (insert_len, seed) pairs where a split domain is found as two fragments
SPLIT_SCENARIOS = [(120, 2), (100, 1), (80, 3), (150, 4), (200, 5)]
# A re-annotated hit may differ from the bare domain this close to a fragment's boundary,
# where the local alignment lacks the context of the full domain.
EDGE = 4
STAT_KEYS = ("score", "pvalue", "bias", "cov_hmm", "cov_seq")
# Two unrelated records of `sbmsa_latest.fasta`, cut into lobes at HMM node `LOBE_NODE`
DOMAIN_A, DOMAIN_B, LOBE_NODE = "DmObsc-PK1", "ROR2", 140
# Protein layouts that must not be joined: full domains `A`/`B`, their N-/C-lobes
# `a_n`/`a_c`/`b_n`/`b_c`, a linker of the tested length (`"link"`), or flanks of n residues.
UNJOINABLE_LAYOUTS = {
    "complete tandem": (50, "A", "link", "B", 50),
    "second domain lacks its N-lobe": (50, "A", "link", "b_c", 50),
    "first domain lacks its C-lobe": (50, "a_n", "link", "B", 50),
    "lobes in reverse order": (50, "a_c", "link", "b_n", 50),
    "domain nested in another's insert": (50, "a_n", "link", "B", "link", "a_c", 50),
    "N-lobe of another domain in the insert": (50, "a_n", "link", "b_n", "link", "a_c", 50),
}


def spans(chains) -> list[tuple[int, int]]:
    return [(c.start, c.end) for c in chains]


def nodes_by_position(chain: lxc.ChainSequence) -> dict[int, int]:
    """HMM node of each numbered residue of a hit, keyed by position in its parent."""
    return {
        pos: node
        for pos, node in zip(range(chain.start, chain.end + 1), chain["PSKD"], strict=True)
        if node is not None
    }


def shared_nodes(c1: lxc.ChainSequence, c2: lxc.ChainSequence) -> int:
    """Number of HMM nodes between the first node of `c2` and the last node of `c1`."""
    last = [x for x in c1["PSKD"] if x is not None][-1]
    first = next(x for x in c2["PSKD"] if x is not None)
    return last - first + 1


def join_fragments(
    discoverer: PKDiscoverer, kinase
) -> tuple[list[tuple[int, int]], lxc.ChainSequence | None]:
    """Find the two fragments of a split domain and join them via the overlapping route."""
    hits = lxc.ChainList(discoverer.annotate([kinase.chain]))
    assert len(hits) == 2
    fragments = spans(hits)
    return fragments, join_overlapping_hits(kinase.chain, hits, "PSKD", discoverer.pyhmm)


def protein(make_noise, *parts: str | int) -> lxc.ChainSequence:
    """Concatenate sequences into a chain; an integer stands for random residues of that count."""
    seqs = [p if isinstance(p, str) else make_noise(p, i) for i, p in enumerate(parts)]
    return lxc.ChainSequence.from_string("".join(seqs), name="layout")


def assert_matches_reference(kinase, fragments, merged, reference) -> None:
    """Merged numbering equals the reference one inside fragments, away from their ends."""
    interior = {p for a, b in fragments for p in range(a + EDGE, b - EDGE + 1)}
    got, expected = nodes_by_position(merged), reference(kinase)
    assert {p: got.get(p) for p in interior} == {p: expected.get(p) for p in interior}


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

        for key in STAT_KEYS:
            assert isinstance(hit.meta[f"PSKD_{key}"], float)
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
        frag_span = (fragments[0].start, fragments[-1].end)

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        assert merged.name == "PSKD"
        assert (merged.start, merged.end) == frag_span
        assert merged.meta["merged"] is True
        assert merged.meta["merge_kind"] == "joint"
        # Re-scoring without the insert yields a single alignment, scoring above the fragments
        assert merged.meta["PSKD_score"] > sum(scores)
        covered = sum(x is not None for x in merged["PSKD"])
        assert merged.meta["PSKD_cov_hmm"] == pytest.approx(covered / pskd_hmm.hmm.M)
        assert merged.meta["PSKD_cov_seq"] == pytest.approx(covered / len(merged))

    def test_non_overlapping_merge_keeps_fragment_numbering_exactly(self, discoverer, make_kinase):
        k = make_kinase(**NON_OVERLAPPING)
        fragments = list(discoverer.annotate([k.chain]))
        expected = {p: n for f in fragments for p, n in nodes_by_position(f).items()}

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        assert nodes_by_position(merged) == expected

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
        assert merged.meta["merge_kind"] == "joint"
        assert merged.start <= fragments[0].start
        assert merged.end >= fragments[-1].end

    def test_overlapping_merge_spans_the_fragments(self, discoverer, make_kinase):
        k = make_kinase(**OVERLAPPING)
        first, *_, last = discoverer.annotate([k.chain])

        discoverer.join_hits(k.chain)

        (merged,) = k.chain.children
        assert abs(merged.start - first.start) <= EDGE
        assert abs(merged.end - last.end) <= EDGE

    @pytest.mark.parametrize("excess, should_join", [(0, True), (1, False)])
    def test_max_overlap_bounds_shared_nodes(self, discoverer, make_kinase, excess, should_join):
        k = make_kinase(**OVERLAPPING)
        c1, c2 = discoverer.annotate([k.chain])
        shared = shared_nodes(c1, c2)
        assert shared > 0
        discoverer.cfg.max_overlap = shared - excess

        discoverer.join_hits(k.chain)

        assert (len(k.chain.children) == 1) is should_join

    @pytest.mark.parametrize("scenario, n_calls", [({"n_domains": 2}, 0), (OVERLAPPING, 1)])
    def test_overlapping_join_is_only_tried_for_small_overlaps(
        self, discoverer, make_kinase, monkeypatch, scenario, n_calls
    ):
        # Tandem domains share almost all HMM nodes, so they aren't joinable candidates
        calls = []
        monkeypatch.setattr(
            discovery_module, "join_overlapping_hits", lambda *args, **kwargs: calls.append(args)
        )
        k = make_kinase(**scenario)
        list(discoverer.annotate([k.chain]))

        discoverer.join_hits(k.chain)

        assert len(calls) == n_calls

    @pytest.mark.parametrize("scenario", [NON_OVERLAPPING, OVERLAPPING])
    def test_failed_merge_keeps_fragments(self, discoverer, make_kinase, monkeypatch, scenario):
        def fail(*args, **kwargs):
            raise ValueError("simulated failure")

        monkeypatch.setattr(discovery_module, "join_non_overlapping_hits", fail)
        monkeypatch.setattr(discovery_module, "join_overlapping_hits", fail)
        k = make_kinase(**scenario)
        fragments = list(discoverer.annotate([k.chain]))

        discoverer.join_hits(k.chain)

        assert [c.id for c in k.chain.children] == [f.id for f in fragments]
        assert all(f.parent is k.chain for f in fragments)

    def test_insert_above_max_insert_is_not_joined(self, discoverer, make_kinase):
        discoverer.cfg.max_insert = 300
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
        assert merged.meta["merge_kind"] == "joint"

    def test_join_overlapping_hits_returns_none_if_merge_is_ambiguous(
        self, discoverer, make_kinase, pskd_hmm
    ):
        # Two complete domains re-annotate to two hits, not one -> nothing is merged
        k = make_kinase(n_domains=2)
        hits = lxc.ChainList(discoverer.annotate([k.chain]))

        assert join_overlapping_hits(k.chain, hits, "PSKD", pskd_hmm) is None
        assert spans(k.chain.children) == spans(hits)


class TestJoinOverlappingHits:
    """Position map from the concatenated fragments to the parent, checked on ground truth."""

    @pytest.fixture(params=SPLIT_SCENARIOS, ids=lambda p: f"insert{p[0]}-seed{p[1]}")
    def joined(self, request, discoverer, make_kinase):
        insert_len, seed = request.param
        k = make_kinase(insert_len=insert_len, seed=seed)
        fragments, merged = join_fragments(discoverer, k)
        assert merged is not None
        return k, fragments, merged

    def test_span_matches_fragments(self, joined):
        _, fragments, merged = joined

        assert abs(merged.start - fragments[0][0]) <= EDGE
        assert abs(merged.end - fragments[-1][1]) <= EDGE
        assert len(merged["PSKD"]) == len(merged)

    def test_numbering_matches_bare_domain(self, joined, reference_nodes):
        k, fragments, merged = joined

        assert_matches_reference(k, fragments, merged, reference_nodes)

    def test_insert_has_no_numbering(self, joined):
        _, fragments, merged = joined
        insert = range(fragments[0][1] + 1, fragments[1][0])

        assert len(insert) > 0
        assert all(merged["PSKD"][p - merged.start] is None for p in insert)

    def test_numbering_is_increasing(self, joined):
        nodes = [x for x in joined[2]["PSKD"] if x is not None]

        assert nodes == sorted(set(nodes))

    def test_replaces_fragments_in_parent(self, joined):
        k, _, merged = joined

        assert [c.id for c in k.chain.children] == [merged.id]
        assert merged.parent is k.chain

    def test_chain_start_other_than_one(self, discoverer, make_kinase, reference_nodes):
        k = make_kinase(start=101, **OVERLAPPING)

        fragments, merged = join_fragments(discoverer, k)

        assert merged is not None
        assert abs(merged.start - fragments[0][0]) <= EDGE
        assert abs(merged.end - fragments[-1][1]) <= EDGE
        assert_matches_reference(k, fragments, merged, reference_nodes)

    @pytest.mark.parametrize("n_flank", [0, 2, 4])
    def test_domain_at_n_terminus(self, discoverer, make_kinase, reference_nodes, n_flank):
        # The padding before the first fragment must be clipped at the chain's start
        k = make_kinase(n_flank=n_flank, **OVERLAPPING)

        fragments, merged = join_fragments(discoverer, k)

        assert merged is not None
        assert merged.start >= 1
        assert abs(merged.start - fragments[0][0]) <= EDGE
        assert_matches_reference(k, fragments, merged, reference_nodes)

    @pytest.mark.parametrize("c_flank", [0, 2, 4])
    def test_domain_at_c_terminus(self, discoverer, make_kinase, reference_nodes, c_flank):
        k = make_kinase(c_flank=c_flank, **OVERLAPPING)

        fragments, merged = join_fragments(discoverer, k)

        assert merged is not None
        assert merged.end <= len(k.chain)
        assert abs(merged.end - fragments[-1][1]) <= EDGE
        assert_matches_reference(k, fragments, merged, reference_nodes)

    def test_no_hit_after_reannotation_returns_none(self, noise_chain, pskd_hmm):
        first = noise_chain.spawn_child(20, 120, "PSKD")
        second = noise_chain.spawn_child(180, 280, "PSKD")

        merged = join_overlapping_hits(
            noise_chain, lxc.ChainList([first, second]), "PSKD", pskd_hmm
        )

        assert merged is None
        assert [c.id for c in noise_chain.children] == [first.id, second.id]

    @pytest.mark.parametrize("min_fragment_cov, joined", [(0.5, False), (0.0, True)])
    def test_fragment_missing_from_reannotated_hit(
        self, discoverer, kinase, min_fragment_cov, joined
    ):
        # The second "fragment" is random sequence, so the re-annotated hit covers only the
        # first. Joining would silently drop the second fragment.
        (domain,) = discoverer.annotate([kinase.chain])
        n = len(kinase.chain)
        tail = kinase.chain.spawn_child(n - 40, n - 5, "PSKD")

        merged = join_overlapping_hits(
            kinase.chain,
            lxc.ChainList([domain, tail]),
            "PSKD",
            discoverer.pyhmm,
            min_fragment_cov=min_fragment_cov,
        )

        assert (merged is not None) is joined
        if not joined:
            assert [c.id for c in kinase.chain.children] == [domain.id, tail.id]


class TestMergedMeta:
    """Merged hits carry the same fields, types and definitions as unmerged ones."""

    @pytest.fixture(params=[NON_OVERLAPPING, OVERLAPPING], ids=["non-overlapping", "overlapping"])
    def merged(self, request, discoverer, make_kinase):
        k = make_kinase(**request.param)
        fragments = list(discoverer.annotate([k.chain]))
        discoverer.join_hits(k.chain)
        (merged,) = k.chain.children
        return merged, fragments

    def test_stats_are_floats(self, merged):
        for key in STAT_KEYS:
            assert isinstance(merged[0].meta[f"PSKD_{key}"], float), key

    def test_has_all_fields_of_an_unmerged_hit(self, merged, discoverer, kinase):
        (plain,) = discoverer.annotate([kinase.chain])

        assert {k for k in plain.meta if k.startswith("PSKD_")} <= set(merged[0].meta)

    def test_coverages_are_relative_to_the_merged_span(self, merged, pskd_hmm):
        child, _ = merged
        numbered = sum(x is not None for x in child["PSKD"])

        assert child.meta["PSKD_cov_hmm"] == pytest.approx(numbered / pskd_hmm.hmm.M)
        assert child.meta["PSKD_cov_seq"] == pytest.approx(numbered / len(child))

    def test_records_fragments_and_insert(self, merged):
        child, (first, second) = merged

        assert child.meta["merge_n_fragments"] == 2
        assert child.meta["merge_insert_len"] == second.start - first.end - 1

    def test_score_is_unambiguous(self, merged):
        # `resolve_overlaps` finds a segment's score as its only `*_score` meta entry
        assert get_score(merged[0]) == merged[0].meta["PSKD_score"]

    def test_plain_and_merged_hits_make_one_table(self, merged, discoverer, kinase):
        (plain,) = discoverer.annotate([kinase.chain])

        table = pl.DataFrame(
            {k: [h.meta[f"PSKD_{k}"] for h in (plain, merged[0])] for k in STAT_KEYS}
        )

        assert set(table.dtypes) == {pl.Float64}


class TestDeletionType:
    """Missing HMM nodes without an insert, e.g. a deletion in the activation loop."""

    def test_deletion_is_joined_directly_and_gap_recorded(
        self, discoverer, make_noise, split_at_node
    ):
        a_n, _ = split_at_node(DOMAIN_A, 120)
        _, a_c = split_at_node(DOMAIN_A, 152)
        chain = protein(make_noise, 50, a_n, a_c, 50)
        assert len(list(discoverer.annotate([chain]))) == 2

        discoverer.join_hits(chain)

        (merged,) = chain.children
        assert merged.meta["merge_kind"] == "direct"
        assert merged.meta["merge_insert_len"] < 20
        assert merged.meta["merge_node_gap"] >= 20


class TestUnrelatedFragments:
    """Fragments of different domains next to each other: what is and isn't joined.

    Hits are joined only when adjacent and with nothing homologous in between, so a complete
    neighbouring domain keeps its partner apart.
    """

    @pytest.fixture
    def lobes(self, domain_seqs, split_at_node) -> dict[str, str]:
        a_n, a_c = split_at_node(DOMAIN_A, LOBE_NODE)
        b_n, b_c = split_at_node(DOMAIN_B, LOBE_NODE)
        return {
            "A": domain_seqs[DOMAIN_A],
            "a_n": a_n,
            "a_c": a_c,
            "B": domain_seqs[DOMAIN_B],
            "b_n": b_n,
            "b_c": b_c,
        }

    @pytest.mark.parametrize("layout", UNJOINABLE_LAYOUTS.values(), ids=UNJOINABLE_LAYOUTS)
    @pytest.mark.parametrize("linker", [50, 200])
    def test_is_not_joined(self, discoverer, make_noise, lobes, layout, linker):
        parts = {**lobes, "link": linker}
        chain = protein(make_noise, *(parts[p] if isinstance(p, str) else p for p in layout))
        hits = list(discoverer.annotate([chain]))
        assert hits

        discoverer.join_hits(chain)

        assert all("merged" not in c.meta for c in chain.children)
        assert spans(chain.children) == spans(hits)

    def test_known_limitation_lobes_of_unrelated_domains_are_joined(
        self, discoverer, make_noise, lobes
    ):
        # With nothing homologous in between, the N-lobe of one domain and the C-lobe of another
        # are indistinguishable from a split domain. Evidence beyond the HMM would be needed to
        # tell them apart. `merge_insert_len` and `merge_n_fragments` allow flagging such hits.
        chain = protein(make_noise, 50, lobes["a_n"], 200, lobes["b_c"], 50)
        assert len(list(discoverer.annotate([chain]))) == 2

        discoverer.join_hits(chain)

        (joined,) = chain.children
        assert joined.meta["merged"] is True
        assert joined.meta["merge_insert_len"] >= 150
        assert joined.meta["PSKD_cov_hmm"] > 0.9
        assert len(discoverer.post_join_filter([chain])) == 1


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
