"""Tests for `fkp.seq.annotation`: HMM paths, naming/scoring helpers, and `Annotator`.

`Annotator` tests need the (untracked) annotation HMMs and are skipped without them.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from fkp.constants import HMM_DIR_ENV, HMM_FILES
from fkp.seq.annotation import get_score, hmm_paths, make_map_name

PROFILE_KEYS = ["pfam_domain", "pfam_family", "pfam_motif", "kincore_pkfam"]


class TestHmmPaths:
    def test_maps_every_profile_key_to_its_file(self, tmp_path, monkeypatch):
        for name in HMM_FILES.values():
            (tmp_path / name).touch()
        monkeypatch.setenv(HMM_DIR_ENV, str(tmp_path))

        paths = hmm_paths()

        assert set(paths) == set(HMM_FILES)
        assert all(paths[k] == tmp_path / HMM_FILES[k] for k in HMM_FILES)

    def test_incomplete_dir_raises(self, tmp_path, monkeypatch):
        (tmp_path / next(iter(HMM_FILES.values()))).touch()
        monkeypatch.setenv(HMM_DIR_ENV, str(tmp_path))

        with pytest.raises(FileNotFoundError, match=HMM_DIR_ENV):
            hmm_paths()


class TestMakeMapName:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("Pkinase", "Pkinase"),
            ("PK Tyr-Ser", "PK_Tyr_Ser"),
            ("a b-c d", "a_b_c_d"),
        ],
    )
    def test_replaces_spaces_and_dashes(self, name, expected):
        assert make_map_name(SimpleNamespace(name=name)) == expected


class TestGetScore:
    def test_picks_the_score_entry(self):
        seg = SimpleNamespace(meta={"PSKD_pvalue": 0.1, "PSKD_score": 42.0, "other": 1})
        assert get_score(seg) == 42.0

    @pytest.mark.parametrize(
        "meta", [{"PSKD_pvalue": 0.1}, {"A_score": 1.0, "B_score": 2.0}], ids=["none", "many"]
    )
    def test_requires_exactly_one_score(self, meta):
        with pytest.raises(ValueError):
            get_score(SimpleNamespace(meta=meta))


class TestAnnotator:
    def test_loads_all_profile_sets(self, annotator):
        assert set(annotator.profiles) == set(HMM_FILES)
        assert all(len(profiles) > 0 for profiles in annotator.profiles.values())

    def test_annotates_embedded_kinase(self, annotator, kinase, overlap):
        chain = kinase.chain

        hits = list(annotator.annotate(PROFILE_KEYS, [chain]))

        assert hits
        assert {h.categories[0] for h in hits} <= set(PROFILE_KEYS)
        assert "pfam_domain" in {h.categories[0] for h in hits}
        for hit in hits:
            assert hit.parent is chain
            assert chain.start <= hit.start <= hit.end <= chain.end
        domain_hit = next(h for h in hits if h.categories[0] == "pfam_domain")
        span = kinase.span
        assert overlap((domain_hit.start, domain_hit.end), span) >= 0.5 * (span[1] - span[0] + 1)

    def test_hit_meta_passes_configured_thresholds(self, annotator, kinase):
        hits = list(annotator.annotate(PROFILE_KEYS, [kinase.chain]))

        for hit in hits:
            name = hit.name
            for key in ("pvalue", "score", "bias", "cov_seq", "cov_hmm"):
                assert f"{name}_{key}" in hit.meta
            assert hit.meta[f"{name}_cov_hmm"] >= annotator.cfg.min_cov_hmm
            assert hit.meta[f"{name}_cov_seq"] >= annotator.cfg.min_cov_seq
            assert hit.meta[f"{name}_pvalue"] < annotator.cfg.max_pvalue
            assert len(hit[name]) == len(hit)

    def test_no_hits_in_noise(self, annotator, noise_chain):
        assert list(annotator.annotate(PROFILE_KEYS, [noise_chain])) == []

    def test_is_lazy(self, annotator, kinase):
        it = annotator.annotate(PROFILE_KEYS, [kinase.chain])
        assert len(kinase.chain.children) == 0

        next(it)

        assert len(kinase.chain.children) >= 1

    def test_strict_threshold_rejects_everything(self, annotator, kinase, monkeypatch):
        monkeypatch.setitem(annotator.cfg, "min_cov_hmm", 1.01)
        assert list(annotator.annotate(PROFILE_KEYS, [kinase.chain])) == []

    def test_none_threshold_disables_criterion(self, annotator, kinase, monkeypatch):
        monkeypatch.setitem(annotator.cfg, "min_cov_hmm", 1.01)
        assert list(annotator.annotate(PROFILE_KEYS, [kinase.chain])) == []

        monkeypatch.setitem(annotator.cfg, "min_cov_hmm", None)
        assert list(annotator.annotate(PROFILE_KEYS, [kinase.chain]))

    def test_coordinates_follow_chain_start(self, annotator, make_kinase):
        base, shifted = make_kinase(start=1), make_kinase(start=101)

        def spans(k):
            hits = annotator.annotate(["pfam_domain"], [k.chain])
            return [(h.name, h.start, h.end) for h in hits]

        assert spans(shifted) == [(n, s + 100, e + 100) for n, s, e in spans(base)]

    def test_unknown_profile_key_raises(self, annotator, kinase):
        with pytest.raises(KeyError):
            list(annotator.annotate(["no_such_profiles"], [kinase.chain]))

    @pytest.mark.parametrize(
        "raw, expected",
        [("", "UNK"), ("7abc", "X_7abc"), ("a|b", "ab"), ("|", "UNK")],
    )
    def test_map_names_are_sanitized(self, annotator, kinase, raw, expected):
        hits = annotator.annotate(["pfam_domain"], [kinase.chain], hmm2name=lambda _: raw)
        assert {h.name for h in hits} == {expected}

    def test_kwargs_reach_spawn_child(self, annotator, kinase):
        hits = list(annotator.annotate(["pfam_domain"], [kinase.chain], keep=False))

        assert hits
        assert len(kinase.chain.children) == 0
