"""Shared fixtures: PSKD HMM, config copies, synthetic kinases, optional resources."""

from __future__ import annotations

import os
import random
import shutil
from collections import abc
from dataclasses import dataclass
from pathlib import Path

import lXtractor.chain as lxc
import pytest
from easydict import EasyDict
from lXtractor.ext import PyHMMer
from lXtractor.util import read_fasta

from fkp.assets import has_hmms
from fkp.config import ConfigLoader
from fkp.constants import CACHE_DIR, HMM_DIR_ENV, HMMS_BASE, MSA_PATH
from fkp.seq.annotation import Annotator
from fkp.seq.discovery import PKDiscoverer, get_pskd_hmm
from fkp.seq.pipeline import Pipeline

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
# Record of `sbmsa_latest.fasta` used as the default embedded domain.
BASE_DOMAIN = "JAK1_JH2"


@dataclass(frozen=True)
class SyntheticKinase:
    """A protein built around real PSKD domain(s), with known ground-truth positions.

    Attributes
    ----------
    chain
        The assembled sequence.
    pieces
        1-based inclusive ``(start, end)`` spans of the embedded domain pieces in
        sequence order. A domain split by an insert contributes two pieces.
    """

    chain: lxc.ChainSequence
    pieces: tuple[tuple[int, int], ...]

    @property
    def span(self) -> tuple[int, int]:
        """Span from the first to the last embedded domain piece."""
        return self.pieces[0][0], self.pieces[-1][1]


def _noise(rng: random.Random, length: int) -> str:
    """Random protein; relies only on `random()`, whose stream is stable across versions."""
    return "".join(AMINO_ACIDS[int(rng.random() * len(AMINO_ACIDS))] for _ in range(length))


def _find_annotation_hmms() -> Path | None:
    """Locate annotation HMMs like `fkp.assets.hmm_dir`, but never download."""
    candidates = [Path(env) for env in [os.environ.get(HMM_DIR_ENV)] if env]
    candidates += [HMMS_BASE, CACHE_DIR / "hmm"]
    return next((p for p in candidates if has_hmms(p)), None)


# Sequences and resources


@pytest.fixture(scope="session")
def domain_seqs() -> dict[str, str]:
    """Ungapped PSKD domain sequences from the shipped alignment, keyed by record name."""
    return {
        header.split()[0]: seq.replace("-", "").upper()
        for header, seq in read_fasta(MSA_PATH, strip_id=False)
    }


@pytest.fixture(scope="session")
def make_noise() -> abc.Callable[[int, int], str]:
    """Factory of reproducible random protein sequences: ``make_noise(length, seed=0)``."""

    def make(length: int, seed: int = 0) -> str:
        return _noise(random.Random(seed), length)

    return make


@pytest.fixture(scope="session")
def make_kinase(domain_seqs: dict[str, str]) -> abc.Callable[..., SyntheticKinase]:
    """Factory of synthetic kinases: random flanks around real PSKD domain(s).

    Keyword arguments of the factory: `n_flank` / `c_flank` (flank lengths), `insert_len`
    (random insert splitting each domain in half), `n_domains` and `linker_len` (tandem
    domains), `domain` (alignment record name), `seed`, `name`, and `start` (first residue
    number of the chain).
    """

    def make(
        *,
        n_flank: int = 50,
        c_flank: int = 50,
        insert_len: int = 0,
        n_domains: int = 1,
        linker_len: int = 100,
        domain: str = BASE_DOMAIN,
        seed: int = 0,
        name: str = "synthetic",
        start: int = 1,
    ) -> SyntheticKinase:
        rng = random.Random(seed)

        def noise(n: int) -> str:
            return _noise(rng, n)

        dom = domain_seqs[domain]
        halves = [dom] if not insert_len else [dom[: len(dom) // 2], dom[len(dom) // 2 :]]
        seq = noise(n_flank)
        pieces: list[tuple[int, int]] = []
        for i in range(n_domains):
            if i:
                seq += noise(linker_len)
            for j, chunk in enumerate(halves):
                if j:
                    seq += noise(insert_len)
                pieces.append((start + len(seq), start + len(seq) + len(chunk) - 1))
                seq += chunk
        seq += noise(c_flank)
        chain = lxc.ChainSequence.from_string(seq, name=name, start=start)
        return SyntheticKinase(chain, tuple(pieces))

    return make


@pytest.fixture(scope="session")
def overlap() -> abc.Callable[[tuple[int, int], tuple[int, int]], int]:
    """Number of residues shared by two 1-based inclusive ``(start, end)`` spans."""

    def calc(a: tuple[int, int], b: tuple[int, int]) -> int:
        return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)

    return calc


@pytest.fixture(scope="session")
def reference_nodes(
    pskd_hmm: PyHMMer,
) -> abc.Callable[[SyntheticKinase], dict[int, int]]:
    """Factory of reference HMM numberings of synthetic kinases.

    The embedded domain pieces are annotated on their own (no flanks, no insert), and the
    resulting nodes are keyed by the residues' positions in the full chain. Independent of
    hit joining, so it serves as ground truth. It can't number residues the bare domain lacks,
    so compare away from fragment boundaries.
    """

    def calc(kinase: SyntheticKinase) -> dict[int, int]:
        chain = kinase.chain
        seq = "".join(chain.seq1[a - chain.start : b - chain.start + 1] for a, b in kinase.pieces)
        positions = [p for a, b in kinase.pieces for p in range(a, b + 1)]
        (hit,) = pskd_hmm.annotate(
            [lxc.ChainSequence.from_string(seq)], new_map_name="PSKD", keep=False
        )
        return {
            positions[hit.start - 1 + i]: node
            for i, node in enumerate(hit["PSKD"])
            if node is not None
        }

    return calc


@pytest.fixture(scope="session")
def split_at_node(
    domain_seqs: dict[str, str], pskd_hmm: PyHMMer
) -> abc.Callable[[str, int], tuple[str, str]]:
    """Factory cutting a domain into its N- and C-lobe parts at an HMM node.

    ``split_at_node(name, node)`` returns the residues up to the last one numbered ``<= node``
    and from the first one numbered ``> node``. Residues without numbering between them are
    dropped.
    """

    def split(name: str, node: int) -> tuple[str, str]:
        seq = domain_seqs[name]
        (hit,) = pskd_hmm.annotate(
            [lxc.ChainSequence.from_string(seq)], new_map_name="PSKD", keep=False
        )
        numbered = [
            (i, n) for i, n in zip(range(hit.start - 1, hit.end), hit["PSKD"], strict=True) if n
        ]
        last_n = max(i for i, n in numbered if n <= node)
        first_c = min(i for i, n in numbered if n > node)
        return seq[: last_n + 1], seq[first_c:]

    return split


@pytest.fixture
def kinase(make_kinase: abc.Callable[..., SyntheticKinase]) -> SyntheticKinase:
    """One kinase domain with 50-residue random flanks."""
    return make_kinase()


@pytest.fixture
def noise_chain(make_noise: abc.Callable[[int, int], str]) -> lxc.ChainSequence:
    """A random 300-residue protein without kinase domains."""
    return lxc.ChainSequence.from_string(make_noise(300, 1), name="noise")


# Config and pipeline objects


@pytest.fixture
def pipeline_cfg() -> EasyDict:
    """Fresh `Pipeline` section of the default config (safe to mutate)."""
    return ConfigLoader().pipeline()


@pytest.fixture
def discovery_cfg(pipeline_cfg: EasyDict) -> EasyDict:
    return pipeline_cfg.discovery


@pytest.fixture(scope="session")
def pskd_hmm() -> PyHMMer:
    """PSKD HMM built from the shipped alignment (takes ~0.1 s)."""
    return get_pskd_hmm()


@pytest.fixture
def discoverer(discovery_cfg: EasyDict, pskd_hmm: PyHMMer) -> PKDiscoverer:
    return PKDiscoverer(discovery_cfg, pskd_hmm)


@pytest.fixture
def pipeline(pipeline_cfg: EasyDict, pskd_hmm: PyHMMer) -> Pipeline:
    """Pipeline with the shared PSKD HMM; the annotator is loaded lazily (and needs HMMs)."""
    pipeline_cfg.PKD_HMM = pskd_hmm
    return Pipeline(pipeline_cfg)


# Optional resources: tests depending on them are skipped when absent


@pytest.fixture(scope="session")
def annotation_hmm_dir() -> Path:
    """Directory with annotation HMMs (gitignored; skip tests if unavailable)."""
    path = _find_annotation_hmms()
    if path is None:
        pytest.skip(f"Annotation HMMs not found (set ${HMM_DIR_ENV} or fill {HMMS_BASE})")
    return path


@pytest.fixture(scope="session")
def annotator(annotation_hmm_dir: Path) -> Annotator:
    """Annotator over the real HMMs (loading takes ~1 s). Mutate `.cfg` via monkeypatch."""
    return Annotator(ConfigLoader().pipeline().annotation)


@pytest.fixture
def annotating_pipeline(pipeline: Pipeline, annotator: Annotator) -> Pipeline:
    """Pipeline reusing the session-wide annotator instead of reloading HMMs."""
    pipeline.annotator = annotator
    return pipeline


@pytest.fixture(scope="session")
def cdhit_exec() -> str:
    """Path to the `cd-hit` executable (skip tests if it isn't installed)."""
    exe = shutil.which("cd-hit")
    if exe is None:
        pytest.skip("cd-hit executable not found")
    return exe
