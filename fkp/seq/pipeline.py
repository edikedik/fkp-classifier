"""Pipeline orchestrating PK domain discovery, annotation and overlap resolution."""

from __future__ import annotations

import multiprocessing
import operator as op
import typing as t
from collections import abc
from functools import cached_property

import lXtractor.chain as lxc
import lXtractor.ext.hmm as lxh
from loguru import logger
from lXtractor.core import Segment
from lXtractor.core.exceptions import LengthMismatch
from lXtractor.core.segment import resolve_overlaps
from lXtractor.util import apply

from fkp.config import EasyDict
from fkp.constants import HIT_SEP, PSKD_NAME
from fkp.seq.annotation import Annotator, get_score
from fkp.seq.discovery import PKDiscoverer


def _hmm_assign_name(pyhmm: lxh.PyHMMer | None) -> str:
    """Return the decoded HMM name, or ``PSKD_NAME`` if there is no HMM or name."""
    if pyhmm is None:
        return PSKD_NAME
    name = pyhmm.hmm.name
    if isinstance(name, bytes):
        name = name.decode()
    return name or PSKD_NAME


class Pipeline:
    """Discover, annotate and de-overlap PK domains in chain sequences.

    Domains are children of the input ``lxc.ChainSequence`` objects; their coordinates are
    1-based inclusive.

    Parameters
    ----------
    cfg
        Pipeline config. Uses ``discovery`` (passed to ``PKDiscoverer``), ``annotation``
        (passed to ``Annotator`` on first use), ``PKD_HMM`` and ``PKD_ASSIGN_NAME``
        (optional custom domain HMM and its name), ``num_proc`` (``None`` -> 1,
        ``0`` -> all cores), ``use_joblib`` and ``min_domains`` (default 1). The ``num_proc``
        entry is normalized in place.

    Attributes
    ----------
    cfg
        Pipeline config.
    discoverer
        Finds PK domain hits and joins fragmentary ones.
    plant_hmms
        Placeholder for plant HMMs; unused.
    """

    def __init__(self, cfg: EasyDict) -> None:
        self.cfg = cfg
        pkd_hmm = cfg.get("PKD_HMM", None)
        assign_name = cfg.get("PKD_ASSIGN_NAME") or _hmm_assign_name(pkd_hmm)
        self.discoverer = PKDiscoverer(cfg.discovery, pkd_hmm, assign_name)

        match self.cfg.get("num_proc"):
            case None:
                self.cfg.num_proc = 1
            case 0:
                self.cfg.num_proc = multiprocessing.cpu_count()

        self.plant_hmms = None

    @cached_property
    def annotator(self) -> Annotator:
        """Annotation HMM wrapper, created on first access."""
        # Loading the annotation HMMs is expensive and unnecessary for discovery-only runs.
        return Annotator(self.cfg.annotation)

    def _apply_wrapper[T, R](
        self, fn: abc.Callable[[T], R], it: abc.Iterable[T], task: str
    ) -> abc.Iterator[R]:
        """Apply ``fn`` over ``it`` with a progress bar labeled ``task``."""
        yield from apply(fn, it, True, task, self.cfg.num_proc, use_joblib=self.cfg.use_joblib)

    def annotate(self, chains: abc.Sequence[lxc.ChainSequence], is_plant: bool) -> None:
        """Annotate chains in place with Pfam, KinCore and, optionally, plant PKfam HMMs.

        Parameters
        ----------
        chains
            Chains to annotate; hits are added as their children.
        is_plant
            Also annotate with the plant PK-family HMMs.
        """
        keys = ["pfam_domain", "pfam_family", "pfam_motif", "kincore_pkfam"]
        if is_plant:
            keys.append("plants_pkfam")
        num_hits = sum(1 for _ in self.annotator.annotate(keys, chains))
        logger.info(f"Total hits={num_hits}.")

    def discover_one(self, cs: lxc.ChainSequence) -> lxc.ChainSequence:
        """Find PK domain hits in a chain and join fragmentary ones.

        Parameters
        ----------
        cs
            Chain to search.

        Returns
        -------
        chain
            The input chain with hits attached as children. Children are cleared if a
            length mismatch occurs.
        """
        try:
            hits = list(self.discoverer.annotate([cs]))
            if len(hits) > 0:
                self.discoverer.join_hits(cs)
        except LengthMismatch as e:
            logger.error(
                f"Sequence {cs}. Length mismatch: {e}. Inspect and debug the "
                f"exception below. Skipping domain annotation."
            )
            logger.exception(e)
            cs.children = lxc.ChainList([])
        return cs

    @staticmethod
    def resolve_overlaps(
        cs: lxc.ChainSequence,
        value_fn: abc.Callable[[Segment], float] = get_score,
    ) -> lxc.ChainSequence:
        """Remove overlapping children, resolving overlaps within each category separately.

        Parameters
        ----------
        cs
            Chain whose children are de-overlapped in place.
        value_fn
            Scores a child; higher-scoring children are preferred in an overlap.

        Returns
        -------
        chain
            The input chain.
        """
        groups = dict(cs.children.groupby(lambda x: tuple(x.categories)))
        for g, gg in groups.items():
            kept = resolve_overlaps(gg, value_fn=value_fn, max_it=1000)
            gg_no_ov = lxc.ChainList(t.cast(abc.Iterable[lxc.ChainSequence], kept))
            if len(gg_no_ov) == len(gg):
                continue
            # logger.debug(
            #     f"Group={g}, Overlapping_seqs={gg}, Non-overlapping: {gg_no_ov}"
            # )
            # logger.debug(f"Children before: {cs.children}")
            cs.children = lxc.ChainList(
                sorted(
                    (x for x in cs.children if tuple(x.categories) != g or x in gg_no_ov),
                    key=op.attrgetter("start"),
                )
            )
            # logger.debug(f"Children after: {cs.children}")
        return cs

    def fmt_hit_composition(self, cs: lxc.ChainSequence) -> lxc.ChainSequence:
        """Store a string summary of the chain's hits in its metadata.

        Hits are formatted as ``<start-name-end>`` (1-based inclusive), sorted by start and
        joined with ``HIT_SEP``. Written to ``meta["{category}_hits"]`` for each category
        and to ``meta["hits"]`` for all children.

        Parameters
        ----------
        cs
            Chain whose ``meta`` is updated in place.

        Returns
        -------
        chain
            The input chain.
        """

        def fmt(hit: lxc.ChainSequence) -> str:
            return f"<{hit.start}-{hit.name}-{hit.end}>"

        for cat in cs.children.categories:
            hits = sorted(cs.children[cat], key=op.attrgetter("start"))
            cs.meta[f"{cat}_hits"] = HIT_SEP.join(map(fmt, hits))
        cs.meta["hits"] = HIT_SEP.join(map(fmt, sorted(cs.children, key=op.attrgetter("start"))))

        return cs

    def _tag_target_domains(self, cs: lxc.ChainSequence) -> lxc.ChainSequence:
        """Mark domains named ``assign_name`` with ``meta["is_target"] = True``."""
        for domain in cs.children[self.discoverer.assign_name]:
            domain.meta["is_target"] = True
        return cs

    def run(
        self,
        chains: abc.Iterable[lxc.ChainSequence],
        is_plant: bool = False,
        just_discover: bool = False,
    ) -> lxc.ChainList[lxc.ChainSequence]:
        """Run discovery, post-join filtering, annotation and overlap resolution.

        Parameters
        ----------
        chains
            Chains to process.
        is_plant
            Also annotate with the plant PK-family HMMs.
        just_discover
            Stop after discovery and filtering, skipping annotation and overlap
            resolution.

        Returns
        -------
        chains
            Chains retaining at least ``min_domains`` accepted PK hits, which are tagged
            with ``meta["is_target"]``.
        """
        assign = self.discoverer.assign_name
        chains = map(self.discover_one, chains)
        chains = lxc.ChainList(
            filter(
                lambda x: len(x.children[assign]) >= self.cfg.get("min_domains", 1),
                chains,
            )
        )
        logger.info(f"Discovered {len(chains)} chains with PKD hits.")

        chains = self.discoverer.post_join_filter(chains)
        logger.info(f"After post-join filter: {len(chains)} chains with PKD hits.")

        chains = chains.apply(lambda x: self._tag_target_domains(x))

        if just_discover:
            return chains

        if len(chains) > 0:
            self.annotate(chains, is_plant)

        chains = chains.apply(
            lambda x: self.resolve_overlaps(x), verbose=False, desc="", num_proc=1
        )
        chains = chains.apply(lambda x: self.fmt_hit_composition(x))
        return chains


if __name__ == "__main__":
    raise RuntimeError
