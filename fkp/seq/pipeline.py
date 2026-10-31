from __future__ import annotations

import multiprocessing
from collections import abc
from functools import cached_property

import lXtractor.chain as lxc
from easydict import EasyDict
from lXtractor.core import Segment
from lXtractor.core.exceptions import LengthMismatch
from lXtractor.core.segment import resolve_overlaps
from lXtractor.util import apply
from loguru import logger

import lXtractor.ext.hmm as lxh

from fkp.seq.annotation import Annotator, get_score
from fkp.constants import HIT_SEP, PSKD_NAME
from fkp.seq.discovery import PKDiscoverer


def _hmm_assign_name(pyhmm: lxh.PyHMMer | None) -> str:
    if pyhmm is None:
        return PSKD_NAME
    name = pyhmm.hmm.name
    if isinstance(name, bytes):
        name = name.decode()
    return name or PSKD_NAME


class Pipeline:
    def __init__(self, cfg: EasyDict):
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
        # Loading the annotation HMMs is expensive and unnecessary for discovery-only runs.
        return Annotator(self.cfg.annotation)

    def _apply_wrapper(self, fn, it, task):
        yield from apply(
            fn, it, True, task, self.cfg.num_proc, use_joblib=self.cfg.use_joblib
        )

    def annotate(self, chains: abc.Sequence[lxc.ChainSequence], is_plant: bool):
        keys = ["pfam_domain", "pfam_family", "pfam_motif", "kincore_pkfam"]
        if is_plant:
            keys.append("plants_pkfam")
        num_hits = sum(1 for _ in self.annotator.annotate(keys, chains))
        logger.info(f"Total hits={num_hits}.")

    def discover_one(self, cs: lxc.ChainSequence) -> lxc.ChainSequence:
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
    ):
        groups = dict(cs.children.groupby(lambda x: tuple(x.categories)))
        for g, gg in groups.items():
            gg_no_ov = lxc.ChainList(
                resolve_overlaps(gg, value_fn=value_fn, max_it=1000)
            )
            if len(gg_no_ov) == len(gg):
                continue
            # logger.debug(
            #     f"Group={g}, Overlapping_seqs={gg}, Non-overlapping: {gg_no_ov}"
            # )
            # logger.debug(f"Children before: {cs.children}")
            cs.children = cs.children.filter(
                lambda x: tuple(x.categories) != g or x in gg_no_ov
            ).sort(key=lambda x: x.start)
            # logger.debug(f"Children after: {cs.children}")
        return cs

    def fmt_hit_composition(self, cs: lxc.ChainSequence) -> lxc.ChainSequence:
        def fmt(hit: lxc.ChainSequence):
            return f"<{hit.start}-{hit.name}-{hit.end}>"

        for cat in cs.children.categories:
            hits = cs.children[cat].sort(key=lambda x: x.start)
            cs.meta[f"{cat}_hits"] = HIT_SEP.join(map(fmt, hits))
        cs.meta["hits"] = HIT_SEP.join(
            map(fmt, cs.children.sort(key=lambda x: x.start))
        )

        return cs

    def _tag_target_domains(self, cs: lxc.ChainSequence) -> lxc.ChainSequence:
        for domain in cs.children[self.discoverer.assign_name]:
            domain.meta["is_target"] = True
        return cs

    def run(
        self,
        chains: abc.Iterable[lxc.ChainSequence],
        is_plant: bool = False,
        just_discover: bool = False,
    ) -> lxc.ChainList[lxc.ChainSequence]:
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

        chains = chains.apply(self._tag_target_domains)

        if just_discover:
            return chains

        if len(chains) > 0:
            self.annotate(chains, is_plant)

        chains = chains.apply(self.resolve_overlaps, verbose=False, desc="", num_proc=1)
        chains = chains.apply(self.fmt_hit_composition)
        return chains


if __name__ == "__main__":
    raise RuntimeError
