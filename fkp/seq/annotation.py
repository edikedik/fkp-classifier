from __future__ import annotations

import operator as op
from collections import abc
from itertools import starmap
from pathlib import Path

import lXtractor.chain as lxc
import lXtractor.ext.hmm as lxh
import pyhmmer
from easydict import EasyDict
from lXtractor.core.exceptions import NoOverlap
from lXtractor.core.segment import Segment
from lXtractor.util import fetch_to_file
from loguru import logger
from more_itertools import one
from pyhmmer.plan7 import HMM, HMMFile, Domain, OptimizedProfile, Alignment
from toolz import valmap
from tqdm import tqdm

from fkp.assets import hmm_dir
from fkp.constants import HMM_FILES, PLANT_HMM_URL, PLANT_HMMS_PATH, RESOURCES_PATH


def hmm_paths() -> EasyDict:
    """Paths to the annotation HMMs, keyed by annotation name (fetched on first use)."""
    base = hmm_dir()
    return EasyDict({key: base / name for key, name in HMM_FILES.items()})


def split_hmm(path: Path, get_path: abc.Callable[[HMM], Path], verbose: bool = False):
    with HMMFile(path) as hmms:
        if verbose:
            hmms = tqdm(hmms, desc="Splitting HMM")
        for hmm in hmms:
            hmm_path = get_path(hmm)
            hmm_path.parent.mkdir(exist_ok=True, parents=True)
            with hmm_path.open("wb") as f:
                hmm.write(f)


def load_pfam() -> lxh.Pfam:
    pfam = lxh.Pfam()
    try:
        pfam.read(hmm=False)
    except FileNotFoundError:
        logger.warning(
            "Pfam was not initialized. "
            "Will fetch and parse Pfam from scratch. "
            "This might take a while..."
        )
        pfam.fetch()
        pfam.parse()
    return pfam


def fetch_plant_hmms():
    path_plants = fetch_to_file(PLANT_HMM_URL, root_dir=RESOURCES_PATH)
    return path_plants


def split_plant_hmms(path: Path, verbose: bool = False):
    def make_path(hmm: HMM):
        return (
            PLANT_HMMS_PATH / f"{hmm.name.replace(' ', '_').replace('-', '_')}.hmm"
        )

    split_hmm(path, make_path, verbose)


def get_score(cs: Segment) -> float:
    return one(v for k, v in cs.meta.items() if k.endswith("_score"))


def make_map_name(hmm: HMM) -> str:
    return hmm.name.replace(" ", "_").replace("-", "_")


def load_profiles() -> dict[str, dict[str, OptimizedProfile]]:
    def load(p: Path):
        with HMMFile(p) as hmms:
            # try:
            #     hmms = hmms.optimized_profiles()
            # except ValueError:
            #     logger.warning(f"Failed to make optimized profiles from HMMs in {p}")
            return {prof.name: prof for prof in hmms}

    return valmap(load, hmm_paths())


class Annotator:
    """
    A simple wrapper class helping to annotate a sequence by HMM models.
    """

    def __init__(self, cfg: EasyDict):
        self.cfg = cfg
        self.profiles = load_profiles()
        report = "; ".join(f"{k} {len(v)}" for k, v in self.profiles.items())
        logger.info(f"Loaded profiles. {report}. Config: {cfg}")

    def _accept_domain(self, d: Domain, cov_hmm: float, cov_seq: float) -> bool:
        size = d.alignment.target_to - d.alignment.target_from

        keys = ("min_cov_hmm", "min_cov_seq", "min_score", "min_size", "max_pvalue")
        values = (cov_hmm, cov_seq, d.score, size, d.pvalue)
        ops = (op.ge, op.ge, op.ge, op.ge, op.lt)

        criteria = starmap(
            lambda k, v, o: self.cfg.get(k, None) is None or o(v, self.cfg[k]),
            zip(keys, values, ops),
        )
        accepted = all(criteria)
        criteria_fmt = ",".join("{}={:.2f}".format(k, v) for k, v in zip(keys, values))
        # logger.debug(f"Criteria={criteria_fmt}. Accepted={accepted}.")
        return accepted

    def _calculate_coverage(
        self, aln: Alignment, hmm: HMM
    ) -> tuple[list[int | None], float, float]:
        num = [hmm_i for seq_i, hmm_i in lxh._enumerate_numbering(aln) if seq_i]

        # n = the number of valid HMM nodes covered
        # => 2 3 4 5 => 4
        n = sum(1 for x in num if x is not None)

        # SEQ coverage 4 / 6
        cov_seq = n / len(num)
        # HMM coverage 4 / M
        cov_hmm = n / hmm.M
        return num, cov_hmm, cov_seq

    def annotate(
        self,
        profile_keys: abc.Iterable[str],
        chains: abc.Sequence[lxc.ChainSequence],
        hmm2name: abc.Callable[[HMM], str] = make_map_name,
        **kwargs,
    ) -> abc.Iterator[lxc.ChainSequence]:
        """
        Run `hmmscan` against HMM models.

        :return: Iterator over hits sorted by bitscore from highest to lowest.
        """

        logger.info(f"HMM annotation. Sequences={len(chains)}, profiles={profile_keys}")

        dseq = list(map(lxh.digitize_seq, chains))
        for pk in profile_keys:
            logger.info(f"Starting annotation for {pk}.")
            hmms_map = self.profiles[pk]
            hmms = list(hmms_map.values())
            top_hits_iter = pyhmmer.hmmer.hmmscan(dseq, hmms, cpus=self.cfg.get("num_proc", 1))
            for top_hits, chain_seq in zip(top_hits_iter, chains):
                for hit in top_hits:
                    if not hit.included:
                        continue
                    for dom in hit.domains:
                        aln = dom.alignment
                        hmm = hmms_map[aln.hmm_name]
                        num, cov_hmm, cov_seq = self._calculate_coverage(aln, hmm)

                        if self._accept_domain(dom, cov_hmm, cov_seq):
                            map_name = hmm2name(hmm).replace("|", "")
                            if not map_name:
                                map_name = "UNK"
                            elif map_name[0].isdigit():
                                map_name = f"X_{map_name}"

                            offset = chain_seq.start - 1
                            try:
                                child = chain_seq.spawn_child(
                                    aln.target_from + offset,
                                    aln.target_to + offset,
                                    map_name,
                                    category=pk,
                                    **kwargs,
                                )
                            except NoOverlap as e:
                                logger.warning(
                                    f"Failed to spawn child for map_name={map_name}, "
                                    f"seq={chain_seq}. "
                                    f"Inspect the logged exception below"
                                )
                                logger.exception(e)
                                continue

                            child.add_seq(map_name, num)
                            child.meta[f"{map_name}_pvalue"] = dom.pvalue
                            child.meta[f"{map_name}_score"] = dom.score
                            child.meta[f"{map_name}_bias"] = dom.bias
                            child.meta[f"{map_name}_cov_seq"] = cov_seq
                            child.meta[f"{map_name}_cov_hmm"] = cov_hmm

                            yield child


if __name__ == "__main__":
    raise RuntimeError
