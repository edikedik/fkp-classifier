"""PK domain discovery with the PSKD HMM, including merging of fragmentary hits."""

from __future__ import annotations

import operator as op
import typing as t
from collections import abc
from itertools import islice
from pathlib import Path

import lXtractor.chain as lxc
import lXtractor.ext.hmm as lxh
import numpy as np
from easydict import EasyDict
from loguru import logger
from lXtractor.ext import PyHMMer
from lXtractor.util import biotite_align, read_fasta
from more_itertools import mark_ends, one, split_when
from tqdm import tqdm

from fkp.constants import MSA_PATH, PSKD_NAME


def get_pskd_hmm(msa: Path = MSA_PATH, name: str = PSKD_NAME) -> lxh.PyHMMer:
    """Build the PK domain HMM from a FASTA multiple sequence alignment.

    Parameters
    ----------
    msa
        FASTA file with the aligned PK domain sequences.
    name
        Name assigned to the HMM.

    Returns
    -------
    pyhmm
        ``PyHMMer`` wrapping the amino-acid HMM.
    """
    return lxh.PyHMMer.from_msa(read_fasta(msa, strip_id=False), name, "amino")


def take_n_filtered[T](
    pred: abc.Callable[[T], bool], it: abc.Iterable[T], n: int
) -> abc.Iterator[T]:
    """Lazily take the first ``n`` items satisfying a predicate.

    Parameters
    ----------
    pred
        Predicate selecting items to keep.
    it
        Source items.
    n
        Maximum number of items to take.

    Returns
    -------
    items
        Iterator over at most ``n`` matching items.
    """
    return islice(filter(pred, it), n)


def unlink_from_parent(chains: abc.Sequence[lxc.ChainSequence]) -> None:
    """Detach chains from their parent's children.

    Parameters
    ----------
    chains
        Chains sharing a parent.
    """
    ids = [c.id for c in chains]
    for chain in chains:
        chain.parent = None
        chain.parent.children = chain.parent.children.filter(lambda x: x.id not in ids)


def populate_from_segments[T](
    size: int, segments: abc.Iterable[tuple[int, int, T]], fill: t.Any = None
) -> list[T]:
    """Populate an array of given size with values from non-overlapping segments.

    Positions not covered by any segment keep the ``fill`` value. Useful for combining
    fragments or annotations from different regions into a single array.

    Parameters
    ----------
    size
        Size of the resulting array.
    segments
        ``(start, end, value)`` tuples with 0-based inclusive ``start`` and ``end`` indices.
        ``value`` holds the entries to place at the segment's positions.
    fill
        Value for positions not covered by segments.

    Returns
    -------
    values
        List of ``size`` items with segment values inserted at their positions.

    Examples
    --------
    .. code-block:: python

        # Create an array of size 10 with segments at
        # positions 0-2, 4-6, and 8-9
        result = populate_from_segments(
            size=10,
            segments=[
                (0, 2, [101, 102, 103]),  # Positions 0, 1, 2
                (4, 6, [104, 105, 106]),  # Positions 4, 5, 6
                (8, 9, [107, 108])        # Positions 8, 9
            ],
            fill=None
        )
        # Result: [101, 102, 103, None, 104, 105, 106, None, 107, 108]
    """
    result_array = np.full(size, fill, dtype=type(fill))
    for start, end, val in segments:
        # Using 0-based indexing, end is inclusive
        result_array[start : end + 1] = val
    return result_array.tolist()


def join_non_overlapping_hits(
    parent: lxc.ChainSequence, hits: abc.Sequence[lxc.ChainSequence], map_name: str
) -> lxc.ChainSequence:
    """Join hits that don't overlap in their ``map_name`` numbering.

    The new child spans from the start of the first hit to the end of the last one
    (1-based inclusive, as parent coordinates), so inserts between hits are included and
    left without HMM numbering.

    Parameters
    ----------
    parent
        Parent chain sequence.
    hits
        Hits to join, sorted by start. Produced by the same HMM annotation run and present in
        ``parent.children``.
    map_name
        Name of the HMM numbering within each hit.

    Returns
    -------
    joined
        New child with combined numbering, inserted in ``parent.children`` in place of the
        original hits.
    """
    # Get the category from the first hit
    cats = hits[0].categories
    cat = cats[0] if cats else None

    # Define the full span of the new joined segment
    seg_start, seg_end = hits[0].start, hits[-1].end

    # Create segments with coordinates relative to the new segment
    # We use 0-based indexing, so we just need to adjust coordinates
    # to be relative to the new segment's start
    segments = ((hit.start - seg_start, hit.end - seg_start, hit[map_name]) for hit in hits)

    # Create the numbering array with correct size and fill the segments
    # Size is (seg_end - seg_start + 1) to include both endpoints
    hmm_numbering = populate_from_segments(seg_end - seg_start + 1, segments)

    # Find the location to insert the new child
    loc_h1 = one(i for i, c in enumerate(parent.children) if c.id == hits[0].id)

    # Create a new child for the joined segment
    child = parent.spawn_child(
        seg_start,
        seg_end,
        map_name,
        category=cat,
        keep=False,
    )

    # Assign the HMM numbering to the new child
    child[map_name] = list(hmm_numbering)

    # Insert the new child into the parent's children list
    parent.children.insert(loc_h1, child)
    child.parent = parent

    # Remove the original hits from the parent's children
    hit_ids = tuple(h.id for h in hits)
    parent.children = parent.children.filter(lambda x: x.id not in hit_ids)

    return child


def join_overlapping_hits(
    parent: lxc.ChainSequence,
    hits: abc.Sequence[lxc.ChainSequence],
    map_name: str,
    pyhmm: PyHMMer,
    boundary_offset: int = 5,
) -> lxc.ChainSequence | None:
    """Join hits that overlap in their ``map_name`` numbering.

    In contrast to :func:`join_non_overlapping_hits`, the numberings cannot be merged
    directly. Instead, hit sequences are concatenated and annotated anew to infer a
    non-overlapping HMM numbering, which is then mapped onto the parent.

    Parameters
    ----------
    parent
        Parent chain sequence.
    hits
        Hits to join, sorted by start. Produced by the same HMM annotation run and present in
        ``parent.children``.
    map_name
        Name of the HMM numbering within each hit.
    pyhmm
        ``PyHMMer`` holding the reference HMM.
    boundary_offset
        Number of extra residues taken before the first hit and after the last one when
        building the concatenated sequence.

    Returns
    -------
    joined
        New child inserted in ``parent.children`` in place of the original hits, or ``None`` if
        re-annotation does not yield exactly one hit.
    """

    def iter_hit_seqs() -> abc.Iterator[str]:
        parent_seq = parent.seq1
        for is_first, is_last, h in mark_ends(hits):
            start = h.start - boundary_offset if is_first else h.start
            end = h.end + boundary_offset if is_last else h.end
            yield parent_seq[start:end]

    merged_seq = "".join(iter_hit_seqs())
    merged_cs = lxc.ChainSequence.from_string(merged_seq)
    try:
        hit = one(
            pyhmm.annotate([merged_cs], new_map_name=map_name, keep=False),
            too_long=RuntimeError("More than one hit"),
        )
    except RuntimeError:
        return None

    # creates "S" parent numbering within the hit
    numbering = hit.map_numbering(parent, align_method=biotite_align)
    start, end = numbering[0], numbering[-1]

    # Infer category
    cats = hits[0].categories
    cat = cats[0] if cats else None

    # Create a new merged hit child subsequence
    new_child = parent.spawn_child(start, end, map_name, cat, keep=False)
    hit.relate(new_child, map_name, "i", "S")
    new_child.meta.update(filter(lambda it: map_name in it[0], hit.meta.items()))
    new_child.meta["merged"] = True
    new_child.meta["merge_kind"] = "overlapping"

    # Handle parent-child relationship and remove old hits
    loc_h1 = one(i for i, c in enumerate(parent.children) if c.id == hits[0].id)
    parent.children.insert(loc_h1, new_child)
    new_child.parent = parent
    hit_ids = tuple(h.id for h in hits)
    parent.children = parent.children.filter(lambda x: x.id not in hit_ids)
    return new_child


class PKDiscoverer:
    """Discover PK domains with a PK-domain HMM and merge fragmentary hits.

    Hits are ``lxc.ChainSequence`` children of the searched chains, with 1-based inclusive
    coordinates.

    Parameters
    ----------
    cfg
        Discovery config. Initial-hit thresholds (``min_score``, ``min_cov_hmm``,
        ``min_cov_seq``, ``min_size``) are read from its ``annotation`` block if present,
        otherwise from the top level. ``max_insert`` and ``max_overlap`` control hit merging.
        Top-level ``min_cov_hmm``, ``min_cov_seq``, ``min_score``, ``min_size`` (lower bounds)
        and ``max_pvalue`` (strict upper bound) drive :meth:`post_join_filter`; unset ones
        are not applied.
    pyhmm
        ``PyHMMer`` or an HMM input accepted by it, describing the PK domain. ``None`` loads
        the default PSKD HMM.
    assign_name
        Name given to discovered domains and to their HMM numbering.

    Attributes
    ----------
    cfg
        Discovery config.
    ann_cfg
        Config block with the initial-hit and merge-fragment thresholds.
    pyhmm
        ``PyHMMer`` used for discovery.
    assign_name
        Name of discovered domains.
    """

    def __init__(
        self,
        cfg: EasyDict,
        pyhmm: lxh.PyHMMer | lxh._HmmInpT | None,
        assign_name: str = PSKD_NAME,
    ) -> None:
        self.cfg = cfg
        # Initial-hit and merge-fragment-floor thresholds live in the nested
        # ``annotation`` block (loose); top-level ``cfg`` holds the structural
        # merge params and the strict post-join filter thresholds.
        self.ann_cfg = cfg.get("annotation", cfg)
        if pyhmm is None:
            logger.info("Initializing default PSKD HMM.")
            pyhmm = get_pskd_hmm(name=assign_name)
        if not isinstance(pyhmm, lxh.PyHMMer):
            pyhmm = lxh.PyHMMer(pyhmm)
        self.pyhmm = pyhmm
        self.assign_name = assign_name

    def annotate(
        self,
        chains: abc.Iterable[lxc.ChainSequence],
        strip_hmm_ord: bool = True,
        silent: bool = True,
    ) -> abc.Iterator[lxc.ChainSequence]:
        """Run initial domain annotation, wrapping :meth:`PyHMMer.annotate`.

        Parameters
        ----------
        chains
            Candidate chain sequences.
        strip_hmm_ord
            Strip hit numeration if multiple hits are found in the same sequence. Eg,
            ``"PSKD_1" -> "PSKD"``.
        silent
            Show no progress bar.

        Yields
        ------
        hit
            Chain sequence hit, spawned as a child of its parent chain.
        """
        if not silent:
            chains = tqdm(chains, desc="PK annotation")
        hits = self.pyhmm.annotate(
            chains,
            new_map_name=self.assign_name,
            min_score=self.ann_cfg.get("min_score", 0),
            min_cov_hmm=self.ann_cfg.get("min_cov_hmm", 0),
            min_size=self.ann_cfg.get("min_size", 1),
            min_cov_seq=self.ann_cfg.get("min_cov_seq", 0),
        )
        if strip_hmm_ord:
            for hit in hits:
                hit.name = hit.name.split("_")[0]
                yield hit
        else:
            yield from hits

    def join_hits(
        self,
        parent_chain: lxc.ChainSequence,
    ) -> None:
        """Join fragmentary hits caused by large inserts, modifying the chain in place.

        Two rounds of joining are performed:

            #. Directly mergeable hits with continuous HMM numbering are interspersed with
               inserts and concatenated into a single hit.
            #. Indirectly mergeable hits with overlapping HMM numbering are re-annotated
               after concatenation without inserts. The resulting HMM numbering is then
               transferred to a hit variant that has the original inserts.

        Parameters
        ----------
        parent_chain
            Chain whose hits (children named :attr:`assign_name`) should be joined.
        """

        def get_ends(c1: lxc.ChainSequence, c2: lxc.ChainSequence) -> tuple[int, int, int] | None:
            c1_end_item = c1.get_closest(self.assign_name, self.pyhmm.hmm.M, reverse=True)
            c2_start_item = c2.get_closest(self.assign_name, 1)

            if c1_end_item is None or c2_start_item is None:
                return None

            c1_end = c1_end_item._asdict()[self.assign_name]
            c2_start = c2_start_item._asdict()[self.assign_name]
            insert_size = c2_start_item.i - c1_end_item.i + 1
            return c1_end, c2_start, insert_size

        def not_directly_mergeable(c1: lxc.ChainSequence, c2: lxc.ChainSequence) -> bool:
            ends = get_ends(c1, c2)
            if ends is None:
                # throw a warning?
                return True
            c1_end, c2_start, insert_size = ends
            return (
                len(c1) < self.ann_cfg.min_size
                or len(c2) < self.ann_cfg.min_size
                or c1_end >= c2_start
                or insert_size > self.cfg.max_insert
            )

        def not_indirectly_mergeable(c1: lxc.ChainSequence, c2: lxc.ChainSequence) -> bool:
            ends = get_ends(c1, c2)
            if ends is None:
                # throw a warning?
                return True
            insert_size = ends[-1]
            items_c1_end = take_n_filtered(
                lambda x: x is not None, c1[self.assign_name], self.cfg.max_overlap
            )
            items_c2_start = take_n_filtered(
                lambda x: x is not None,
                c2[self.assign_name][::-1],
                self.cfg.max_overlap,
            )
            overlap = set(items_c1_end) & set(items_c2_start)

            return (
                len(c1) < self.ann_cfg.min_size
                or len(c2) < self.ann_cfg.min_size
                or insert_size > self.cfg.max_insert
                or len(overlap) > self.cfg.max_overlap
            )

        def populate_meta(
            merged_hit: lxc.ChainSequence, hits: abc.Sequence[lxc.ChainSequence]
        ) -> None:
            num_nodes_covered = sum(x is not None for x in merged_hit[self.assign_name])
            cov_hmm_name = f"{self.assign_name}_cov_hmm"
            cov_seq_name = f"{self.assign_name}_cov_seq"
            score_name = f"{self.assign_name}_score"
            bias_name = f"{self.assign_name}_bias"
            pval_name = f"{self.assign_name}_pvalue"
            score_sum = sum(h.meta[score_name] for h in hits)
            pval_max = max(h.meta[pval_name] for h in hits)
            meta_upd = {
                cov_hmm_name: num_nodes_covered / self.pyhmm.hmm.M,
                cov_seq_name: num_nodes_covered / len(merged_hit),
                score_name: score_sum,
                pval_name: pval_max,
                bias_name: None,
                "merged": True,
                "merge_kind": "non-overlapping",
            }
            merged_hit.meta.update(meta_upd)

        # First passage for directly mergeable hits
        hits = parent_chain.children.filter(lambda x: x.name == self.assign_name)
        splits = filter(lambda x: len(x) > 1, split_when(hits, not_directly_mergeable))
        for split in map(lxc.ChainList, splits):
            # logger.debug(f"Merging {split} for {parent_chain}")
            try:
                merged = join_non_overlapping_hits(parent_chain, split, self.assign_name)
                populate_meta(merged, split)
            except Exception as e:  # noqa: BLE001 - log and skip any failed merge
                logger.error(
                    f"Failed to merge non-overlapping hits hits in {split}. "
                    f"Unlinking them from their parent sequence. "
                    f"Inspect the exception below to troubleshoot."
                )
                logger.exception(e)
                unlink_from_parent(split)

        # Second passage for indirectly mergeable hits
        hits = parent_chain.children.filter(lambda x: x.name == self.assign_name)
        splits = filter(lambda x: len(x) > 1, split_when(hits, not_indirectly_mergeable))
        for split in map(lxc.ChainList, splits):
            try:
                join_overlapping_hits(parent_chain, split, self.assign_name, self.pyhmm)
            except Exception as e:  # noqa: BLE001 - log and skip any failed join
                logger.error(
                    f"Failed to join overlapping hits hits in {split}. "
                    f"Unlinking them from their parent sequence. "
                    f"Inspect the exception below to troubleshoot."
                )
                logger.exception(e)

    def post_join_filter(
        self, chains: abc.Sequence[lxc.ChainSequence]
    ) -> lxc.ChainList[lxc.ChainSequence]:
        """Keep only joined hits passing the strict thresholds from the top-level config.

        Thresholds are ``min_cov_hmm``, ``min_cov_seq``, ``min_score``, ``min_size`` (hit
        length) and ``max_pvalue``. Rejected hits are removed from chain children, and chains
        left without accepted hits are dropped.

        Parameters
        ----------
        chains
            Chains with hits named :attr:`assign_name`, each having ``{assign_name}_cov_hmm``,
            ``_cov_seq``, ``_score`` and ``_pvalue`` in its ``meta``.

        Returns
        -------
        chains
            Chains with at least one accepted hit.

        Raises
        ------
        KeyError
            If a hit lacks any of the required ``meta`` entries.
        """

        def get_meta(c: lxc.ChainSequence, postfix: str) -> float:
            key = f"{self.assign_name}_{postfix}"
            try:
                return float(c.meta[key])
            except KeyError:
                raise KeyError(f"No key {key} in {c}'s meta {c.meta}") from None

        def accept_hit(hit: lxc.ChainSequence) -> bool:
            values = (
                get_meta(hit, "cov_hmm"),
                get_meta(hit, "cov_seq"),
                get_meta(hit, "score"),
                len(hit),
                get_meta(hit, "pvalue"),
            )
            criteria = map(
                lambda k, v, o: self.cfg.get(k, None) is None or o(v, self.cfg[k]),
                keys,
                values,
                ops,
            )
            accepted = all(criteria)
            # criteria_fmt = ",".join(
            #     "{}={:.2f}".format(k, v) for k, v in zip(keys, values)
            # )
            # logger.debug(f"Criteria={criteria_fmt}. Accepted={accepted}.")
            return accepted

        def iter_accepted() -> abc.Iterator[lxc.ChainSequence]:
            for c in chains:
                accepted_hits = c.children[self.assign_name].filter(accept_hit)
                if accepted_hits:
                    c.children = lxc.ChainList(
                        x for x in c.children if x.name != self.assign_name or x in accepted_hits
                    )
                    yield c

        keys = ("min_cov_hmm", "min_cov_seq", "min_score", "min_size", "max_pvalue")
        ops = (op.ge, op.ge, op.ge, op.ge, op.lt)

        return lxc.ChainList(iter_accepted())


if __name__ == "__main__":
    raise RuntimeError
