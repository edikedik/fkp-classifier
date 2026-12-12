"""PK domain discovery with the PSKD HMM, including merging of fragmentary hits."""

from __future__ import annotations

import operator as op
import typing as t
from collections import abc
from itertools import combinations, pairwise
from pathlib import Path

import lXtractor.chain as lxc
import lXtractor.ext.hmm as lxh
import numpy as np
from loguru import logger
from lXtractor.ext import PyHMMer
from lXtractor.util import read_fasta
from more_itertools import mark_ends, one
from tqdm import tqdm

from fkp.config import EasyDict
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


def normalize_coverage(hit: lxc.ChainSequence, map_name: str) -> None:
    """Convert the coverage values ``lXtractor`` stores as strings in a hit's meta to floats.

    Parameters
    ----------
    hit
        Hit produced by :meth:`PyHMMer.annotate`.
    map_name
        Name of the HMM numbering, the prefix of the meta keys.
    """
    for key in (f"{map_name}_cov_hmm", f"{map_name}_cov_seq"):
        if key in hit.meta:
            hit.meta[key] = float(hit.meta[key])


class HitEnds(t.NamedTuple):
    """First and last numbered residues of a hit.

    Attributes
    ----------
    first_node, last_node
        HMM nodes of the first and the last numbered residue.
    first_pos, last_pos
        1-based parent positions of these residues.
    """

    first_node: int
    last_node: int
    first_pos: int
    last_pos: int


def get_hit_ends(hit: lxc.ChainSequence, map_name: str) -> HitEnds | None:
    """Get the first and the last numbered residues of a hit.

    Parameters
    ----------
    hit
        Hit with its numbering under ``map_name``.
    map_name
        Name of the HMM numbering.

    Returns
    -------
    ends
        Numbered ends of the hit, or ``None`` if no residue is numbered.
    """
    try:
        nodes = hit[map_name]
    except KeyError:
        return None
    numbered = [
        (pos, node)
        for pos, node in zip(range(hit.start, hit.end + 1), nodes, strict=True)
        if node is not None
    ]
    if not numbered:
        return None
    (first_pos, first_node), (last_pos, last_node) = numbered[0], numbered[-1]
    return HitEnds(first_node, last_node, first_pos, last_pos)


def set_merge_meta(
    child: lxc.ChainSequence,
    hits: abc.Sequence[lxc.ChainSequence],
    map_name: str,
    num_hmm_nodes: int,
    kind: str,
    score: float,
    pvalue: float,
    bias: float,
) -> None:
    """Describe a hit merged from two fragments with the same meta fields as an unmerged hit.

    Coverages are computed identically for all merged hits: ``cov_hmm`` is the fraction of
    HMM nodes numbered in ``child``, ``cov_seq`` the fraction of ``child`` residues that
    are numbered, so inserts between fragments count as uncovered. For an unmerged hit this
    equals the values reported by the HMM search.

    ``merge_split_node`` is the last HMM node of the N-side fragment and ``merge_node_gap``
    the number of HMM nodes missing between the fragments (negative if they share nodes).
    A gap reveals deletion-type merges that have no residues between the fragments.

    Parameters
    ----------
    child
        Merged hit with its numbering under ``map_name``.
    hits
        The two fragments the hit was merged from, sorted by start.
    map_name
        Name of the HMM numbering, the prefix of the meta keys.
    num_hmm_nodes
        Number of nodes in the HMM.
    kind
        Merging route: ``"joint"`` (re-scored concatenation) or ``"direct"`` (fragments
        with non-overlapping numbering, joined without re-scoring).
    score, pvalue, bias
        Statistics to store under ``{map_name}_score`` and so on.
    """
    first, second = hits
    first_ends = get_hit_ends(first, map_name)
    second_ends = get_hit_ends(second, map_name)
    num_numbered = sum(x is not None for x in child[map_name])
    child.meta.update(
        {
            f"{map_name}_score": score,
            f"{map_name}_pvalue": pvalue,
            f"{map_name}_bias": bias,
            f"{map_name}_cov_hmm": num_numbered / num_hmm_nodes,
            f"{map_name}_cov_seq": num_numbered / len(child),
            "merged": True,
            "merge_kind": kind,
            "merge_n_fragments": len(hits),
        }
    )
    if first_ends is not None and second_ends is not None:
        child.meta.update(
            {
                "merge_insert_len": max(0, second_ends.first_pos - first_ends.last_pos - 1),
                "merge_split_node": first_ends.last_node,
                "merge_node_gap": second_ends.first_node - first_ends.last_node - 1,
            }
        )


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
    min_fragment_cov: float = 0.5,
    fillers: abc.Sequence[tuple[int, int]] = (),
) -> lxc.ChainSequence | None:
    """Join hits that overlap in their ``map_name`` numbering.

    In contrast to :func:`join_non_overlapping_hits`, the numberings cannot be merged
    directly. Instead, hit sequences are concatenated (dropping inserts between them) and
    annotated anew to infer a non-overlapping HMM numbering. Since the concatenation is
    built from parent slices, the parent position of each of its residues is known, so the
    new numbering is transferred onto the parent without any alignment.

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
        building the concatenated sequence. Clipped to the parent's boundaries.
    min_fragment_cov
        Minimum fraction of each original hit's residues that the re-annotated hit must
        contain. Guards against a merge that silently drops a fragment.
    fillers
        ``(start, end)`` 1-based parent ranges lying between the hits, e.g. weak hits within
        an insert. They are concatenated with the hits so that the re-annotation can number
        them, but are not required to be covered and remain in ``parent.children``.

    Returns
    -------
    joined
        New child inserted in ``parent.children`` in place of the original hits, or ``None`` if
        re-annotation yields no hit or more than one, or if the re-annotated hit leaves out
        too much of any original hit. Then ``parent`` is left untouched.

    Raises
    ------
    RuntimeError
        If the residues of the re-annotated hit differ from those at the parent positions it
        was mapped to (an internal consistency check).
    """
    parent_seq = parent.seq1

    # Parent position (1-based, in parent numbering) of each residue in the concatenated
    # sequence. Slices are trimmed so that no position repeats if ranges touch each other.
    ranges = sorted([*((h.start, h.end) for h in hits), *fillers])
    positions: list[int] = []
    for is_first, is_last, (start, end) in mark_ends(ranges):
        start = max(parent.start, start - boundary_offset) if is_first else start
        end = min(parent.end, end + boundary_offset) if is_last else end
        if positions:
            start = max(start, positions[-1] + 1)
        positions.extend(range(start, end + 1))

    merged_seq = "".join(parent_seq[p - parent.start] for p in positions)
    merged_cs = lxc.ChainSequence.from_string(merged_seq)
    found = list(pyhmm.annotate([merged_cs], new_map_name=map_name, keep=False))
    if len(found) != 1:
        return None
    (hit,) = found

    # Hit coordinates are 1-based and inclusive within the concatenated sequence
    hit_positions = positions[hit.start - 1 : hit.end]
    if "".join(parent_seq[p - parent.start] for p in hit_positions) != "".join(hit.seq1):
        raise RuntimeError(f"Position map of {hit} does not match the sequence of {parent}")
    start, end = hit_positions[0], hit_positions[-1]

    # The re-annotated hit is contiguous in the concatenated sequence, so it may cut through
    # a fragment or skip one entirely. Replacing the fragments would then lose residues.
    covered = set(hit_positions)
    for h in hits:
        if sum(p in covered for p in range(h.start, h.end + 1)) < min_fragment_cov * len(h):
            return None

    # Infer category
    cats = hits[0].categories
    cat = cats[0] if cats else None

    # Create a new merged hit child subsequence, spanning the inserts between fragments.
    # Residues outside of the re-annotated hit (i.e., inserts) have no HMM numbering.
    new_child = parent.spawn_child(start, end, map_name, cat, keep=False)
    node_at = dict(zip(hit_positions, hit[map_name], strict=True))
    new_child[map_name] = [node_at.get(p) for p in range(start, end + 1)]
    set_merge_meta(
        new_child,
        hits,
        map_name,
        pyhmm.hmm.M,
        "joint",
        score=hit.meta[f"{map_name}_score"],
        pvalue=hit.meta[f"{map_name}_pvalue"],
        bias=hit.meta[f"{map_name}_bias"],
    )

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
    coordinates. Each carries ``{name}_score``, ``_pvalue``, ``_bias``, ``_cov_hmm`` and
    ``_cov_seq`` as floats in its ``meta``. Hits merged from fragments additionally hold
    ``merged``, ``merge_kind`` (``"direct"`` or ``"joint"``), ``merge_n_fragments``,
    ``merge_insert_len`` (residues between the fragments), ``merge_split_node`` and
    ``merge_node_gap`` (HMM nodes missing between the fragments; negative if they share
    nodes). Their score and bias are fragment sums for the direct route, and those of a
    joint alignment for the joint one. Hits with a refused merge carry ``merge_refused``
    (``"ambiguous"``, ``"veto"`` or ``"rescoring"``).

    Parameters
    ----------
    cfg
        Discovery config. Initial-hit thresholds (``min_score``, ``min_cov_hmm``,
        ``min_cov_seq``, ``min_size``) are read from its ``annotation`` block if present,
        otherwise from the top level. ``max_insert``, ``max_overlap``, ``min_split_node``,
        ``rescore_min_insert`` and ``weak_min_score`` control hit merging.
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
        for hit in hits:
            normalize_coverage(hit, self.assign_name)
            if strip_hmm_ord:
                hit.name = hit.name.split("_")[0]
            yield hit

    def join_hits(
        self,
        parent_chain: lxc.ChainSequence,
    ) -> None:
        """Join fragmentary hits caused by large inserts, modifying the chain in place.

        Two hits are compatible if the N-side hit is at least ``min_size`` residues long and
        ends at HMM node ``min_split_node`` or later, the insert between them is at most
        ``max_insert`` residues and they share at most ``max_overlap`` HMM nodes. Only
        adjacent hits that are each other's sole compatible partner, and have no other hit
        within ``max_insert`` residues, are merged. Hits with a compatible partner that fails
        these conditions are refused as ``"ambiguous"``, which covers chimeras with a second
        domain's lobe and fragments of three or more pieces.

        Accepted pairs are merged as follows:

            #. Pairs with an insert of at least ``rescore_min_insert`` residues are re-scored
               without the insert. Weak PSKD hits (score of at least ``weak_min_score``) within
               the insert are used as fillers, unless one shares more than ``max_overlap`` nodes
               with a partner, which refuses the merge as ``"veto"``.
            #. Pairs with a shorter insert and non-overlapping HMM numbering are deletion-type
               merges. They are joined directly with the summed score, and the missing nodes are
               stored as ``merge_node_gap``. Re-scoring is skipped, as it cannot change the split.
            #. Other pairs with a shorter insert are re-scored without fillers.

        A failed re-scoring refuses the merge as ``"rescoring"``. Refused hits are left in
        place as separate hits, with the reason stored in their ``merge_refused`` meta.

        Parameters
        ----------
        parent_chain
            Chain whose hits (children named :attr:`assign_name`) should be joined.
        """

        name = self.assign_name
        hits = sorted(
            parent_chain.children.filter(lambda x: x.name == name), key=op.attrgetter("start")
        )
        ends = [get_hit_ends(h, name) for h in hits]

        def compatible(i: int, j: int) -> bool:
            # Hits are sorted by start, so ``i`` is the N-side fragment
            e_i, e_j = ends[i], ends[j]
            if e_i is None or e_j is None:
                return False
            return (
                len(hits[i]) >= self.ann_cfg.min_size
                and len(hits[j]) >= self.ann_cfg.min_size
                and e_i.last_node >= self.cfg.min_split_node
                and e_j.first_pos - e_i.last_pos - 1 <= self.cfg.max_insert
                and e_i.last_node - e_j.first_node + 1 <= self.cfg.max_overlap
            )

        def refuse(*refused: lxc.ChainSequence, reason: str) -> None:
            for h in refused:
                h.meta["merge_refused"] = reason

        def find_fillers(i: int, j: int) -> list[tuple[int, int]] | None:
            # Weak hits within the insert fill the numbering. A weak hit that shares too many
            # HMM nodes with a partner means the insert may hold a copy of it: refuse the merge.
            e_i, e_j = ends[i], ends[j]
            if e_i is None or e_j is None:
                raise ValueError(f"Hits {hits[i]} and {hits[j]} lack numbered residues.")
            ins_start, ins_end = e_i.last_pos + 1, e_j.first_pos - 1
            insert = parent_chain.seq1[
                ins_start - parent_chain.start : ins_end - parent_chain.start + 1
            ]
            weak_hits = self.pyhmm.annotate(
                [lxc.ChainSequence.from_string(insert)],
                new_map_name=name,
                min_score=self.cfg.weak_min_score,
                keep=False,
            )
            nodes_i = {n for n in hits[i][name] if n is not None}
            nodes_j = {n for n in hits[j][name] if n is not None}
            fillers: list[tuple[int, int]] = []
            for w in weak_hits:
                w_nodes = {n for n in w[name] if n is not None}
                if max(len(w_nodes & nodes_i), len(w_nodes & nodes_j)) > self.cfg.max_overlap:
                    return None
                fillers.append((ins_start + w.start - 1, ins_start + w.end - 1))
            return fillers

        def populate_meta(
            merged_hit: lxc.ChainSequence, pair: abc.Sequence[lxc.ChainSequence]
        ) -> None:
            # Fragments were scored independently: sum scores and biases, and take the
            # worst p-value (a bound, not the p-value of a joint alignment)
            set_merge_meta(
                merged_hit,
                pair,
                name,
                self.pyhmm.hmm.M,
                "direct",
                score=sum(h.meta[f"{name}_score"] for h in pair),
                pvalue=max(h.meta[f"{name}_pvalue"] for h in pair),
                bias=sum(h.meta[f"{name}_bias"] for h in pair),
            )

        partners: dict[int, list[int]] = {i: [] for i in range(len(hits))}
        for i, j in combinations(range(len(hits)), 2):
            if compatible(i, j):
                partners[i].append(j)
                partners[j].append(i)

        # Neighbours regardless of HMM numbering: a hit overlapping another one in the
        # numbering still competes for the insert, e.g. a second N-lobe next to the first
        near: dict[int, set[int]] = {i: set() for i in range(len(hits))}
        for i, j in pairwise(range(len(hits))):
            if hits[j].start - hits[i].end - 1 <= self.cfg.max_insert:
                near[i].add(j)
                near[j].add(i)

        pairs = [
            (i, j)
            for i, j in pairwise(range(len(hits)))
            if partners[i] == [j] and partners[j] == [i] and near[i] == {j} and near[j] == {i}
        ]
        paired = {i for pair in pairs for i in pair}
        for i, partner_idx in partners.items():
            if partner_idx and i not in paired:
                refuse(hits[i], reason="ambiguous")

        for i, j in pairs:
            a, b = hits[i], hits[j]
            e_a, e_b = ends[i], ends[j]
            if e_a is None or e_b is None:
                continue
            try:
                insert_len = e_b.first_pos - e_a.last_pos - 1
                if insert_len < self.cfg.rescore_min_insert and e_a.last_node < e_b.first_node:
                    # Deletion-type: nothing to cut out, so re-scoring would split it again
                    merged = join_non_overlapping_hits(parent_chain, [a, b], name)
                    populate_meta(merged, [a, b])
                    continue
                fillers: list[tuple[int, int]] = []
                if insert_len >= self.cfg.rescore_min_insert:
                    found = find_fillers(i, j)
                    if found is None:
                        refuse(a, b, reason="veto")
                        continue
                    fillers = found
                merged = join_overlapping_hits(
                    parent_chain, [a, b], name, self.pyhmm, fillers=fillers
                )
                if merged is None:
                    refuse(a, b, reason="rescoring")
            except Exception as e:  # noqa: BLE001 - log and skip any failed join
                logger.error(
                    f"Failed to join hits {a} and {b}. "
                    f"Keeping them as separate hits. "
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
