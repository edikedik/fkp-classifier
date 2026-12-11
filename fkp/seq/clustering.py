from __future__ import annotations

from collections import abc
from pathlib import Path
from tempfile import TemporaryDirectory

import lXtractor.chain as lxc
from lXtractor.util import run_sp, write_fasta
from more_itertools import split_at


def parse_cdhit(clstr_file: Path) -> list[list[str]]:
    """
    Parse cd-hit cluster file into a (list of lists of) clusters with seq ids.
    """
    with clstr_file.open() as f:
        return [
            [line.split(">")[1].split("...")[0] for line in cluster]
            for cluster in filter(bool, split_at(f, lambda x: x.startswith(">")))
        ]


def cluster_cdhit(
    chains: abc.Sequence[lxc.ChainSequence | tuple[str, str]],
    ts: float,
    cdhit_exec: str | Path = "cd-hit",
    store: bool = True,
    threads: int = 0,
) -> list[int]:
    """
    Run cd-hit with params ``-g 1 -T 0 -M 0 -d 0``. The "word length" parameter
    is determined based on the given `ts`.

    :param chains: A sequence of chain sequences. Each must have unique ID.
    :param ts: Threshold value (`c` parameter).
    :param cdhit_exec: Path or name of the executable.
    :param store: Store clusters in sequence metadata.
    :param threads: Number of threads. ``0`` means using all available cores.
    :return: A list of sequence cluster IDs.
    """

    def get_word_length():
        """
        -n 5 for thresholds 0.7 ~ 1.0
        -n 4 for thresholds 0.6 ~ 0.7
        -n 3 for thresholds 0.5 ~ 0.6
        -n 2 for thresholds 0.4 ~ 0.5
        """
        if ts > 0.7:
            return 5
        if ts > 0.6:
            return 4
        if ts > 0.5:
            return 3
        return 2

    seq_tuples = ((s.id, s.seq1) if isinstance(s, lxc.ChainSequence) else s for s in chains)

    # cd-hit also writes `{out}.clstr` next to its output; the directory removes both.
    with TemporaryDirectory() as tmp_dir:
        in_path, out_path = Path(tmp_dir, "in.fasta"), Path(tmp_dir, "out")
        write_fasta(seq_tuples, in_path)
        cmd = (
            f"{cdhit_exec} -i {in_path} -o {out_path} "
            f"-c {round(ts, 2)} -g 1 -T {threads} -M 0 -d 0 -n {get_word_length()}"
        )
        run_sp(cmd)
        clusters = parse_cdhit(Path(f"{out_path}.clstr"))
    id2clstr = {}
    for i, c in enumerate(clusters, start=1):
        for seq_id in c:
            id2clstr[seq_id] = i
    cluster_ids = [id2clstr[s.id if isinstance(s, lxc.ChainSequence) else s[0]] for s in chains]
    if store:
        for clstr, seq in zip(cluster_ids, chains, strict=True):
            if isinstance(seq, lxc.ChainSequence):
                seq.meta[f"C_{int(ts * 100)}"] = clstr
    return cluster_ids


if __name__ == "__main__":
    raise RuntimeError
