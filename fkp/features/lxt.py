from __future__ import annotations

from collections import abc
from itertools import chain

import lXtractor.chain as lxc
import lXtractor.variables as lxv
import pandas as pd
from easydict import EasyDict
from lXtractor.variables.base import SequenceVariable


class lXFeatures:
    def __init__(self, cfg: EasyDict):
        self.cfg = cfg

        self.manager = lxv.Manager(verbose=self.cfg.pbar)
        self.calculator = lxv.GenericCalculator(num_proc=self.cfg.num_proc)

    def make_pfp_features(self, n_components) -> list[lxv.PFP]:
        fs = (
            (lxv.PFP(p, i) for i in range(1, n_components + 1))
            for p in range(1, self.cfg.num_nodes + 1)
        )
        return list(chain.from_iterable(fs))

    def calculate(
        self,
        chains: abc.Sequence[lxc.ChainSequence],
        vs: abc.Sequence[SequenceVariable],
    ) -> pd.DataFrame:
        result = self.manager.calculate(chains, vs, self.calculator, map_name=self.cfg.map_name)
        return self.manager.aggregate_from_it(result, num_vs=len(vs))

    def extract_features(
        self, chains: abc.Sequence[lxc.ChainSequence], n_components: int = 3
    ) -> pd.DataFrame:
        if not (1 <= n_components <= 5):
            raise ValueError("n_components must be between 1 and 5")
        vs = self.make_pfp_features(n_components)
        return self.calculate(chains, vs)


if __name__ == "__main__":
    raise RuntimeError
