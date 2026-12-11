"""Protein-Fingerprint (PFP) feature extraction via lXtractor HMM-node variables."""

from __future__ import annotations

from collections import abc
from itertools import chain

import lXtractor.chain as lxc
import lXtractor.variables as lxv
import pandas as pd
from easydict import EasyDict
from lXtractor.variables.base import SequenceVariable


class lXFeatures:
    """Compute PFP features for domain chains with lXtractor.

    Parameters
    ----------
    cfg
        Feature configuration (see ``ConfigLoader.lxt_features``). Uses ``pbar``,
        ``num_proc``, ``num_nodes`` and ``map_name``.

    Attributes
    ----------
    manager
        lXtractor variable manager.
    calculator
        Parallel variable calculator.
    """

    def __init__(self, cfg: EasyDict) -> None:
        self.cfg = cfg

        self.manager = lxv.Manager(verbose=self.cfg.pbar)
        self.calculator = lxv.GenericCalculator(num_proc=self.cfg.num_proc)

    def make_pfp_features(self, n_components: int) -> list[lxv.PFP]:
        """Build PFP variables for every HMM node and principal component.

        Parameters
        ----------
        n_components
            Number of PFP components per HMM node.

        Returns
        -------
        variables
            ``cfg.num_nodes * n_components`` variables, ordered by node, then component.
        """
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
        """Calculate variables for chains and aggregate them into a table.

        Parameters
        ----------
        chains
            Domain chains to featurize.
        vs
            Variables to calculate.

        Returns
        -------
        features
            Table of variable values per chain.
        """
        result = self.manager.calculate(chains, vs, self.calculator, map_name=self.cfg.map_name)
        return self.manager.aggregate_from_it(result, num_vs=len(vs))

    def extract_features(
        self, chains: abc.Sequence[lxc.ChainSequence], n_components: int = 3
    ) -> pd.DataFrame:
        """Extract PFP features for domain chains.

        Parameters
        ----------
        chains
            Domain chains to featurize.
        n_components
            Number of PFP components per HMM node; must be in ``[1, 5]``.

        Returns
        -------
        features
            Table of PFP features per chain.

        Raises
        ------
        ValueError
            If ``n_components`` is outside ``[1, 5]``.
        """
        if not (1 <= n_components <= 5):
            raise ValueError("n_components must be between 1 and 5")
        vs = self.make_pfp_features(n_components)
        return self.calculate(chains, vs)


if __name__ == "__main__":
    raise RuntimeError
