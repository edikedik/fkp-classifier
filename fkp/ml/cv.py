"""Group-aware stratified K-fold cross-validation splitter."""

from __future__ import annotations

from collections import Counter, abc, defaultdict

import numpy as np
import numpy.typing as npt
from loguru import logger
from sklearn.utils import check_random_state


class StratifiedGroupKFold:
    """Stratified K-Fold cross-validator with grouping.

    Provides train/test indices while ensuring:

    1. Groups are never split between train and test sets.
    2. Class proportions are preserved in each fold (stratification).

    Parameters
    ----------
    n_splits
        Number of folds.
    shuffle
        Shuffle groups within each class before assigning them to folds.
    random_state
        Seed controlling reproducibility when ``shuffle=True``.
    """

    def __init__(
        self, n_splits: int = 5, shuffle: bool = False, random_state: int | None = None
    ) -> None:
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self, X: npt.ArrayLike, y: npt.ArrayLike, groups: npt.ArrayLike
    ) -> abc.Iterator[tuple[np.ndarray, np.ndarray]]:
        """Generate train/test indices for each fold.

        Each group is assigned to a single fold according to its dominant class,
        so samples sharing a group never end up on both sides of a split.

        Parameters
        ----------
        X
            Training data; unused, kept for sklearn compatibility.
        y
            Class labels, shape ``(n_samples,)``.
        groups
            Group labels, shape ``(n_samples,)``. Samples with the same label are
            kept together.

        Yields
        ------
        train_indices
            Indices of the training samples.
        test_indices
            Indices of the test samples.

        Raises
        ------
        ValueError
            If ``n_splits`` exceeds the number of unique groups.
        """
        # Ensure numpy arrays
        y = np.asarray(y)
        groups = np.asarray(groups)

        # Check that we have enough groups
        unique_groups = np.unique(groups)
        logger.debug(f"Number of unique groups: {len(unique_groups)}, n_splits: {self.n_splits}")
        if self.n_splits > len(unique_groups):
            raise ValueError(f"n_splits={self.n_splits} > number of groups={len(unique_groups)}")

        # Initialize random state
        rng = check_random_state(self.random_state)

        # Map groups to their sample indices
        group_indices = defaultdict(list)
        for idx, group in enumerate(groups):
            group_indices[group].append(idx)

        total_indices = sum(len(indices) for indices in group_indices.values())
        avg_group_size = total_indices / len(group_indices)
        logger.debug(
            f"Total samples: {len(y)}, Group sizes distribution: "
            f"min={min(len(indices) for indices in group_indices.values())}, "
            f"max={max(len(indices) for indices in group_indices.values())}, "
            f"avg={avg_group_size:.2f}"
        )

        # Get groups by class to enable stratification
        groups_by_class = defaultdict(list)
        for group in unique_groups:
            indices = group_indices[group]
            # Determine the dominant class in this group
            group_class_counts = Counter(y[indices])
            dominant_class = max(group_class_counts.items(), key=lambda x: x[1])[0]
            groups_by_class[dominant_class].append(group)

        # Log class distribution
        class_counts = Counter(y)
        group_counts = {k: len(v) for k, v in groups_by_class.items()}
        logger.debug(f"Class distribution: {dict(class_counts)}")
        logger.debug(f"Groups by class: {group_counts}")

        # Shuffle groups within each class if requested
        if self.shuffle:
            for cls in groups_by_class:
                rng.shuffle(groups_by_class[cls])

        # Initialize fold assignments
        fold_indices = [[] for _ in range(self.n_splits)]
        fold_sizes = [0] * self.n_splits
        fold_group_counts = [0] * self.n_splits

        # Distribute groups to folds using round-robin
        # assignment to maintain stratification
        for groups_list in groups_by_class.values():
            for i, group in enumerate(groups_list):
                # Assign to the fold with the fewest samples
                fold_idx = i % self.n_splits
                fold_indices[fold_idx].extend(group_indices[group])
                fold_sizes[fold_idx] += len(group_indices[group])
                fold_group_counts[fold_idx] += 1

        logger.debug(f"Fold sizes after assignment: {fold_sizes}")
        logger.debug(f"Groups per fold: {fold_group_counts}")
        logger.debug(f"Total indices assigned: {sum(fold_sizes)}")

        # Verify all samples are assigned
        total_assigned = sum(len(indices) for indices in fold_indices)
        if total_assigned != len(y):
            logger.warning(
                f"Not all samples assigned to folds: " f"{total_assigned} assigned, {len(y)} total"
            )

        # Generate train/test indices for each fold
        all_indices = np.arange(len(y))
        for test_fold_idx in range(self.n_splits):
            test_indices = np.array(fold_indices[test_fold_idx])
            train_indices = np.setdiff1d(all_indices, test_indices)

            logger.debug(
                f"Fold {test_fold_idx}: "
                f"Train size: {len(train_indices)}, "
                f"Test size: {len(test_indices)}"
            )

            # Ensure we don't have empty sets
            if len(train_indices) == 0 or len(test_indices) == 0:
                logger.warning(
                    f"Empty set in fold {test_fold_idx}: "
                    f"Train={len(train_indices)}, Test={len(test_indices)}"
                )

            yield train_indices, test_indices

    def get_n_splits(
        self,
        X: npt.ArrayLike | None = None,
        y: npt.ArrayLike | None = None,
        groups: npt.ArrayLike | None = None,
    ) -> int:
        """Return the number of splitting iterations (arguments are sklearn-compat only)."""
        return self.n_splits
