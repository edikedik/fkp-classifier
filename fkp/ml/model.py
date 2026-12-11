"""Per-fold XGBoost model ensembles with prediction and shapiq-based explanation."""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import joblib
import numpy as np
import numpy.typing as npt
import polars as pl
import xgboost as xgb

if TYPE_CHECKING:
    import shapiq
    from tqdm import tqdm

_ROOT = Path(__file__).parent.parent
DEFAULT_MODELS_DIR = _ROOT / "resources" / "models"


def sanitize_feature_names(feature_names: list[str]) -> list[str]:
    """Sanitize feature names for LightGBM compatibility.

    LightGBM does not support special JSON characters in feature names. Each of
    ``[ ] { } : " , \\`` is replaced with an underscore.

    Parameters
    ----------
    feature_names
        Original feature names.

    Returns
    -------
    sanitized
        Feature names with special characters replaced, in the input order.
    """
    special_chars = ["[", "]", "{", "}", ":", '"', ",", "\\"]
    sanitized = []
    for name in feature_names:
        sanitized_name = name
        for char in special_chars:
            sanitized_name = sanitized_name.replace(char, "_")
        sanitized.append(sanitized_name)
    return sanitized


@dataclass
class ModelConfig:
    """Metadata for a model ensemble loaded from ``config.json``.

    Attributes
    ----------
    feature_type
        Feature set the ensemble was trained on.
    features
        Feature names the models consume, in column order.
    """

    feature_type: str  # e.g. "lxt" or "ankh3"
    features: list[str]  # Boruta-selected, sanitized feature names


def _load_model(path: Path) -> xgb.Booster | Any:
    """Load a single fold model, auto-detecting format by file extension (``.ubj`` or joblib)."""
    if path.suffix == ".ubj":
        booster = xgb.Booster()
        booster.load_model(str(path))
        return booster
    return joblib.load(path)


def _fold_predict_proba(model: xgb.Booster | Any, x: np.ndarray) -> np.ndarray:
    """Return positive-class probabilities for any supported model type.

    Parameters
    ----------
    model
        Native XGBoost booster or sklearn-compatible classifier.
    x
        Feature matrix, shape ``(n_samples, n_features)``.

    Returns
    -------
    probabilities
        Positive-class probabilities, shape ``(n_samples,)``.
    """
    if isinstance(model, xgb.Booster):
        return model.predict(xgb.DMatrix(x))
    return model.predict_proba(x)[:, 1]


def _build_shapiq_explainer(
    model: xgb.Booster | Any,
    background: np.ndarray,
    index: str,
    max_order: int,
) -> shapiq.Explainer:
    """Build a shapiq explainer suited to ``model``.

    XGBoost native Boosters and any non-tree estimator use
    ``TabularExplainer`` with a callable wrapper; sklearn-compatible tree
    models use the faster ``TreeExplainer``.

    Parameters
    ----------
    model
        Fold model to explain.
    background
        Reference data for marginal contributions, shape ``(n_rows, n_features)``.
    index
        shapiq interaction index (e.g. ``"SV"``, ``"k-SII"``).
    max_order
        Maximum interaction order.

    Returns
    -------
    explainer
        Explainer bound to ``model``.
    """
    import shapiq

    if isinstance(model, xgb.Booster):
        return shapiq.TabularExplainer(
            model=lambda X: model.predict(xgb.DMatrix(X)),
            data=background,
            index=index,
            max_order=max_order,
        )
    try:
        return shapiq.TreeExplainer(model=model, index=index, max_order=max_order)
    except (TypeError, ValueError, AttributeError):
        return shapiq.TabularExplainer(
            model=lambda X: model.predict_proba(X)[:, 1],
            data=background,
            index=index,
            max_order=max_order,
        )


def _explain_one(
    explainer: shapiq.Explainer, x: np.ndarray, budget: int
) -> shapiq.InteractionValues:
    """Call the correct ``explain`` signature depending on explainer type.

    ``TabularExplainer`` requires an explicit ``budget`` (coalition evaluation
    count for approximation); ``TreeExplainer`` is exact and takes none.

    Parameters
    ----------
    explainer
        Explainer built by :func:`_build_shapiq_explainer`.
    x
        Single instance, shape ``(n_features,)``.
    budget
        Coalition budget; ignored by ``TreeExplainer``.

    Returns
    -------
    interactions
        Interaction values for the instance.
    """
    import shapiq

    if isinstance(explainer, shapiq.TabularExplainer):
        return explainer.explain(x, budget=budget)
    return explainer.explain(x)


def _shapiq_interaction_rows(
    iv: shapiq.InteractionValues,
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """Unpack shapiq interaction values into ``(features_str, value)`` pairs.

    Works for any interaction order: order-1 entries produce a single feature
    name; order-k entries produce k ";"-joined feature names — matching the
    Attribution table schema expected by ``ModelEnsemble.explain``.

    Parameters
    ----------
    iv
        Interaction values of a single instance.
    feature_names
        Ordered feature names indexed by the interaction keys.

    Returns
    -------
    rows
        One ``(features_str, value)`` pair per non-empty coalition.
    """
    return [
        (";".join(feature_names[i] for i in key), float(iv.values[idx]))
        for key, idx in iv.interaction_lookup.items()
        if key  # skip empty coalition (baseline / E[f(X)])
    ]


def _iter_attribution_rows(
    explainers: list[shapiq.Explainer],
    model_indices: list[int],
    x: np.ndarray,
    feature_names: list[str],
    budget: int,
    pbar: tqdm | None = None,
) -> Iterator[dict[str, int | float | str]]:
    """Yield attribution row dicts for every (model, instance, interaction) triple.

    Parameters
    ----------
    explainers
        Pre-built shapiq explainer per fold model.
    model_indices
        Original fold indices corresponding to each explainer; written to
        the ``ModelIdx`` column so the values remain stable when only a
        subset of models is explained.
    x
        Feature matrix, shape ``(n_instances, n_features)``.
    feature_names
        Ordered feature names matching columns of ``x``.
    budget
        Coalition budget passed to ``TabularExplainer``.
    pbar
        Optional tqdm progress bar; updated once per (model, instance) pair.

    Yields
    ------
    row
        Mapping with keys ``ModelIdx``, ``InstanceIdx``, ``Features`` and ``Attribution``.
    """
    for model_idx, explainer in zip(model_indices, explainers, strict=True):
        for inst_idx in range(len(x)):
            iv = _explain_one(explainer, x[inst_idx], budget)
            yield from (
                {
                    "ModelIdx": model_idx,
                    "InstanceIdx": inst_idx,
                    "Features": feat_str,
                    "Attribution": val,
                }
                for feat_str, val in _shapiq_interaction_rows(iv, feature_names)
            )
            if pbar is not None:
                pbar.update()


class ModelEnsemble:
    """Named per-fold ensemble for a single feature type (e.g. lxt or ankh3).

    Each instance corresponds to one subdirectory under the models root and
    holds N fold models sharing a common feature configuration.

    Parameters
    ----------
    name
        Identifier inferred from the directory name.
    models
        Per-fold trained models.
    config
        Feature metadata describing which columns to select for inference.
    background
        Reference data for :meth:`explain`, shape ``(n_rows, n_features)``.
    """

    def __init__(
        self,
        name: str,
        models: list[xgb.Booster | Any],
        config: ModelConfig,
        background: np.ndarray | None = None,
    ) -> None:
        self.name = name
        self.models = models
        self.config = config
        self.background = background

    @classmethod
    def load(cls, model_dir: Path) -> Self:
        """Load an ensemble from a model directory.

        Parameters
        ----------
        model_dir
            Ensemble directory holding ``config.json`` (keys ``feature_type`` and
            ``features``) and one or more ``.joblib`` / ``.ubj`` fold model files,
            loaded in sorted filename order.

        Returns
        -------
        ensemble
            Ensemble named after ``model_dir``.

        Raises
        ------
        FileNotFoundError
            If ``config.json`` or model files are missing.

        Notes
        -----
        An optional ``background.npy`` (rows × features float array) is stored as
        ``background`` and used as the default reference distribution for
        :meth:`explain`.
        """
        config_path = model_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"config.json not found in {model_dir}")

        with config_path.open() as fh:
            raw = json.load(fh)
        config = ModelConfig(feature_type=raw["feature_type"], features=raw["features"])

        model_paths = sorted(p for p in model_dir.iterdir() if p.suffix in {".joblib", ".ubj"})
        if not model_paths:
            raise FileNotFoundError(f"No model files (.joblib or .ubj) found in {model_dir}")

        models = [_load_model(p) for p in model_paths]
        bg_path = model_dir / "background.npy"
        background = np.load(str(bg_path)) if bg_path.exists() else None
        return cls(model_dir.name, models, config, background)

    def _select_features(self, df: pl.DataFrame) -> np.ndarray:
        """Return the ``config.features`` columns of ``df`` as a float matrix.

        NaN values become 0, whereas nulls stay NaN (XGBoost "missing").

        Raises
        ------
        ValueError
            If any required feature column is absent from ``df``.
        """
        missing = [f for f in self.config.features if f not in df.columns]
        if missing:
            raise ValueError(
                f"[{self.name}] DataFrame is missing {len(missing)} required feature "
                f"column(s): {missing[:5]}{'...' if len(missing) > 5 else ''}"
            )
        # Nulls (e.g. PFPs at unaligned HMM nodes) must stay NaN, i.e. XGBoost "missing",
        # exactly as in training (benchmark_models.prepare_dataset); filling them with 0
        # shifts predictions.
        return df.select(pl.col(self.config.features).cast(pl.Float64)).fill_nan(0.0).to_numpy()

    def _resolve_background(
        self,
        background: pl.DataFrame | npt.NDArray[np.floating] | Literal["default"],
        fallback: np.ndarray,
    ) -> np.ndarray:
        """Resolve the ``background`` argument of :meth:`explain` to a feature matrix.

        Parameters
        ----------
        background
            ``"default"`` for the saved ``background.npy``, otherwise user-provided data.
        fallback
            Matrix used when ``"default"`` is requested but no saved background exists.

        Returns
        -------
        reference
            Reference matrix, shape ``(n_rows, n_features)``.
        """
        if isinstance(background, str):
            saved = self.background
            if saved is None:
                warnings.warn(
                    f"[{self.name}] No background.npy found; falling back to input data. "
                    "Supply a background dataset for reliable Shapley estimates.",
                    stacklevel=3,
                )
                return fallback
            return saved
        if isinstance(background, np.ndarray):
            return background
        return self._select_features(background)

    def predict_proba_folds(self, df: pl.DataFrame) -> np.ndarray:
        """Return per-fold positive-class probabilities without aggregation.

        Useful for assessing prediction uncertainty across CV folds.

        Parameters
        ----------
        df
            DataFrame containing at least the columns in ``config.features``.

        Returns
        -------
        probabilities
            Array of shape ``(n_folds, n_samples)``: one probability vector per fold.
        """
        x = self._select_features(df)
        return np.stack([_fold_predict_proba(m, x) for m in self.models], axis=0)

    def predict_proba(self, df: pl.DataFrame) -> np.ndarray:
        """Predict positive-class probabilities averaged over CV folds.

        Parameters
        ----------
        df
            DataFrame containing at least the columns in ``config.features``.
            Extra columns are ignored. NaN values are filled with 0; nulls are
            passed to the models as missing.

        Returns
        -------
        probabilities
            Array of shape ``(n_samples,)``: mean probability across folds.
        """
        return self.predict_proba_folds(df).mean(axis=0)

    def predict(self, df: pl.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict binary labels at the given probability threshold.

        Parameters
        ----------
        df
            DataFrame containing feature columns required by this ensemble.
        threshold
            Decision threshold for the positive class.

        Returns
        -------
        labels
            Boolean array of shape ``(n_samples,)``; ``True`` where the mean
            probability is at least ``threshold``.
        """
        return self.predict_proba(df) >= threshold

    def explain(
        self,
        df: pl.DataFrame,
        background: pl.DataFrame | npt.NDArray[np.floating] | Literal["default"] = "default",
        max_order: int = 1,
        index: str = "auto",
        budget: int = 512,
        model_ind: int | list[int] | None = None,
        nopbar: bool = False,
    ) -> tuple[pl.DataFrame, list[shapiq.Explainer]]:
        """Compute per-fold, per-instance Shapley interaction attributions via shapiq.

        Parameters
        ----------
        df
            Input DataFrame; must contain all columns in ``config.features``.
        background
            Reference dataset for marginal contribution estimates.
            ``"default"`` uses ``self.background`` loaded from ``background.npy``
            in the model directory, falling back to ``df`` with a warning when
            unavailable. A ``pl.DataFrame`` is projected to the required
            features; a NumPy array is used directly (must already be ordered
            to match ``config.features``).
        max_order
            Maximum interaction order. ``1`` gives standard Shapley values;
            higher values include pairwise and higher-order interaction terms.
        index
            shapiq interaction index. ``"auto"`` selects ``"SV"`` for
            ``max_order=1`` and ``"k-SII"`` otherwise. Explicit choices:
            ``"SV"``, ``"k-SII"``, ``"FSII"``, ``"STII"``.
        budget
            Number of model-evaluation coalitions used by ``TabularExplainer``
            (ignored by exact ``TreeExplainer``). Higher values improve
            approximation quality at the cost of runtime.
        model_ind
            Fold model(s) to explain. ``None`` explains all folds. A single
            ``int`` or a list of ints selects specific fold indices; the
            ``ModelIdx`` column in the output always reflects the original
            fold number.
        nopbar
            Suppress the progress bar over (fold × instance) pairs.

        Returns
        -------
        attributions
            Long-format table with columns ``ModelIdx``, ``InstanceIdx``,
            ``Features`` (";"-joined names for each interaction tuple — one name
            for order-1, k names for order-k) and ``Attribution`` (float).
        explainers
            Fitted shapiq explainers, one per selected fold model, for downstream
            shapiq plotting.
        """
        from tqdm import tqdm

        _index = ("SV" if max_order == 1 else "k-SII") if index == "auto" else index
        x = self._select_features(df)
        bg = self._resolve_background(background, x)

        indices = (
            list(range(len(self.models)))
            if model_ind is None
            else [model_ind] if isinstance(model_ind, int) else list(model_ind)
        )
        selected = [self.models[i] for i in indices]

        feature_names = self.config.features
        explainers = [_build_shapiq_explainer(m, bg, _index, max_order) for m in selected]

        with tqdm(
            total=len(selected) * len(x), desc=f"[{self.name}] explaining", disable=nopbar
        ) as pbar:
            rows = list(
                _iter_attribution_rows(explainers, indices, x, feature_names, budget, pbar)
            )

        result = pl.from_dicts(
            rows,
            schema_overrides={
                "ModelIdx": pl.Int32,
                "InstanceIdx": pl.Int32,
                "Attribution": pl.Float32,
            },
        )
        return result, explainers


def load_ensembles(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, ModelEnsemble]:
    """Load all valid model ensembles from subdirectories of ``models_dir``.

    Each subdirectory is expected to be a self-contained ensemble (a
    ``config.json`` plus per-fold model files). Subdirectories that fail to
    load emit a warning and are skipped.

    Parameters
    ----------
    models_dir
        Root directory containing one subdirectory per ensemble.

    Returns
    -------
    ensembles
        Mapping of ensemble name (folder name) to :class:`ModelEnsemble`.

    Raises
    ------
    FileNotFoundError
        If ``models_dir`` does not exist or contains no subdirectories.
    """
    if not models_dir.exists():
        raise FileNotFoundError(f"Models directory not found: {models_dir}")

    ensemble_dirs = sorted(d for d in models_dir.iterdir() if d.is_dir())
    if not ensemble_dirs:
        raise FileNotFoundError(f"No ensemble subdirectories found in {models_dir}")

    ensembles: dict[str, ModelEnsemble] = {}
    for d in ensemble_dirs:
        try:
            ensembles[d.name] = ModelEnsemble.load(d)
        except FileNotFoundError as exc:
            warnings.warn(f"Skipping {d.name}: {exc}", stacklevel=2)

    return ensembles


if __name__ == "__main__":
    raise RuntimeError
