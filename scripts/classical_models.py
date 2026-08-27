"""Single source of truth for classical model definitions and tuning grids."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
except ImportError:  # Delayed, explicit candidate failure when XGBoost is requested.
    XGBClassifier = None


class IdentityReducer(BaseEstimator, TransformerMixin):
    """No-op reducer for feature sets already below the reduction grid.

    Used by the trivial-feature control (13 features), where PCA/UMAP to
    50+ dimensions is impossible and unnecessary.
    """

    def fit(self, X: Any, y: Any = None) -> "IdentityReducer":
        self.n_features_in_ = int(np.asarray(X).shape[1])
        return self

    def transform(self, X: Any) -> np.ndarray:
        X = np.asarray(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"IdentityReducer saw {X.shape[1]} features, "
                f"expected {self.n_features_in_}"
            )
        return X


class BalancedSampleWeightMixin:
    """Fit estimators that support sample_weight with balanced weights."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None, **kwargs: Any) -> Any:
        weights = compute_sample_weight("balanced", y)
        if sample_weight is not None:
            weights = weights * np.asarray(sample_weight)
        return super().fit(X, y, sample_weight=weights, **kwargs)


class BalancedGradientBoosting(
    BalancedSampleWeightMixin, GradientBoostingClassifier
):
    pass


class BalancedAdaBoost(BalancedSampleWeightMixin, AdaBoostClassifier):
    pass


class BalancedGaussianNB(BalancedSampleWeightMixin, GaussianNB):
    pass


class BalancedResamplingClassifier(BaseEstimator, ClassifierMixin):
    """Deterministically oversample the minority class before fitting.

    This supplies explicit class balancing for estimators such as KNN and MLP
    that do not consistently support class weights across sklearn versions.
    """

    def __init__(self, estimator: BaseEstimator, random_state: int = 42):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "BalancedResamplingClassifier":
        X_array = np.asarray(X)
        y_array = np.asarray(y)
        classes, counts = np.unique(y_array, return_counts=True)
        if len(classes) != 2:
            raise ValueError("BalancedResamplingClassifier requires two classes")
        target = int(counts.max())
        rng = np.random.default_rng(self.random_state)
        selected: list[np.ndarray] = []
        for label, count in zip(classes, counts):
            indices = np.flatnonzero(y_array == label)
            if count < target:
                extra = rng.choice(indices, size=target - int(count), replace=True)
                indices = np.concatenate([indices, extra])
            selected.append(indices)
        all_indices = np.concatenate(selected)
        all_indices = all_indices[rng.permutation(len(all_indices))]
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_array[all_indices], y_array[all_indices])
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict(self, X: Any) -> Any:
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> Any:
        return self.estimator_.predict_proba(X)

    def decision_function(self, X: Any) -> Any:
        return self.estimator_.decision_function(X)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    factory: Callable[[int], BaseEstimator]
    param_grid: dict[str, list[Any]]


def _xgboost(seed: int) -> BaseEstimator:
    if XGBClassifier is None:
        raise ImportError("xgboost is not installed")
    return XGBClassifier(
        eval_metric="logloss",
        random_state=seed,
        n_jobs=1,
        tree_method="hist",
    )


def _calibrated(estimator: BaseEstimator) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(estimator=estimator, cv=3, method="sigmoid")


def model_specs() -> tuple[ModelSpec, ...]:
    return (
        ModelSpec(
            "LogisticRegression",
            lambda seed: LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=seed
            ),
            {
                "C": [0.01, 0.1, 1.0, 10.0],
                "penalty": ["l1", "l2"],
                "solver": ["saga"],
            },
        ),
        ModelSpec(
            "RandomForest",
            lambda seed: RandomForestClassifier(
                class_weight="balanced", random_state=seed, n_jobs=1
            ),
            {
                "n_estimators": [100, 200],
                "max_depth": [5, 10, None],
                "min_samples_leaf": [1, 5],
            },
        ),
        ModelSpec(
            "XGBoost",
            _xgboost,
            {
                "learning_rate": [0.01, 0.1],
                "n_estimators": [100, 200],
                "max_depth": [3, 6],
            },
        ),
        ModelSpec(
            "SVC_RBF",
            lambda seed: SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=seed,
            ),
            {"C": [0.1, 1.0, 10.0], "gamma": ["scale", "auto"]},
        ),
        ModelSpec(
            "MLP",
            lambda seed: BalancedResamplingClassifier(
                MLPClassifier(
                    max_iter=1000,
                    early_stopping=True,
                    random_state=seed,
                ),
                random_state=seed,
            ),
            {
                "estimator__hidden_layer_sizes": [(64,), (128,), (64, 32)],
                "estimator__alpha": [0.001, 0.01],
            },
        ),
        ModelSpec(
            "KNN",
            lambda seed: BalancedResamplingClassifier(
                KNeighborsClassifier(), random_state=seed
            ),
            {
                "estimator__n_neighbors": [3, 5, 11, 21],
                "estimator__weights": ["uniform", "distance"],
            },
        ),
        ModelSpec(
            "LDA",
            lambda seed: LinearDiscriminantAnalysis(
                solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]
            ),
            {},
        ),
        ModelSpec(
            "LinearSVC",
            lambda seed: _calibrated(
                LinearSVC(
                    class_weight="balanced", max_iter=5000, random_state=seed
                )
            ),
            {"estimator__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        ModelSpec(
            "Ridge",
            lambda seed: _calibrated(
                RidgeClassifier(class_weight="balanced")
            ),
            {"estimator__alpha": [0.1, 1.0, 10.0, 100.0]},
        ),
        ModelSpec(
            "SGD",
            lambda seed: _calibrated(
                SGDClassifier(
                    loss="modified_huber",
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=seed,
                )
            ),
            {
                "estimator__alpha": [1e-4, 1e-3, 1e-2],
                "estimator__penalty": ["l2", "l1", "elasticnet"],
            },
        ),
        ModelSpec(
            "GradientBoosting",
            lambda seed: BalancedGradientBoosting(random_state=seed),
            {
                "n_estimators": [100, 200],
                "learning_rate": [0.01, 0.1],
                "max_depth": [3, 5],
            },
        ),
        ModelSpec(
            "AdaBoost",
            lambda seed: BalancedAdaBoost(random_state=seed),
            {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.1, 0.5, 1.0],
            },
        ),
        ModelSpec(
            "GaussianNB",
            lambda seed: BalancedGaussianNB(),
            {"var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
        ),
        ModelSpec(
            "ExtraTrees",
            lambda seed: ExtraTreesClassifier(
                class_weight="balanced", random_state=seed, n_jobs=1
            ),
            {
                "n_estimators": [100, 200],
                "max_depth": [5, 10, None],
            },
        ),
        ModelSpec(
            "DecisionTree",
            lambda seed: DecisionTreeClassifier(
                class_weight="balanced", random_state=seed
            ),
            {
                "max_depth": [3, 5, 10, None],
                "min_samples_leaf": [1, 5, 10],
            },
        ),
    )


def selected_model_specs(names: list[str] | None = None) -> tuple[ModelSpec, ...]:
    specs = model_specs()
    if names is None:
        return specs
    requested = set(names)
    known = {spec.name for spec in specs}
    unknown = sorted(requested - known)
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}")
    return tuple(spec for spec in specs if spec.name in requested)
