"""
Binomial (Logistic Regression) Projector: brings the 2D Fundus tensor and the 3D
(OT-estimated) Echo tensor into a SHARED, equal-length Bernoulli-probability latent
space, group by group, before they are concatenated (feature-level fusion) and handed
to one final classifier.

Logistic Regression's own output IS a Bernoulli/binomial probability
(P(y=1|x) = sigmoid(w.x+b)), so this is a genuine (not merely named) use of binomial
probability as the shared representation -- unlike the project's existing OT+Binomial
experiment, which applies the binomial combination rule to two already-final classifier
predictions (decision-level fusion), this applies it to small per-group PROJECTIONS of
the raw features themselves (feature-level fusion): the fused vector that the final
classifier sees is these probabilities, not the original EMD/HIM numbers.

Grouping (chosen so both modalities produce the SAME length, 3, output vector):
  - Fundus (n, 4 views, 3 bands): one LR per BAND, trained on that band's 4
    view-values -> 3 probabilities.
  - Echo   (n, 2 views, 3 channels, S segments): one LR per CHANNEL, trained on that
    channel's 2*S view/segment values -> 3 probabilities.
Both groupings use 3 groups because Fundus has 3 radial bands and this Echo signal
config has 3 intensity channels -- a natural, not arbitrary, length match.

Every Logistic Regression is fit on the current fold's TRAINING patients only (never
validation patients), per this project's leakage discipline throughout.
"""
from typing import Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression


def _fit_predict_proba(X_train_group: np.ndarray, y_train: np.ndarray, X_all_group: np.ndarray, seed: int) -> np.ndarray:
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_train_group, y_train)
    return clf.predict_proba(X_all_group)[:, 1]


def project_fundus_to_binomial(
    X_fundus_train: np.ndarray, y_train: np.ndarray, X_fundus_all: np.ndarray, seed: int
) -> np.ndarray:
    """X_fundus_*: (n, 4, 3). Returns (n_all, 3) probability vector, one column per band."""
    n_bands = X_fundus_train.shape[2]
    n_all = X_fundus_all.shape[0]
    out = np.zeros((n_all, n_bands), dtype=np.float64)
    for b in range(n_bands):
        out[:, b] = _fit_predict_proba(
            X_fundus_train[:, :, b], y_train, X_fundus_all[:, :, b], seed
        )
    return out


def project_echo_to_binomial(
    X_echo_train: np.ndarray, y_train: np.ndarray, X_echo_all: np.ndarray, seed: int
) -> np.ndarray:
    """X_echo_*: (n, 2, 3, S). Returns (n_all, 3) probability vector, one column per channel."""
    n_channels = X_echo_train.shape[2]
    n_all = X_echo_all.shape[0]
    out = np.zeros((n_all, n_channels), dtype=np.float64)
    for c in range(n_channels):
        train_group = X_echo_train[:, :, c, :].reshape(X_echo_train.shape[0], -1)
        all_group = X_echo_all[:, :, c, :].reshape(n_all, -1)
        out[:, c] = _fit_predict_proba(train_group, y_train, all_group, seed)
    return out


def fuse(fundus_proba: np.ndarray, echo_proba: np.ndarray) -> np.ndarray:
    """Concatenates the two 3-D probability vectors into one 6-D fused feature vector."""
    return np.concatenate([fundus_proba, echo_proba], axis=1)
