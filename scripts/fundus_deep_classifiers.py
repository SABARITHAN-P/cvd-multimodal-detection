"""
PyTorch-based classifiers for the Fundus feature/classifier search (NEW
experiment, added per explicit user request to try deep learning on top of
the existing FFT+EMD feature extraction).

Both classifiers handle the 78-Normal/19-Abnormal class imbalance via a
CLASS-WEIGHTED loss (pos_weight in BCEWithLogitsLoss), computed from the
training fold's own class counts -- not via SMOTE. This is deliberately
different from the sklearn MLPClassifier tried earlier (which only had
SMOTE available, no native class-weighting), since the earlier run showed
SMOTE + an unweighted loss lets the network collapse to predicting the
majority class while still scoring well on raw accuracy. Weighted loss
penalizes missing the minority (Abnormal) class directly during training,
which is the standard fix for this failure mode.

Both are plain sklearn-compatible estimators (`.fit`, `.predict`,
`.predict_proba`) so they drop into the existing StandardScaler -> ANOVA ->
PCA -> [classifier] pipeline unchanged.
"""
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


def _make_class_weighted_pos_weight(y: np.ndarray) -> torch.Tensor:
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    return torch.tensor(n_neg / n_pos, dtype=torch.float32)


def _train_val_split(X: np.ndarray, y: np.ndarray, val_fraction: float, seed: int) -> Tuple:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_val = max(1, int(len(X) * val_fraction))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx]


class _TorchClassifierBase:
    """Shared fit/predict/predict_proba scaffolding for the torch models below."""

    def __init__(self, max_epochs=300, lr=1e-3, weight_decay=1e-2, patience=30,
                 val_fraction=0.15, seed=42, batch_size=16):
        self.max_epochs = max_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.val_fraction = val_fraction
        self.seed = seed
        self.batch_size = batch_size
        self.model_ = None

    def _build_model(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        X_train, y_train, X_val, y_val = _train_val_split(X, y, self.val_fraction, self.seed)
        pos_weight = _make_class_weighted_pos_weight(y_train)

        self.model_ = self._build_model(X.shape[1])
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32)

        best_val_loss, best_state, bad_epochs = float("inf"), None, 0
        n = len(X_train_t)
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                batch_idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                logits = self.model_(X_train_t[batch_idx]).squeeze(-1)
                loss = criterion(logits, y_train_t[batch_idx])
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_val_t).squeeze(-1)
                val_loss = criterion(val_logits, y_val_t).item()

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X):
        X_t = torch.tensor(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            logits = self.model_(X_t).squeeze(-1)
            p1 = torch.sigmoid(logits).numpy()
        return np.stack([1 - p1, p1], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class TorchMLPClassifier(_TorchClassifierBase):
    """Feedforward MLP, class-weighted BCE loss, dropout + weight decay for
    regularization given the very small (~77-sample) training folds."""

    def __init__(self, hidden=(64, 32), dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.hidden = hidden
        self.dropout = dropout

    def _build_model(self, n_features: int) -> nn.Module:
        layers = []
        in_dim = n_features
        for h in self.hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU(), nn.Dropout(self.dropout)]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        return nn.Sequential(*layers)


class TorchCNN1DClassifier(_TorchClassifierBase):
    """Treats the FFT+EMD feature vector as a 1D sequence and applies 1D
    convolutions before a small classification head -- a different inductive
    bias from the plain MLP (local patterns across adjacent feature
    dimensions), while still consuming the exact same FFT+EMD-derived
    features (no raw images touched here)."""

    def __init__(self, channels=(16, 32), kernel_size=3, dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout = dropout

    def _build_model(self, n_features: int) -> nn.Module:
        k = min(self.kernel_size, n_features)
        convs = []
        in_ch = 1
        for out_ch in self.channels:
            convs += [nn.Conv1d(in_ch, out_ch, kernel_size=k, padding=k // 2), nn.ReLU()]
            in_ch = out_ch
        convs.append(nn.AdaptiveAvgPool1d(1))
        conv_body = nn.Sequential(*convs)

        class CNN1D(nn.Module):
            def __init__(self, conv_body, in_ch, dropout):
                super().__init__()
                self.conv_body = conv_body
                self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_ch, 1))

            def forward(self, x):
                x = x.unsqueeze(1)  # (batch, 1, n_features)
                x = self.conv_body(x).squeeze(-1)  # (batch, channels)
                return self.head(x)

        return CNN1D(conv_body, in_ch, self.dropout)
