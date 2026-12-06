"""NumPy multiclass linear classifier (softmax regression) with SGD momentum.

Weight layout
-------------
``W`` has shape ``(D + 1, K)``: the first ``D`` rows are feature weights and
the last row is the bias.  Every input batch is augmented with a constant
``1.0`` column so the bias is trained and migrated exactly like a weight row.
Column ``k`` of ``W`` / ``M`` belongs to the label whose stable id is
``labels[k]["id"]`` in the checkpoint's current label order.  Label migration
keeps columns by stable id, reorders them, drops deleted labels and
zero-initialises columns for new labels (both weights and momentum).

Optimizer convention (the verification script recomputes steps with it)
-----------------------------------------------------------------------
Let ``X_a`` be the augmented batch ``[X, 1]`` and ``P = softmax(X_a W)``.

    g      = X_a.T @ (P - Y_onehot) / B          # cross-entropy gradient
    M_new  = mu * M + g                           # momentum buffer
    W_new  = W - lr * M_new                       # parameter update

The momentum buffer starts at zero for every label, including newly added
labels after a head migration.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def augment_bias(X: np.ndarray) -> np.ndarray:
    """Append a constant bias column of ones to a ``(B, D)`` feature batch."""
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError("feature batch must be a 2D array with shape (B, D)")
    bias_col = np.ones((arr.shape[0], 1), dtype=float)
    return np.concatenate([arr, bias_col], axis=1)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise numerically stable softmax."""
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def metrics(W: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return ``(mean_cross_entropy_loss, accuracy)`` for a batch."""
    X_a = augment_bias(X)
    probs = softmax(X_a @ np.asarray(W, dtype=float))
    y = np.asarray(y, dtype=int)
    batch = X_a.shape[0]
    loss = float(-np.log(probs[np.arange(batch), y] + EPS).mean())
    accuracy = float((probs.argmax(axis=1) == y).mean()) if batch else 0.0
    return loss, accuracy


def momentum_step(
    W: np.ndarray,
    M: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    lr: float,
    momentum: float,
) -> dict:
    """Run exactly one SGD-with-momentum step and return arrays + diagnostics.

    The input ``W``/``M`` are not modified; new arrays are returned.
    """
    W = np.asarray(W, dtype=float)
    M = np.asarray(M, dtype=float)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    X_a = augment_bias(X)
    batch, d_plus_1 = X_a.shape
    k_classes = W.shape[1]

    if W.shape != (d_plus_1, k_classes):
        raise ValueError(
            f"W shape {W.shape} does not match augmented feature dim {d_plus_1}"
        )
    if M.shape != W.shape:
        raise ValueError(f"M shape {M.shape} must match W shape {W.shape}")
    if y.shape != (batch,):
        raise ValueError("y must be a 1D array of per-sample label indices")
    if not (0.0 < float(lr) <= 10.0):
        raise ValueError("learning rate must be in (0, 10]")
    if not (0.0 <= float(momentum) < 1.0):
        raise ValueError("momentum coefficient must be in [0, 1)")

    probs = softmax(X_a @ W)
    loss_before = float(-np.log(probs[np.arange(batch), y] + EPS).mean())
    acc_before = float((probs.argmax(axis=1) == y).mean())

    one_hot = np.zeros_like(probs)
    one_hot[np.arange(batch), y] = 1.0
    grad = X_a.T @ (probs - one_hot) / batch

    m_new = float(momentum) * M + grad
    w_new = W - float(lr) * m_new

    loss_after, acc_after = metrics(w_new, X, y)

    return {
        "W": w_new,
        "M": m_new,
        "grad": grad,
        "loss_before": loss_before,
        "loss_after": loss_after,
        "accuracy_before": acc_before,
        "accuracy_after": acc_after,
        "grad_norm": float(np.linalg.norm(grad)),
        "momentum_norm": float(np.linalg.norm(m_new)),
    }
