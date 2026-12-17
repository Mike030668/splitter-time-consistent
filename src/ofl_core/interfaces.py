"""7 Model-Independent Reusable OFL Interfaces (Strictly Separated from K22/unCLIP Adapters)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Protocol, Sequence

import numpy as np


class StateAdapter(Protocol):
    def encode_state(self, domain_obj: Any) -> np.ndarray: ...
    def decode_state(self, z: np.ndarray) -> Any: ...


@dataclass(frozen=True)
class ProgressTransitionDescriptor:
    p_cur: float
    p_next: float

    @property
    def dt(self) -> float:
        return float(self.p_next - self.p_cur)

    def as_5tuple(self) -> tuple[float, float, float, float, float]:
        dt = self.dt
        return (dt, float(self.p_next), float(self.p_cur), float(self.p_next), abs(dt))


@dataclass(frozen=True)
class ChangeTarget:
    delta: np.ndarray
    valid_mask: np.ndarray

    @classmethod
    def from_pair(cls, z_cur: np.ndarray, z_next: np.ndarray, eps: float = 1e-8) -> "ChangeTarget":
        d = np.asarray(z_next, dtype=np.float64) - np.asarray(z_cur, dtype=np.float64)
        norms = np.linalg.norm(d, axis=-1)
        return cls(delta=d, valid_mask=norms > eps)


class OperatorModel(Protocol):
    def predict_delta(self, z_cur: np.ndarray, history: np.ndarray, desc: ProgressTransitionDescriptor) -> np.ndarray: ...


class RecursiveUpdater:
    """Closed-loop state integrator with optional causal gain alpha (zero clipping/normalization)."""

    def __init__(self, history_cap: int = 16, alpha: float = 1.0) -> None:
        self.history_cap = int(history_cap)
        self.alpha = float(alpha)

    def rollout(self, model: OperatorModel, z0: np.ndarray, n_steps: int) -> np.ndarray:
        z_cur = np.asarray(z0, dtype=np.float64).copy()
        states = [z_cur.copy()]
        hist = [z_cur.copy()]
        for k in range(1, int(n_steps) + 1):
            desc = ProgressTransitionDescriptor(p_cur=(k - 1) / n_steps, p_next=k / n_steps)
            delta = np.asarray(model.predict_delta(z_cur, np.stack(hist, axis=0), desc), dtype=np.float64)
            z_cur = z_cur + self.alpha * delta
            states.append(z_cur.copy())
            hist.append(z_cur.copy())
            if len(hist) > self.history_cap:
                hist = [hist[0], *hist[-(self.history_cap - 1) :]]
        return np.stack(states, axis=0)


class GeometryDiagnostics:
    """FP64 operator & trajectory geometry diagnostics without silent eigenvalue clamping."""

    @staticmethod
    def gram_and_resultant(vectors: np.ndarray) -> dict[str, float]:
        x = np.asarray(vectors, dtype=np.float64)
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        u = x / np.where(norms > 1e-12, norms, 1.0)
        gram = (u @ u.T) / float(u.shape[0])
        eigs = np.linalg.eigvalsh(gram)
        pos = eigs[eigs > 1e-15]
        p = pos / float(np.sum(pos)) if pos.size > 0 else np.array([1.0])
        return {
            "gram_min_eig_unclamped": float(np.min(eigs)),
            "effective_rank": float(math.exp(-float(np.sum(p * np.log(p))))),
            "resultant_R": float(np.linalg.norm(np.mean(u, axis=0))),
        }

    @staticmethod
    def common_displacement_energy(displacements: np.ndarray) -> float:
        x = np.asarray(displacements, dtype=np.float64)
        mean_v = np.mean(x, axis=0)
        total_e = float(np.mean(np.sum(x * x, axis=-1)))
        return float(np.sum(mean_v * mean_v) / total_e) if total_e > 1e-18 else 0.0


class ObservationDecoderAdapter(Protocol):
    def decode_to_media(self, z: np.ndarray, *, seed: int) -> Any: ...
