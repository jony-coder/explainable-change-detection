"""Optional PyTorch backend: a contrastively trained window encoder.

Install with ``pip install -e ".[torch]"``.  The detector follows the same
contract as :class:`xcd.detector.WindowStatDetector`, so every attribution
method, faithfulness test and diagnostic works unchanged; gradients come from
autograd instead of a closed form.

Training (self-supervised, per recording): an anchor window and a slightly
shifted positive window should map to nearby embeddings; other windows in the
batch act as negatives (InfoNCE).  The change profile is the cosine distance
between the embeddings of the windows on either side of each boundary.
"""

from __future__ import annotations

import numpy as np

from .detector import BaseDetector, _as_2d

__all__ = ["ContrastiveDetector"]


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "ContrastiveDetector needs PyTorch: pip install -e '.[torch]'"
        ) from exc
    return torch


class ContrastiveDetector(BaseDetector):
    def __init__(
        self,
        window: int = 50,
        smoothing: int = 11,
        embed_dim: int = 32,
        hidden: int = 64,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        temperature: float = 0.1,
        max_shift: int | None = None,
        noise: float = 0.05,
        seed: int = 0,
    ):
        super().__init__(window=window, smoothing=smoothing)
        self.embed_dim = embed_dim
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.temperature = temperature
        self.max_shift = max_shift if max_shift is not None else max(1, window // 5)
        self.noise = noise
        self.seed = seed
        self.loss_history_: list[float] = []

    # ---------------------------------------------------------------- model
    def _build(self, D: int):
        torch = _torch()
        nn = torch.nn
        return nn.Sequential(
            nn.Conv1d(D, self.hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(self.hidden, self.hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(self.hidden, self.embed_dim),
        )

    def _fit_model(self, Z: np.ndarray) -> None:
        torch = _torch()
        F = torch.nn.functional
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        T, D = Z.shape
        w = self.window
        model = self._build(D)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        windows = torch.tensor(Z, dtype=torch.float32).unfold(0, w, 1)  # (T-w+1, D, w)
        n = windows.shape[0]
        model.train()
        for _ in range(self.epochs):
            order = rng.permutation(n)
            epoch_loss = 0.0
            for i in range(0, n, self.batch_size):
                a_idx = order[i: i + self.batch_size]
                if len(a_idx) < 2:
                    continue
                shift = rng.integers(-self.max_shift, self.max_shift + 1, size=len(a_idx))
                p_idx = np.clip(a_idx + shift, 0, n - 1)
                xa = windows[torch.as_tensor(a_idx, dtype=torch.long)]
                xp = windows[torch.as_tensor(p_idx, dtype=torch.long)]
                xa = xa + self.noise * torch.randn_like(xa)
                xp = xp + self.noise * torch.randn_like(xp)
                za = F.normalize(model(xa), dim=1)
                zp = F.normalize(model(xp), dim=1)
                logits = za @ zp.T / self.temperature
                target = torch.arange(len(a_idx))
                loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
                opt.zero_grad()
                loss.backward()
                opt.step()
                epoch_loss += loss.item() * len(a_idx)
            self.loss_history_.append(epoch_loss / n)
        # float64 + eval mode for exact, deterministic scoring and gradients
        self.model_ = model.double().eval()
        for p in self.model_.parameters():
            p.requires_grad_(False)

    # ------------------------------------------------------------- scoring
    def _encode(self, W):
        return self.model_(W)

    def raw_profile(self, Z: np.ndarray) -> np.ndarray:
        torch = _torch()
        F = torch.nn.functional
        Z = _as_2d(Z)
        T = len(Z)
        lo, hi = self.valid_range(T)
        w = self.window
        with torch.no_grad():
            W = torch.tensor(Z, dtype=torch.float64).unfold(0, w, 1)
            e = self._encode(W)
            d = 1.0 - F.cosine_similarity(e[lo - w: hi - w + 1], e[lo: hi + 1], dim=1)
        out = np.full(T, np.nan)
        out[lo: hi + 1] = d.numpy()
        return out

    def _score_tensor(self, Zt, tau: int):
        torch = _torch()
        F = torch.nn.functional
        w = self.window
        ts = [int(t) for t in tau + self.offsets(tau, Zt.shape[0])]
        L = torch.stack([Zt[t - w: t].T for t in ts])  # (n, D, w)
        R = torch.stack([Zt[t: t + w].T for t in ts])
        return (1.0 - F.cosine_similarity(self._encode(L), self._encode(R), dim=1)).mean()

    def score(self, Z: np.ndarray, tau: int) -> float:
        torch = _torch()
        with torch.no_grad():
            return float(self._score_tensor(torch.tensor(_as_2d(Z), dtype=torch.float64), tau))

    def grad(self, Z: np.ndarray, tau: int) -> np.ndarray:
        torch = _torch()
        Zt = torch.tensor(_as_2d(Z), dtype=torch.float64, requires_grad=True)
        s = self._score_tensor(Zt, tau)
        (g,) = torch.autograd.grad(s, Zt)
        return g.numpy()
