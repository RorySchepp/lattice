"""A small CMA-ES (Hansen's standard settings) for a few weights.

    es = CMAES(x0, sigma=0.5, seed=0)
    while ...:
        xs = es.ask()
        es.tell(xs, [loss(x) for x in xs])
    es.mean
"""

from __future__ import annotations

import math

import numpy as np


class CMAES:
    def __init__(self, x0, sigma: float = 0.5, popsize: int = 0, seed: int = 0):
        self.mean = np.asarray(x0, dtype=float).copy()
        n = self.n = len(self.mean)
        self.sigma = float(sigma)
        self.lam = popsize or 4 + int(3 * math.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.ds = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.gen = 0
        self.rng = np.random.default_rng(seed)
        self._eig()

    def _eig(self) -> None:
        self.C = (self.C + self.C.T) / 2
        d, self.B = np.linalg.eigh(self.C)
        self.D = np.sqrt(np.maximum(d, 1e-20))

    def ask(self) -> list[np.ndarray]:
        z = self.rng.standard_normal((self.lam, self.n))
        return [self.mean + self.sigma * (self.B @ (self.D * zi)) for zi in z]

    def tell(self, xs: list[np.ndarray], losses: list[float]) -> None:
        idx = np.argsort(losses, kind="stable")[: self.mu]
        x = np.array([xs[i] for i in idx])
        old = self.mean
        self.mean = self.w @ x
        y = (self.mean - old) / self.sigma
        cinv = self.B @ np.diag(1 / self.D) @ self.B.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (cinv @ y)
        self.gen += 1
        hs = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * self.gen)) / self.chin
              < 1.4 + 2 / (self.n + 1))
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        ys = (x - old) / self.sigma
        rank_mu = (ys.T * self.w) @ ys
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (not hs) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.sigma *= math.exp((self.cs / self.ds) * (np.linalg.norm(self.ps) / self.chin - 1))
        self._eig()
