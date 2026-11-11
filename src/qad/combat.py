"""ComBat harmonisation (parametric empirical Bayes; Johnson 2007, Fortin 2018).

Fitted on the source domain with batch = scanner (site x field strength) and covariates age + sex.
Diagnosis is NOT used as a covariate because it is unknown for target scans.
Unseen target sites: the standardisation (alpha, beta, sigma) and the EB
priors come from the source fit; each new site's location/scale is estimated
from its own unlabelled features (test-time, transductive). This is reported
as such: it uses target features but never target labels.
"""
from __future__ import annotations

import numpy as np


def _eb(Z, batches, iters=50, tol=1e-4):
    ub = np.unique(batches)
    g_hat = np.array([Z[batches == b].mean(0) for b in ub])
    d_hat = np.array([Z[batches == b].var(0, ddof=1) if (batches == b).sum() > 1
                      else np.ones(Z.shape[1]) for b in ub])
    d_hat = np.maximum(d_hat, 1e-6)
    return ub, g_hat, d_hat


def _priors(g_hat, d_hat):
    gbar, t2 = g_hat.mean(0), g_hat.var(0, ddof=1) + 1e-8
    m, s2 = d_hat.mean(0), d_hat.var(0, ddof=1) + 1e-8
    a = (2 * s2 + m ** 2) / s2
    b = (m * s2 + m ** 3) / s2
    return dict(gbar=gbar, t2=t2, a=a, b=b)


def _post(Zb, g, d, pr, iters=50, tol=1e-4):
    n = len(Zb)
    g_new, d_new = g, d
    for _ in range(iters):
        g_new = (pr["t2"] * n * g + d_new * pr["gbar"]) / (pr["t2"] * n + d_new)
        ss = ((Zb - g_new) ** 2).sum(0)
        d_next = (pr["b"] + 0.5 * ss) / (n / 2 + pr["a"] - 1)
        if np.max(np.abs(d_next - d_new) / d_new) < tol:
            d_new = d_next
            break
        d_new = d_next
    return g_new, d_new


class ComBat:
    def fit(self, X, batch, covars):
        X, batch, C = np.asarray(X, float), np.asarray(batch), np.asarray(covars, float)
        ub = np.unique(batch)
        B = (batch[:, None] == ub[None]).astype(float)
        D = np.hstack([B, C])
        coef, *_ = np.linalg.lstsq(D, X, rcond=None)
        nb = B.sum(0)
        self.alpha = (nb / nb.sum()) @ coef[:len(ub)]
        self.beta = coef[len(ub):]
        resid = X - D @ coef
        self.sigma = np.sqrt((resid ** 2).mean(0)) + 1e-8
        Z = self._std(X, C)
        _, g, d = _eb(Z, batch)
        self.pr = _priors(g, d)
        self.params = {}
        for i, b in enumerate(ub):
            self.params[b] = _post(Z[batch == b], g[i], d[i], self.pr)
        return self

    def _std(self, X, C):
        return (X - self.alpha - C @ self.beta) / self.sigma

    def transform(self, X, batch, covars):
        X, batch, C = np.asarray(X, float), np.asarray(batch), np.asarray(covars, float)
        Z = self._std(X, C)
        out = np.empty_like(Z)
        for b in np.unique(batch):
            idx = batch == b
            if b not in self.params:                    # unseen site: test-time estimate
                _, g, d = _eb(Z[idx], batch[idx])
                self.params[b] = _post(Z[idx], g[0], d[0], self.pr)
            g, d = self.params[b]
            out[idx] = (Z[idx] - g) / np.sqrt(d)
        return out * self.sigma + self.alpha + C @ self.beta
