"""Quantum models (PennyLane, default.qubit, noise-free unless stated).

VQC             : RY angle encoding once, then L hardware-efficient layers
                  (Rot = 3 rotations per qubit + CNOT ring = StronglyEntanglingLayers).
re-uploading VQC: the same, but the encoding is repeated before every layer [Perez-Salinas 2020].
                  Same parameter count as the VQC.
readout         : <Z_i> on all qubits -> linear layer (n + 1 params). The <Z> vector
                  is also where the CORAL penalty acts.
QSVM            : ZZ feature map [Havlicek 2019], fidelity kernel |<phi(x)|phi(x')>|^2,
                  SVM trained classically on the precomputed kernel.
"""
from __future__ import annotations

import time

import numpy as np
import pennylane as qml
import torch
from sklearn.svm import SVC

from .evaluation import safe_auc


# ---------------------------------------------------------------- VQC
def vqc_params(n_qubits: int, n_layers: int) -> int:
    return 3 * n_qubits * n_layers + n_qubits + 1


def _circuit_body(x, w, n, L, reupload):
    for l in range(L):
        if l == 0 or reupload:
            qml.AngleEmbedding(x, wires=range(n), rotation="Y")
        r = (l % (n - 1)) + 1 if n > 1 else 0
        qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n), ranges=[r])


def make_qnode(n, L, reupload, noise=None, shots=None):
    """noise = dict(p_depol=..., p_readout=...) builds a mixed-state device."""
    if noise is None:
        dev = qml.device("default.qubit", wires=n, shots=shots)

        @qml.qnode(dev, interface="torch", diff_method="backprop" if shots is None else "best")
        def circuit(x, w):
            _circuit_body(x, w, n, L, reupload)
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]
        return circuit

    dev = qml.device("default.mixed", wires=n, shots=shots)
    p, pr = noise.get("p_depol", 0.0), noise.get("p_readout", 0.0)

    @qml.qnode(dev, interface="torch")
    def noisy(x, w):
        for l in range(L):
            if l == 0 or reupload:
                qml.AngleEmbedding(x, wires=range(n), rotation="Y")
            r = (l % (n - 1)) + 1 if n > 1 else 0
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n), ranges=[r])
            for i in range(n):
                qml.DepolarizingChannel(p, wires=i)
        for i in range(n):
            qml.BitFlip(pr, wires=i)
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]
    return noisy


ENCODINGS = {
    # z (clipped z-score in [-3, 3]) -> rotation angle
    "sym": "z*pi/3 in [-pi, pi]: the two ends wrap onto the same state (original)",
    "half": "(z+3)*pi/6 in [0, pi]: linear, no wrap",
    "arctan": "pi/2 + arctan(z) in (0, pi): bounded, saturating, no wrap",
}


def encode(X, encoding="sym", clip=3.0):
    x = torch.as_tensor(X, dtype=torch.float64)
    if encoding == "sym":
        return x * (np.pi / clip)
    if encoding == "half":
        return (x + clip) * (np.pi / (2 * clip))
    if encoding == "arctan":
        return np.pi / 2 + torch.atan(x)
    raise KeyError(encoding)


class VQC(torch.nn.Module):
    def __init__(self, n, L, reupload=False, seed=0, clip=3.0, encoding="sym"):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n, self.L, self.reupload, self.clip, self.encoding = n, L, reupload, clip, encoding
        self.w = torch.nn.Parameter(0.1 * torch.randn(L, n, 3, generator=g, dtype=torch.float64))
        self.head = torch.nn.Linear(n, 1).double()
        self.qnode = make_qnode(n, L, reupload)

    def expvals(self, X, qnode=None):
        x = encode(X, self.encoding, self.clip)
        out = (qnode or self.qnode)(x, self.w)
        return torch.stack(out, dim=-1)          # (B, n)

    def forward(self, X, qnode=None):
        return self.head(self.expvals(X, qnode).to(torch.float64)).squeeze(-1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def coral_loss(feats, domains):
    """Mean pairwise CORAL distance between source sub-domains in the batch."""
    d = feats.shape[1]
    covs = []
    for g in torch.unique(domains):
        f = feats[domains == g]
        if len(f) >= 5:
            fc = f - f.mean(0, keepdim=True)
            covs.append(fc.T @ fc / (len(f) - 1))
    if len(covs) < 2:
        return feats.new_zeros(())
    loss = sum(((covs[i] - covs[j]) ** 2).sum() for i in range(len(covs))
               for j in range(i + 1, len(covs)))
    return loss / (4 * d * d) / (len(covs) * (len(covs) - 1) / 2)


def train_vqc(Xtr, ytr, Xva, yva, n_layers=3, reupload=False, seed=0, epochs=60,
              lr=0.05, batch=64, patience=12, coral_lambda=0.0, dom_tr=None, encoding="sym"):
    """Adam on class-weighted BCE; early stopping on validation AUC."""
    torch.manual_seed(seed)
    n = Xtr.shape[1]
    m = VQC(n, n_layers, reupload, seed, encoding=encoding)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    ytr_t = torch.as_tensor(ytr, dtype=torch.float64)
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float64)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    dom = torch.as_tensor(dom_tr) if dom_tr is not None else None
    rng = np.random.default_rng(seed)
    best, best_state, bad, evals, t0 = -np.inf, None, 0, 0, time.time()
    hist = []
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            z = m.expvals(Xtr[b])
            logit = m.head(z).squeeze(-1)
            loss = lossf(logit, ytr_t[b])
            if coral_lambda > 0 and dom is not None:
                loss = loss + coral_lambda * coral_loss(z, dom[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            evals += len(b)
        with torch.no_grad():
            a = safe_auc(yva, m(Xva).numpy())
        evals += len(Xva)
        hist.append(a)
        if a > best + 1e-4:
            best, bad = a, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    return m, {"val_auc": best, "epochs": ep + 1, "train_time": time.time() - t0,
               "circuit_evals": int(evals), "n_params": m.n_params(), "val_hist": hist}


def vqc_score(m, X, noise=None, shots=None):
    with torch.no_grad():
        if noise is None and shots is None:
            return m(X).numpy()
        q = make_qnode(m.n, m.L, m.reupload, noise=noise, shots=shots)
        return m(X, qnode=q).numpy()


# ---------------------------------------------------------------- QSVM
def zz_states(X, gamma=1.0, reps=2, input_map="linear"):
    """Statevectors of the ZZ feature map; one circuit per sample (noise-free)."""
    n = X.shape[1]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def fm(x):
        for _ in range(reps):
            for i in range(n):
                qml.Hadamard(wires=i)
                qml.RZ(2.0 * x[..., i], wires=i)
            for i in range(n):
                for j in range(i + 1, n):
                    qml.IsingZZ(2.0 * (np.pi - x[..., i]) * (np.pi - x[..., j]), wires=[i, j])
        return qml.state()

    # map clipped z-scores in [-3, 3] to [0, 2*pi] * gamma (bandwidth)
    z = np.asarray(X)
    if input_map == "linear":
        x = gamma * (z + 3.0) / 6.0 * 2 * np.pi
    elif input_map == "arctan":         # bounded, saturating map to gamma * (0, 2*pi)
        x = gamma * 2 * (np.pi / 2 + np.arctan(z))
    else:
        raise KeyError(input_map)
    return np.asarray(fm(x))


def fidelity_kernel(SA, SB):
    return np.abs(SA.conj() @ SB.T) ** 2


QSVM_GRID = {"gamma": [0.05, 0.1, 0.2, 0.5, 1.0], "C": [0.1, 1, 10]}


def fit_qsvm(Xtr, ytr, Xva, yva, max_train=None, seed=0, grid=QSVM_GRID, reps=2, input_map="linear"):
    rng = np.random.default_rng(seed)
    if max_train and len(Xtr) > max_train:     # O(n^2) kernel fallback (synopsis)
        idx = rng.choice(len(Xtr), max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    t0, best = time.time(), (-np.inf, None)
    for g in grid["gamma"]:
        Str, Sva = zz_states(Xtr, g, reps, input_map), zz_states(Xva, g, reps, input_map)
        Ktr, Kva = fidelity_kernel(Str, Str), fidelity_kernel(Sva, Str)
        for C in grid["C"]:
            svm = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(Ktr, ytr)
            a = safe_auc(yva, svm.decision_function(Kva))
            if a > best[0]:
                best = (a, dict(gamma=g, C=C, svm=svm, Str=Str))
    a, p = best
    n = len(Xtr)
    info = {"val_auc": a, "hparams": {"gamma": p["gamma"], "C": p["C"]},
            "train_time": time.time() - t0, "n_train": n,
            # simulator: one state per sample; a hardware fidelity kernel needs n(n-1)/2
            "circuit_evals": int(len(grid["gamma"]) * (n + len(Xva))),
            "hw_kernel_circuits": int(n * (n - 1) / 2),
            "n_params": int(p["svm"].n_support_.sum()) + 1}
    model = {"gamma": p["gamma"], "svm": p["svm"], "Str": p["Str"], "reps": reps, "input_map": input_map}
    return model, info


def qsvm_score(model, X):
    S = zz_states(X, model["gamma"], model.get("reps", 2), model.get("input_map", "linear"))
    return model["svm"].decision_function(fidelity_kernel(S, model["Str"]))
