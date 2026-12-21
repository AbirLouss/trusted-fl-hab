"""Local, centralized and federated training (standard aggregation strategies)."""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F

from .config import BATCH, LOCAL_EPOCHS, LR, ROUNDS
from .model import ClientNet, Shared, flat, load_flat, local_train, val_loss

AGGREGATORS = ["fedavg", "fedprox", "fedavgm", "fednova", "fedadam", "fedadagrad", "fedyogi", "median"]


class Server:
    def __init__(self, kind, dim, lr_s=0.01, beta=0.5, beta1=0.9, beta2=0.99, tau=1e-3):
        self.kind, self.lr_s, self.beta, self.b1, self.b2, self.tau = kind, lr_s, beta, beta1, beta2, tau
        self.m, self.u, self.v = np.zeros(dim), np.zeros(dim), np.full(dim, tau ** 2)

    def step(self, w, dW, tau_eff=1.0, client_updates=None):
        k = self.kind
        if k in ("fedavg", "fedprox"):
            return w + dW
        if k == "fedavgm":
            self.u = self.beta * self.u + dW
            return w + self.u
        if k == "fednova":
            return w + tau_eff * dW
        if k == "median":
            return w + np.median(np.stack(client_updates), 0)
        self.m = self.b1 * self.m + (1 - self.b1) * dW
        d2 = dW ** 2
        if k == "fedadam":
            self.v = self.b2 * self.v + (1 - self.b2) * d2
        elif k == "fedadagrad":
            self.v = self.v + d2
        elif k == "fedyogi":
            self.v = self.v - (1 - self.b2) * d2 * np.sign(self.v - d2)
        return w + self.lr_s * self.m / (np.sqrt(self.v) + self.tau)


def run_fl(clients, kind="fedavg", rounds=ROUNDS, E=LOCAL_EPOCHS, lr=LR, bs=BATCH, seed=0, mu=0.01, lr_s=0.01,
           on_round=None):
    """Federated training. Only the shared LSTM is exchanged; adapters and data stay with each client.
    The model of the round with the lowest mean validation error is kept."""
    torch.manual_seed(seed)
    n = len(clients)
    nets = [ClientNet(c.d) for c in clients]
    w = flat(nets[0].shared).numpy().astype(np.float64)
    for nt in nets:
        load_flat(nt.shared, torch.as_tensor(w, dtype=torch.float32))
    sizes = np.array([len(c.ytr) for c in clients], dtype=float)
    p = sizes / sizes.sum()
    server = Server(kind, len(w), lr_s=lr_s)
    best, hist = (math.inf, None, None, 0), []
    for r in range(rounds):
        ups, taus = [], np.zeros(n)
        for i, c in enumerate(clients):
            wt = torch.as_tensor(w, dtype=torch.float32)
            load_flat(nets[i].shared, wt)
            taus[i] = local_train(nets[i], c, E, lr, bs, mu if kind == "fedprox" else 0.0, wt,
                                  seed=seed * 100003 + r * 17 + i)
            ups.append(flat(nets[i].shared).numpy().astype(np.float64) - w)
        dW = np.sum([p[i] * ups[i] / (taus[i] if kind == "fednova" else 1.0) for i in range(n)], 0)
        w = server.step(w, dW, float((p * taus).sum()), ups)
        vl = []
        for i, c in enumerate(clients):
            load_flat(nets[i].shared, torch.as_tensor(w, dtype=torch.float32))
            vl.append(val_loss(nets[i], c))
        hist.append(float(np.mean(vl)))
        if on_round:
            on_round(r + 1, nets)
        if hist[-1] < best[0]:
            best = (hist[-1], w.copy(), [copy.deepcopy(nt.adapter.state_dict()) for nt in nets], r + 1)
    _, wb, ad, rb = best
    for i, nt in enumerate(nets):
        load_flat(nt.shared, torch.as_tensor(wb, dtype=torch.float32))
        nt.adapter.load_state_dict(ad[i])
    return dict(nets=nets, hist=hist, best_round=rb)


def run_local(clients, epochs=2 * ROUNDS, lr=LR, bs=BATCH, seed=0, patience=10):
    """Each client trains alone on its own data, with early stopping on its validation period."""
    nets = []
    for k, c in enumerate(clients):
        torch.manual_seed(seed * 31 + k)
        net, best, wait, state = ClientNet(c.d), math.inf, 0, None
        for ep in range(epochs):
            local_train(net, c, 1, lr, bs, seed=seed * 1000 + ep)
            vl = val_loss(net, c)
            if vl < best - 1e-9:
                best, wait, state = vl, 0, copy.deepcopy(net.state_dict())
            else:
                wait += 1
                if wait >= patience:
                    break
        net.load_state_dict(state)
        nets.append(net)
    return nets


def run_central(clients, epochs=2 * ROUNDS, lr=LR, bs=BATCH, seed=0, patience=10):
    """All data pooled in one place (reference without privacy constraints)."""
    torch.manual_seed(seed)
    shared = Shared()
    nets = [ClientNet(c.d) for c in clients]
    for nt in nets:
        nt.shared = shared
    params = list({id(q): q for nt in nets for q in nt.parameters()}.values())
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    best, wait, state = math.inf, 0, None
    for _ in range(epochs):
        batches = []
        for k, c in enumerate(clients):
            perm = torch.randperm(len(c.ytr), generator=g)
            batches += [(k, perm[i:i + bs]) for i in range(0, len(perm), bs)]
        for j in torch.randperm(len(batches), generator=g).tolist():
            k, b = batches[j]
            nets[k].train()
            opt.zero_grad()
            F.mse_loss(nets[k](clients[k].Xtr[b]), clients[k].ytr[b]).backward()
            opt.step()
        vl = float(np.mean([val_loss(nt, c) for nt, c in zip(nets, clients)]))
        if vl < best - 1e-9:
            best, wait, state = vl, 0, [copy.deepcopy(nt.state_dict()) for nt in nets]
        else:
            wait += 1
            if wait >= patience:
                break
    for nt, s in zip(nets, state):
        nt.load_state_dict(s)
    return nets
