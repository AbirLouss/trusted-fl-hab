"""LSTM forecaster: a client-specific input adapter followed by a shared LSTM."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DROP, EMB, HID


class Shared(nn.Module):
    """Part of the model that is aggregated in federated learning."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(EMB, HID, batch_first=True)
        self.drop = nn.Dropout(DROP)
        self.head = nn.Linear(HID, 1)

    def forward(self, z):
        _, (h, _) = self.lstm(z)
        return self.head(self.drop(h[-1])).squeeze(-1)


class ClientNet(nn.Module):
    """The adapter maps each client's own input variables to a common size and stays local."""

    def __init__(self, d):
        super().__init__()
        self.adapter, self.drop, self.shared = nn.Linear(d, EMB), nn.Dropout(DROP), Shared()

    def forward(self, x):
        return self.shared(self.drop(torch.tanh(self.adapter(x))))


def flat(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def load_flat(m, vec):
    i = 0
    for p in m.parameters():
        k = p.numel()
        p.data.copy_(vec[i:i + k].view_as(p))
        i += k


def local_train(net, c, epochs, lr, bs, mu=0.0, w0=None, seed=0, params=None):
    net.train()
    opt = torch.optim.Adam(params if params is not None else net.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    steps, n = 0, len(c.ytr)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = F.mse_loss(net(c.Xtr[b]), c.ytr[b])
            if mu > 0:   # FedProx proximal term
                loss = loss + mu / 2 * ((torch.cat([p.reshape(-1) for p in net.shared.parameters()]) - w0) ** 2).sum()
            loss.backward()
            opt.step()
            steps += 1
    return steps


@torch.no_grad()
def predict(net, X):
    net.eval()
    return net(X).numpy()


def val_loss(net, c):
    return float(np.mean((predict(net, c.Xva) - c.yva.numpy()) ** 2))
