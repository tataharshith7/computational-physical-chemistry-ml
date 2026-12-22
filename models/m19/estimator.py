"""Single-target FourierMLP with train-only scaling and portable NumPy weights."""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .backend import device

SETTINGS = dict(frequencies=256, bandwidth_rms=2.0, hidden=[128, 64], activation='SiLU', optimizer='AdamW',
                lr=0.002, weight_decay=0.0001, batch=512, epochs=150, patience=15)


def network(width):
    layers = []
    for size in SETTINGS['hidden']:
        layers.extend([nn.Linear(width, size), nn.SiLU()])
        width = size
    return nn.Sequential(*layers, nn.Linear(width, 1))


@torch.no_grad()
def outputs(net, x):
    net.eval()
    return torch.cat([net(part).flatten() for part in x.split(4096)])


class FourierMLP:
    def __init__(self, seed):
        self.seed = seed

    def encode(self, X):
        """Compute fixed, paired Fourier features once per partition."""
        dev = device()
        omega = torch.as_tensor(self.omega, device=dev)
        result = torch.empty((len(X), 2*omega.shape[1]), device=dev)
        for i in range(0, len(X), 4096):
            block = self.scaler.transform(X[i:i+4096])
            phase = torch.as_tensor(block, dtype=torch.float32, device=dev) @ omega
            result[i:i+len(block)] = torch.cat((phase.sin(), phase.cos()), dim=1)
        return result

    def fit(self, X, y, Xv, yv):
        dev = device()
        # Seed the CPU generator directly so CPU mode never needs XPU discovery.
        rng = torch.Generator().manual_seed(self.seed)
        torch.random.default_generator.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        self.center = float(np.mean(y, dtype=np.float64))
        self.scale = float(np.std(y, dtype=np.float64)) or 1.
        # Angular frequencies. The Gaussian kernel length scale is in
        # standardized Euclidean units, scaled by the descriptor width.
        self.bandwidth = float(SETTINGS['bandwidth_rms'] * np.sqrt(X.shape[1]))
        generator = np.random.default_rng(self.seed)
        self.omega = generator.normal(0., 1./self.bandwidth,
            (X.shape[1], SETTINGS['frequencies'])).astype(np.float32)
        x, xv = self.encode(X), self.encode(Xv)
        z = torch.as_tensor((y-self.center)/self.scale, dtype=torch.float32, device=dev)
        zv = torch.as_tensor((yv-self.center)/self.scale, dtype=torch.float32, device=dev)
        net = network(x.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=SETTINGS['lr'],
                                weight_decay=SETTINGS['weight_decay'], foreach=False)
        best = float('inf')
        history = []
        for epoch in range(1, SETTINGS['epochs']+1):
            net.train()
            order = torch.randperm(len(x), generator=rng).to(dev)
            for ix in order.split(SETTINGS['batch']):
                opt.zero_grad(set_to_none=True)
                loss = (net(x[ix]).flatten() - z[ix]).square().mean()
                loss.backward()
                opt.step()
            train = (outputs(net, x)-z).square().mean().sqrt().item()*self.scale
            val = (outputs(net, xv)-zv).square().mean().sqrt().item()*self.scale
            if not np.isfinite([train, val]).all():
                raise FloatingPointError('Nonfinite RMSE')
            history.append(dict(epoch=epoch, train_rmse=train, validation_rmse=val))
            if val < best:
                best, chosen = val, epoch
                self.weights = {k: v.detach().cpu().numpy().copy()
                                for k,v in net.state_dict().items()}
            if epoch - chosen >= SETTINGS['patience']:
                break
        self.diagnostics = dict(history=history, selected=dict(
            frequency_seed=self.seed, frequencies=self.omega.shape[1],
            bandwidth=self.bandwidth, angular_frequency_std=1./self.bandwidth,
            parameters=sum(p.numel() for p in net.parameters()),
            best_epoch=chosen, epochs_run=epoch, validation_rmse=best))
        return self

    def predict(self, X):
        net = network(2*self.omega.shape[1])
        net.load_state_dict({k: torch.from_numpy(v) for k,v in self.weights.items()})
        pred = outputs(net.to(device()), self.encode(X)).cpu().numpy().astype(float)
        return pred*self.scale + self.center

