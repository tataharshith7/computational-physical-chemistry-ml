"""Single-target SIREN with train-only scaling and portable NumPy weights."""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .backend import device

SETTINGS = dict(hidden=[128, 64], activation='sin', optimizer='AdamW',
                first_omega=30., hidden_omega=1., grad_limit=5.,
                lr=0.0001, weight_decay=0., batch=512, epochs=150, patience=15)


class Sine(nn.Module):
    def __init__(self, omega):
        super().__init__()
        self.omega = omega

    def forward(self, x):
        return torch.sin(self.omega * x)


def network(width):
    layers = []
    for i, size in enumerate(SETTINGS['hidden']):
        omega = SETTINGS['hidden_omega' if i else 'first_omega']
        bound = (6 / width)**0.5 / omega if i else 1 / width
        layer = nn.Linear(width, size)
        nn.init.uniform_(layer.weight, -bound, bound)
        nn.init.uniform_(layer.bias, -bound, bound)
        layers.extend([layer, Sine(omega)])
        width = size
    head = nn.Linear(width, 1)
    bound = (6 / width)**0.5 / SETTINGS['hidden_omega']
    nn.init.uniform_(head.weight, -bound, bound)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


@torch.no_grad()
def outputs(net, x):
    net.eval()
    return torch.cat([net(part).flatten() for part in x.split(4096)])


class SIREN:
    def __init__(self, seed):
        self.seed = seed

    def tensor(self, X):
        return torch.as_tensor(self.scaler.transform(X), dtype=torch.float32, device=device())

    def fit(self, X, y, Xv, yv):
        dev = device()
        # Seed the CPU generator directly so CPU mode never needs XPU discovery.
        rng = torch.Generator().manual_seed(self.seed)
        torch.random.default_generator.manual_seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        self.center = float(np.mean(y, dtype=np.float64))
        self.scale = float(np.std(y, dtype=np.float64)) or 1.
        x, xv = self.tensor(X), self.tensor(Xv)
        z = torch.as_tensor((y-self.center)/self.scale, dtype=torch.float32, device=dev)
        zv = torch.as_tensor((yv-self.center)/self.scale, dtype=torch.float32, device=dev)
        net = network(X.shape[1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=SETTINGS['lr'],
                                weight_decay=SETTINGS['weight_decay'], foreach=False)
        best = float('inf')
        history = []
        for epoch in range(1, SETTINGS['epochs']+1):
            net.train()
            norms = []
            order = torch.randperm(len(x), generator=rng).to(dev)
            for ix in order.split(SETTINGS['batch']):
                opt.zero_grad(set_to_none=True)
                loss = (net(x[ix]).flatten() - z[ix]).square().mean()
                loss.backward()
                norm = nn.utils.clip_grad_norm_(net.parameters(), SETTINGS['grad_limit'],
                                                error_if_nonfinite=True, foreach=False)
                norms.append(norm.detach())
                opt.step()
            train = (outputs(net, x)-z).square().mean().sqrt().item()*self.scale
            val = (outputs(net, xv)-zv).square().mean().sqrt().item()*self.scale
            if not np.isfinite([train, val]).all():
                raise FloatingPointError('Nonfinite RMSE')
            values = torch.stack(norms).cpu().numpy()
            history.append(dict(epoch=epoch, train_rmse=train, validation_rmse=val,
                validation_change=val-history[-1]['validation_rmse'] if history else 0.,
                grad_mean=float(values.mean()), grad_max=float(values.max()),
                clipped_batches=int((values > SETTINGS['grad_limit']).sum())))
            if val < best:
                best, chosen = val, epoch
                self.weights = {k: v.detach().cpu().numpy().copy()
                                for k,v in net.state_dict().items()}
            if epoch - chosen >= SETTINGS['patience']:
                break
        self.diagnostics = dict(history=history, selected=dict(
            parameters=sum(p.numel() for p in net.parameters()),
            max_grad_norm=max(row['grad_max'] for row in history),
            clipped_batches=sum(row['clipped_batches'] for row in history),
            validation_increases=sum(row['validation_change'] > 0 for row in history),
            best_epoch=chosen, epochs_run=epoch, validation_rmse=best))
        return self

    def predict(self, X):
        net = network(self.scaler.n_features_in_)
        net.load_state_dict({k: torch.from_numpy(v) for k,v in self.weights.items()})
        pred = outputs(net.to(device()), self.tensor(X)).cpu().numpy().astype(float)
        return pred*self.scale + self.center
