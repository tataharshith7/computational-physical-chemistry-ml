"""Single-target ResNet with train-only scaling and portable NumPy weights."""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from .backend import device

SETTINGS = dict(width=106, bottleneck=48, blocks=2, activation='SiLU', optimizer='AdamW',
                lr=0.002, weight_decay=0.0001, batch=512, epochs=150, patience=15)


class ResidualBlock(nn.Module):
    def __init__(self, width, bottleneck):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Linear(width, bottleneck), nn.SiLU(), nn.Linear(bottleneck, width)
        )

    def forward(self, x):
        return x + self.branch(x)


def network(inputs):
    width = SETTINGS['width']
    return nn.Sequential(
        nn.Linear(inputs, width), nn.SiLU(),
        *(ResidualBlock(width, SETTINGS['bottleneck']) for _ in range(SETTINGS['blocks'])),
        nn.Linear(width, 1)
    )


@torch.no_grad()
def outputs(net, x):
    net.eval()
    return torch.cat([net(part).flatten() for part in x.split(4096)])


class ResNet:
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
            parameters=sum(p.numel() for p in net.parameters()),
            m16_parameters=(X.shape[1]+1)*128 + 129*64 + 65,
            best_epoch=chosen, epochs_run=epoch, validation_rmse=best))
        return self

    def predict(self, X):
        net = network(self.scaler.n_features_in_)
        net.load_state_dict({k: torch.from_numpy(v) for k,v in self.weights.items()})
        pred = outputs(net.to(device()), self.tensor(X)).cpu().numpy().astype(float)
        return pred*self.scale + self.center

