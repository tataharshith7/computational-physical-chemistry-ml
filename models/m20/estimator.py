"""Single-target molecular GCN with portable NumPy weights."""
import numpy as np
import torch
from torch import nn
from .backend import device
from .graphs import WIDTH

SETTINGS = dict(hidden=48, layers=3, activation='SiLU', optimizer='AdamW',
                lr=0.002, weight_decay=0.0001, batch=128, epochs=80, patience=10)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        h = SETTINGS['hidden']
        self.embed = nn.Linear(WIDTH, h)
        self.layers = nn.ModuleList(nn.Linear(h, h) for _ in range(SETTINGS['layers']))
        self.head = nn.Sequential(nn.Linear(2*h, h), nn.SiLU(), nn.Linear(h, 1))
        self.act = nn.SiLU()

    def forward(self, x):
        nodes, adj = x[:, :, :WIDTH], x[:, :, WIDTH:]
        mask = nodes[:, :, :5].sum(-1, keepdim=True)
        h = self.act(self.embed(nodes)) * mask
        for layer in self.layers:
            h = h + self.act(layer(torch.bmm(adj, h))) * mask
        total = h.sum(1)
        return self.head(torch.cat((total, total/mask.sum(1)), dim=1))


@torch.no_grad()
def outputs(net, x):
    net.eval()
    return torch.cat([net(part).flatten() for part in x.split(256)])


class GCN:
    def __init__(self, seed):
        self.seed = seed

    def tensor(self, X):
        return torch.as_tensor(X, dtype=torch.float32, device=device())

    def fit(self, X, y, Xv, yv):
        dev = device()
        # Seed the CPU generator directly so CPU mode never needs XPU discovery.
        rng = torch.Generator().manual_seed(self.seed)
        torch.random.default_generator.manual_seed(self.seed)
        self.center = float(np.mean(y, dtype=np.float64))
        self.scale = float(np.std(y, dtype=np.float64)) or 1.
        x, xv = self.tensor(X), self.tensor(Xv)
        z = torch.as_tensor((y-self.center)/self.scale, dtype=torch.float32, device=dev)
        zv = torch.as_tensor((yv-self.center)/self.scale, dtype=torch.float32, device=dev)
        net = Network().to(dev)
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
            best_epoch=chosen, epochs_run=epoch, validation_rmse=best))
        return self

    def predict(self, X):
        net = Network()
        net.load_state_dict({k: torch.from_numpy(v) for k,v in self.weights.items()})
        pred = outputs(net.to(device()), self.tensor(X)).cpu().numpy().astype(float)
        return pred*self.scale + self.center

