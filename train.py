import torch
from torch import nn

def dataset(n, seed):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n, 5, 2, generator=g) * 2 - 1
    v = torch.randn(n, 5, 2, generator=g) * 0.1
    d = p[:, None, :, :] - p[:, :, None, :]
    a = (d / (d.square().sum(-1, keepdim=True) + 0.1).pow(1.5)).sum(2)
    return torch.cat((p, v), -1), a

class InteractionNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.relation = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64))
        self.object = nn.Sequential(nn.Linear(68, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        d = x[:, None, :, :] - x[:, :, None, :]
        mask = ~torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        messages = self.relation(d) * mask[None, :, :, None]
        return self.object(torch.cat((x, messages.sum(2)), -1))

def main():
    torch.manual_seed(42)
    x, y = dataset(2048, 1)
    xt, yt = dataset(512, 2)
    models = {
        "interaction": InteractionNetwork(),
        "object_only": nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2)),
    }
    for name, model in models.items():
        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        for epoch in range(30):
            for idx in torch.randperm(len(x)).split(64):
                loss = (model(x[idx]) - y[idx]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            mse = (model(xt) - yt).square().mean().item()
        print(f"{name}: held-out acceleration MSE = {mse:.6f}")

if __name__ == "__main__":
    main()
