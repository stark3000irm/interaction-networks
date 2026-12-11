import torch
from torch import nn
from statistics import mean, stdev
from train import InteractionNetwork

def dataset(n, seed, particles):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(n, particles, 2, generator=g)*2-1
    v = torch.randn(n, particles, 2, generator=g)*0.1
    d = p[:,None,:,:]-p[:,:,None,:]
    a = (d/(d.square().sum(-1,keepdim=True)+0.1).pow(1.5)).sum(2)
    return torch.cat((p,v),-1), a

def main():
    torch.set_num_threads(2)
    x,y = dataset(2048,1,5)
    tests = {k:dataset(512,100+k,k) for k in (3,5,7)}
    scores = {}
    for seed in (42,43,44):
        for name in ("interaction","object_only"):
            torch.manual_seed(seed)
            model = InteractionNetwork() if name=="interaction" else nn.Sequential(nn.Linear(4,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))
            opt = torch.optim.Adam(model.parameters(),lr=.001)
            for epoch in range(30):
                for idx in torch.randperm(len(x)).split(64):
                    loss = (model(x[idx])-y[idx]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                if (epoch+1)%5==0:
                    with torch.no_grad():
                        a,b=tests[5]
                        print(f"seed={seed} model={name} epoch={epoch+1} test_mse={(model(a)-b).square().mean().item():.6f}")
            with torch.no_grad():
                for k,(a,b) in tests.items():
                    mse=(model(a)-b).square().mean().item()
                    scores.setdefault((name,k),[]).append(mse)
    for (name,k),values in scores.items():
        print(f"{name} particles={k} mean_mse={mean(values):.6f} sd={stdev(values):.6f} n=3")

if __name__=="__main__":
    main()
