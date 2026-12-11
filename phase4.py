import torch
from torch import nn
from phase2 import dataset
from phase3 import acceleration, step
from train import InteractionNetwork

class PairForce(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(1,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x):
        p=x[...,:2]
        d=p[:,None,:,:]-p[:,:,None,:]
        return (d*self.net(d.square().sum(-1,keepdim=True))).sum(2)

def energy(x):
    p=x[...,:2]
    d=p[:,None,:,:]-p[:,:,None,:]
    mask=torch.triu(torch.ones(p.shape[1],p.shape[1],dtype=torch.bool),diagonal=1)
    return .5*x[...,2:].square().sum((1,2))-(d.square().sum(-1)+.1).rsqrt()[:,mask].sum(1)

def main():
    torch.set_num_threads(2)
    x,y=dataset(2048,1,5)
    for seed in (42,43,44):
        for name in ("interaction","pair_force","pair_rollout"):
            torch.manual_seed(seed)
            model=InteractionNetwork() if name=="interaction" else PairForce()
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            for epoch in range(40):
                for idx in torch.randperm(len(x)).split(64):
                    z=x[idx]
                    loss=(model(z)-y[idx]).square().mean()
                    if name=="pair_rollout":
                        a,b=z,z
                        for t in range(5):
                            a=step(a,model(a))
                            b=step(b,acceleration(b))
                            loss=loss+100*(a-b).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                for k in (5,10,15,20):
                    initial,_=dataset(128,400+k,k)
                    a,b=initial.clone(),initial.clone()
                    for t in range(1,51):
                        a=step(a,model(a))
                        b=step(b,acceleration(b))
                        if t in (10,25,50):
                            mse=(a[...,:2]-b[...,:2]).square().mean().item()
                            drift=(energy(a)-energy(initial)).abs().mean().item()
                            ref=(energy(b)-energy(initial)).abs().mean().item()
                            mom=(a[...,2:].sum(1)-initial[...,2:].sum(1)).norm(dim=-1).mean().item()
                            print(f"seed={seed} model={name} particles={k} horizon={t} mse={mse:.8f} energy_drift={drift:.6f} reference_drift={ref:.6f} momentum_drift={mom:.8f}")
if __name__=="__main__":
    main()
