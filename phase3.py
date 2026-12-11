import torch
from torch import nn
from phase2 import dataset
from train import InteractionNetwork

def acceleration(x):
    p=x[...,:2]
    d=p[:,None,:,:]-p[:,:,None,:]
    return (d/(d.square().sum(-1,keepdim=True)+.1).pow(1.5)).sum(2)

def step(x,a):
    v=x[...,2:]+.01*a
    return torch.cat((x[...,:2]+.01*v,v),-1)

def main():
    torch.set_num_threads(2)
    x,y=dataset(2048,1,5)
    for seed in (42,43,44):
        for name in ("interaction","object_only"):
            torch.manual_seed(seed)
            model=InteractionNetwork() if name=="interaction" else nn.Sequential(nn.Linear(4,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,2))
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            for epoch in range(30):
                for idx in torch.randperm(len(x)).split(64):
                    loss=(model(x[idx])-y[idx]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                for k in (5,7,10):
                    truth,_=dataset(256,300+k,k)
                    pred=truth.clone()
                    for t in range(1,51):
                        truth=step(truth,acceleration(truth))
                        pred=step(pred,model(pred))
                        if t in (10,25,50):
                            print(f"seed={seed} model={name} particles={k} horizon={t} position_mse={(pred[...,:2]-truth[...,:2]).square().mean().item():.8f}")
if __name__=="__main__":
    main()
