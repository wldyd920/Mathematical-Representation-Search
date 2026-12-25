"""Compare separate MLPs, shared operation codes and algebra constraints on CPU."""
from common import np, write, SEEDS, timing
from functions import Basis, OPS, SUITES, GRID, examples, pair, evaluate
import copy
import time
import torch
from torch import nn

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
B = Basis(32)


class Net(nn.Module):
    def __init__(self, shared):
        super().__init__()
        self.shared = shared
        h = 128 if shared else 36
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(72 if shared else 64, h), nn.SiLU(),
                          nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 32))
            for _ in range(1 if shared else 8)])
        self.register_buffer('codes', torch.eye(8))

    def forward(self, a, b, k):
        if isinstance(k, int):
            k = torch.full((len(a),), k, dtype=torch.long)
        # D, I and square cannot see the unused second operand.
        x = torch.cat([a, b*((k < 4) | (k == 5))[:, None]], 1)
        if self.shared:
            return self.blocks[0](torch.cat([x, self.codes[k]], 1))
        y = torch.empty_like(a)
        for j in torch.unique(k).tolist():
            m = k == j
            y[m] = self.blocks[j](x[m])
        return y


def data(name, n, seed):
    f, g = pair(name, n, seed)
    return tuple(torch.from_numpy(x).float() for x in
                 (B.encode(f), B.encode(g), examples(f, g, B.x)))


def all_ops(net, a, b):
    return torch.stack([net(a, b, k) for k in range(8)], 1)


def penalty(net, a, b):
    c = b.roll(1, 0)
    add = net(a, b, 0)
    mul = net(a, b, 2)
    comm = (add-net(b, a, 0)).square().mean()+(mul-net(b, a, 2)).square().mean()
    # Keep associativity inputs bounded. Derivative consistency uses no analytic labels.
    u, v = a*.5, b*.5
    assoc = net(net(u, v, 0), c*.5, 0)-net(u, net(v, c*.5, 0), 0)
    diff = net(net(a, b, 7), b, 6)-a
    return comm+assoc.square().mean()+diff.square().mean()


def run():
    start = time.perf_counter()
    a, b, labels = data("train", 100000, 900)
    va, vb, vy = data("valid", 1024, 901)
    scale = labels.square().mean((0, 2)).sqrt().clamp_min(.05)
    tests = {}
    for i, suite in enumerate(SUITES):
        f, g = pair(suite, 512, 920+i)
        tests[suite] = (torch.tensor(B.encode(f)).float(), torch.tensor(B.encode(g)).float(),
                        examples(f, g, GRID))
    rows, scores = [], []
    for seed in SEEDS:
        for method in ["shared", "shared_laws", "separate"]:
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(1000+seed)
            net = Net(method != "separate")
            npar = sum(p.numel() for p in net.parameters())
            optim = torch.optim.AdamW(net.parameters(), lr=.003)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, 24, eta_min=.0003)
            best = float("inf")
            t0 = time.perf_counter()
            for epoch in range(24):
                # Every example receives all eight operations once per eight epochs.
                for ids in torch.randperm(len(a), generator=gen).split(1024):
                    k = (ids//4 + epoch) % 8
                    x, y = a[ids], b[ids]
                    pred = net(x, y, k)
                    loss = ((pred-labels[ids, k])/scale[k, None]).square().mean()
                    if method == "shared_laws":
                        loss = loss + .12*penalty(net, x[:96], y[:96])
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    optim.step()
                sched.step()
                with torch.no_grad():
                    valid = (((all_ops(net, va, vb)-vy)/scale[None, :, None])**2).mean().item()
                if valid < best:
                    best, saved, epoch0 = valid, copy.deepcopy(net.state_dict()), epoch+1
            net.load_state_dict(saved)
            net.eval()
            duration = time.perf_counter()-t0
            with torch.no_grad():
                for case, (x, y, truth) in tests.items():
                    z = all_ops(net, x, y).double().numpy()
                    evaluate(rows, method, case, seed, B.decode(z), truth, dim=32)
                law = penalty(net, va, vb).item()
                latency = timing(lambda: net(va, vb, 0))*1e6
            scores.append(dict(seed=seed, model=method, parameters=npar, epoch=epoch0,
                               validation_mse=best, law_loss=law, training_s=duration,
                               add_1024_us=latency))
            print(scores[-1], 'elapsed', round(time.perf_counter()-start, 1), flush=True)
            write("neural", rows)
            write("learning", scores)


if __name__ == "__main__":
    run()
