"""Follow-up: defer evaluation of nonlinear composition at matched scalar storage.
No new function samples are acquired after encoding. Tests use a new seed and grid.
"""
from common import np, write, errors, stats, timing
from functions import pair, value, Basis
from numpy.polynomial import chebyshev as ch


def apply(coeff, g):
    # Clenshaw for one shared outer map evaluated on multiple inner outputs.
    return ch.chebval(g, coeff)


def chain(x, code):
    for c in code:
        x = apply(c, x)
    return x


def run():
    coords = np.random.default_rng(3384).uniform(-1,1,513)
    rows = []
    for mode,amp,w in [("growth",.96,2.3),("contraction",.8,1.05),("stronger",.92,3.6)]:
        for depth in (5,10,20,50):
            for m in (8,12):
                inner = Basis(32)
                outer = Basis(m)
                # Per-function storage, no cross-function deduplication credited.
                total = 32 + m*depth
                flat = Basis(total)
                shift = .21*np.cos(np.arange(1,depth+1))
                code = [outer.inv @ (amp*np.sin(w*outer.x+s)) for s in shift]
                def reference(start):
                    for s in shift:
                        start = amp*np.sin(w*start+s)
                    return start
                for suite,seed in [("new_family",5341),("oscillatory",5342)]:
                    f,_ = pair(suite,128,seed)
                    target = reference(value(f,coords))
                    base = inner.encode(f)
                    # Favor the flat baseline: exact outer evaluations at all of its nodes.
                    final_values = reference(flat.encode(f))
                    flat_matrix = flat.inv.T @ ch.chebvander(coords,total-1).T
                    base_matrix = inner.inv.T @ ch.chebvander(coords,31).T
                    tests = {"flat":lambda: final_values @ flat_matrix,
                             "deferred":lambda: chain(base @ base_matrix,code)}
                    for method,decode in tests.items():
                        pred = decode()
                        us = timing(decode,loops=1,repeat=3)*1e6
                        rows.append(dict(mode=mode, suite=suite, depth=depth, outer_dim=m,
                                         scalars=total, method=method, decode_128_us=us,
                                         **stats(errors(pred,target))))
        print(mode,flush=True)
    write("deferred",rows)


if __name__ == '__main__':
    run()
