"""Structured operators, system identification, consistency and long rollouts."""
from common import np, stats, write, timing, errors
from functions import pair, examples, evaluate, OPS, SUITES, Basis, GRID, value
from numpy.polynomial import chebyshev as ch


def fit_operators(b):
    n = len(b.x)
    f, g = pair("train", 4096, 902)
    a, y = b.encode(f), b.encode(g)
    t = examples(f, g, b.x)
    coef = np.linalg.lstsq(np.hstack((a, y)), t[:, 0], rcond=1e-10)[0]
    raw = np.linalg.lstsq(a, np.hstack([t[:, 6], t[:, 7]]), rcond=1e-10)[0]
    # Calibration set independent of all train/validation/test function draws.
    rng = np.random.default_rng(187)
    c = rng.normal(size=(4*n, n)) / np.sqrt(n)
    demo = c @ b.v.T
    d = ch.chebder(c, axis=1) @ b.v[:, :-1].T
    i = ch.chebint(c, axis=1, lbnd=0) @ ch.chebvander(b.x, n).T
    cal = np.linalg.lstsq(demo, np.hstack((d, i)), rcond=None)[0]
    return coef, raw, cal, np.linalg.cond(a), np.linalg.cond(demo)


def mobius(a, b):
    # Fixed scale, radius < 1 even for the largest admissible input.
    s = np.sqrt(a.shape[-1])
    u, v = a/s, b/s
    dot = (u*v).sum(1, keepdims=True)
    p, q = (u*u).sum(1, keepdims=True), (v*v).sum(1, keepdims=True)
    return s*((1+2*dot+q)*u+(1-p)*v)/(1+2*dot+p*q)


def truth_sets():
    for i, name in enumerate(SUITES):
        f, g = pair(name, 512, 920+i)
        yield name, f, g, examples(f, g, GRID)


def calibrated(b, pairset, rows, checks):
    n = len(b.x)
    add, raw, cal, cr, cc = fit_operators(b)
    for name, f, g, ref in pairset:
        a, v = b.encode(f), b.encode(g)
        z = b.predict(a, v)
        methods = dict(linear_add=(0, np.hstack((a, v)) @ add),
                       mobius_add=(0, mobius(a, v)),
                       smooth_D=(6, a @ raw[:, :n]), smooth_I=(7, a @ raw[:, n:]),
                       calibrated_D=(6, a @ cal[:, :n]), calibrated_I=(7, a @ cal[:, n:]))
        for label, (i, latent) in methods.items():
            rows.append(dict(model=label, suite=name, dim=n, op=OPS[i],
                             **stats(errors(b.decode(latent), ref[:, i]))))
        d, integ = cal[:, :n], cal[:, n:]
        h = np.roll(v, 1, axis=0)
        laws = {
            "commute_add": (a+v, v+a),
            "commute_mobius": (mobius(a, v), mobius(v, a)),
            "associate_add": ((a+v)+h, a+(v+h)),
            "distribute": (a*(v+h), a*v+a*h),
            "D_product": ((a*v) @ d, (a @ d)*v+a*(v @ d)),
            "D_chain": (z[:, 5] @ d, b.compose(a @ d, v)*(v @ d)),
            "DI": (a @ integ @ d, a),
            "ID": (a @ d @ integ, a-b.decode(a, np.array([0.]))),
            "compose_reverse_gap": (z[:, 5], b.compose(v, a))}
        for law, (left, right) in laws.items():
            checks.append(dict(law=law, suite=name, dim=n, cond_train=cr, cond_cal=cc,
                               **stats(errors(left, right))))


def few_shot(pairset):
    # A support set is a numerical description of an otherwise unknown pointwise op.
    # Solve for its weights ONCE; test only on disjoint functions.
    b = Basis(32)
    def library(u, v):
        return np.stack((np.ones_like(u), u, v, u*v, u*u, v*v), axis=-1)
    rng = np.random.default_rng(9841)
    x, y = rng.uniform(-.8, .8, size=(2, 64))
    rows = []
    for label, fun in [("unseen_square_diff", lambda u, v: (u-v)**2),
                       ("unseen_quadratic", lambda u, v: .2+.3*u*v+.4*v*v-.1*u),
                       ("outside_library_sin", lambda u, v: np.sin(4*u-v)),
                       ("outside_library_max", np.maximum)]:
        for shots in (0, 3, 6, 16, 64):
            # Zero-support comparison is identity on the first operand.
            coef = np.eye(6)[1] if not shots else np.linalg.lstsq(
                library(x[:shots], y[:shots]), fun(x[:shots], y[:shots]), rcond=None)[0]
            for name, f, g, _ in pairset:
                pred = library(b.encode(f), b.encode(g)) @ coef
                target = fun(value(f, GRID), value(g, GRID))
                rows.append(dict(operation=label, suite=name, shots=shots,
                                 **stats(errors(b.decode(pred), target))))
    write("operator_transfer", rows)


def adaptive(pairset):
    """No test labels. Read cached operand embeddings up to the selected order.
    Compare successive approximations at a separate, fixed control grid."""
    ctrl = np.random.default_rng(474).uniform(-1, 1, 41)
    bases = [Basis(n) for n in (16, 32, 64, 128)]
    out = []
    for name, f, g, ref in pairset:
        zs = [b.predict(b.encode(f), b.encode(g)) for b in bases]
        probes = [b.decode(z, ctrl) for b, z in zip(bases, zs)]
        for tol in (.01, .001):
            choice = np.full(ref.shape[:2], 3)
            for j in (3, 2, 1):
                choice[errors(probes[j-1], probes[j]) <= tol] = j
            unresolved = (choice == 3) & (errors(probes[2], probes[3]) > tol)
            pred = np.empty_like(ref)
            for j, b in enumerate(bases):
                mask = choice == j
                if mask.any():
                    pred[mask] = b.decode(zs[j][mask])
            for i, op in enumerate(OPS):
                idx = choice[:, i]
                e = errors(pred[:, i], ref[:, i])
                out.append(dict(suite=name, op=op, tolerance=tol,
                                mean_selected=np.mean(np.array([16, 32, 64, 128])[idx]),
                                count32=sum(idx == 1), count64=sum(idx == 2),
                                count128=sum(idx == 3), flagged=sum(unresolved[:, i]),
                                missed=sum((~unresolved[:, i]) & (e > .01)), **stats(e)))
    write("resolution", out)


def rollout():
    rows = []
    f, _ = pair("new_family", 128, 117)
    for n in (16, 32, 64, 128):
        b = Basis(n)
        _, _, fitted, _, _ = fit_operators(b)
        di = fitted[:, n:] @ fitted[:, :n]
        for mode in ("contraction", "frequency_growth", "DI_cycle"):
            a = b.encode(f)
            exact = value(f, GRID)
            for step in range(1, 51):
                if mode == "DI_cycle":
                    a = a @ di
                else:
                    amp, w = (.8, 1.05) if mode == "contraction" else (.96, 2.3)
                    # An independent outer function is encoded once per step.
                    outer = amp*np.sin(w*b.x[None, :]+.21*np.cos(step))
                    a = b.compose(np.repeat(outer, len(a), axis=0), a)
                    exact = amp*np.sin(w*exact+.21*np.cos(step))
                if step in (1, 2, 5, 10, 20, 50):
                    rows.append(dict(mode=mode, dim=n, steps=step,
                                     operations=step*(2 if mode == "DI_cycle" else 1),
                                     **stats(errors(b.decode(a), exact))))
    write("rollout", rows)


def speed():
    out = []
    for n in (16, 32, 64):
        b = Basis(n)
        for size in (1, 256, 1024):
            f, g = pair("fresh", size, 181)
            a, v = b.encode(f), b.encode(g)
            pre = timing(lambda: (b.encode(f), b.encode(g)))
            for op, latent, direct in [
                ("add", lambda: a+v, lambda: b.encode(f)+b.encode(g)),
                ("multiply", lambda: a*v, lambda: b.encode(f)*b.encode(g)),
                ("D", lambda: a @ b.d, lambda: value(f, b.x, "D")),
                ("compose", lambda: b.compose(a, v), lambda: value(f, b.encode(g)))]:
                t = timing(latent)
                r = timing(direct)
                out.append(dict(dim=n, pairs=size, op=op, setup_us=pre*1e6,
                                cached_us=t*1e6, direct_us=r*1e6, warm_ratio=r/t,
                                cold_ratio=r/(t+pre), reuse10_ratio=10*r/(10*t+pre),
                                worst_node_nrmse=max(errors(latent(), direct()))))
    write("timing", out)


if __name__ == "__main__":
    suites = list(truth_sets())
    rows, comp, checks = [], [], []
    for n in (8, 16, 32, 64, 128):
        b = Basis(n)
        for name, f, g, ref in suites:
            z = b.predict(b.encode(f), b.encode(g))
            evaluate(rows, "spectral", name, 0, b.decode(z), ref, dim=n)
        calibrated(b, suites, comp, checks)
    write("spectral", rows)
    write("identification", comp)
    write("laws", checks)
    few_shot(suites)
    adaptive(suites)
    rollout()
    speed()
