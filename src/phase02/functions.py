"""Bounded analytic function families and frozen Chebyshev representation."""
from common import np, errors, stats
from numpy.polynomial import chebyshev as ch
from scipy.special import erf

OPS = ("add", "sub", "mul", "div_shift", "square", "compose", "D", "I")
SUITES = ("fresh", "unseen_pair", "new_family", "oscillatory")
GRID = np.random.default_rng(82311).uniform(-1, 1, 257)


def nodes(n):
    return np.cos(np.pi * (np.arange(n) + .5) / n)


def sample(rng, n, family):
    a, b, c, p = rng.random((4, n, 1))
    return family, np.where(family == 6, 8 + 14*a, .45 + 3.55*a), 2*b-1, .28*c-.14, .18*p-.09


def pair(suite, n, seed):
    rng = np.random.default_rng(seed)
    # Only the four diagonal pairs are used in training.
    i = np.arange(n)[:, None] % 4
    j = i if suite in ("train", "valid", "fresh") else (i+1) % 4
    if suite == "new_family":
        i, j = 4+i % 2, 5-i % 2
    if suite == "oscillatory":
        i = np.full_like(i, 6)
    return sample(rng, n, i), sample(rng, n, j)


def value(f, x, action="value"):
    """Return f, df/dx, or integral from zero. |f| <= .81 on [-1,1]."""
    kind, a, b, c, p = f
    x = np.broadcast_to(x, (len(a), x.shape[-1]))
    out = np.empty_like(x)
    for k in np.unique(kind):
        m = kind[:, 0] == k
        w, u, r, s = [param[m] for param in (a, b, c, p)]
        v = x[m]
        t = w*v + u
        if k in (0, 6):
            base, grad, area = np.sin(t), np.cos(t), np.cos(u)-np.cos(t)
        elif k == 1:
            base, grad, area = np.cos(t), -np.sin(t), np.sin(t)-np.sin(u)
        elif k == 2:
            base = np.tanh(t)
            grad, area = 1-base**2, np.log(np.cosh(t)/np.cosh(u))
        elif k == 3:
            base = np.exp(t-w-1)
            grad, area = base, base-np.exp(u-w-1)
        elif k == 4:
            base = 1/(1+t*t)
            grad, area = -2*t*base**2, np.arctan(t)-np.arctan(u)
        elif k == 5:
            base, grad = erf(t), 2*np.exp(-t*t)/np.sqrt(np.pi)
            area = t*base-u*erf(u)+(np.exp(-t*t)-np.exp(-u*u))/np.sqrt(np.pi)
        else:
            raise ValueError(k)
        if action == "D":
            out[m] = .58*w*grad + r
        elif action == "I":
            out[m] = .58*area/w + .5*r*v*v + s*v
        else:
            out[m] = .58*base + r*v + s
    return out


def examples(f, g, x):
    a, b = value(f, x), value(g, x)
    return np.stack((a+b, a-b, a*b, a/(1.2+b), a*a, value(f, b),
                     value(f, x, "D"), value(f, x, "I")), axis=1)


class Basis:
    """Coordinates are nodal values. Matrix columns encode Chebyshev polynomials."""
    def __init__(self, n):
        self.x = nodes(n)
        self.v = ch.chebvander(self.x, n-1)
        self.inv = np.linalg.inv(self.v)
        eye = np.eye(n)
        self.d = self.inv.T @ ch.chebder(eye).T @ self.v[:, :-1].T
        self.i = self.inv.T @ ch.chebint(eye, lbnd=0).T @ ch.chebvander(self.x, n).T

    def encode(self, f):
        return value(f, self.x)

    def decode(self, z, x=GRID):
        return z @ (self.inv.T @ ch.chebvander(x, len(self.x)-1).T)

    def compose(self, z, g):
        if np.max(np.abs(g)) > 1+1e-10:
            raise ValueError("inner map outside [-1,1]")
        coefs = z @ self.inv.T
        b1 = b2 = 0.
        for j in range(len(self.x)-1, 0, -1):
            b1, b2 = 2*g*b1 - b2 + coefs[:, j:j+1], b1
        return coefs[:, :1] + g*b1 - b2

    def predict(self, a, b):
        return np.stack((a+b, a-b, a*b, a/(1.2+b), a*a, self.compose(a, b),
                         a @ self.d, a @ self.i), axis=1)


def evaluate(out, name, suite, seed, y, truth, **extra):
    for i, op in enumerate(OPS):
        out.append(dict(model=name, suite=suite, seed=seed, op=op, **extra,
                        **stats(errors(y[:, i], truth[:, i]))))
