"""Symbolic annotations. This is a small declarative vocabulary, never evaluated."""
from papers import save

# Real-valued scalar x for activations. Architecture-level entries are schematic.
EXPRESSIONS = {
    "tanh": ("symmetric","tanh(x)"),
    "relu": ("rectifier","max(x,0)"),
    "softplus": ("smooth","log(1+exp(x))"),
    "gelu": ("cdf_gate","x*Phi(x)"),
    "silu": ("logistic_gate","x*sigmoid(x)"),
    "mish": ("softplus_gate","x*tanh(log(1+exp(x)))"),
    "swish_beta": ("logistic_gate","x*sigmoid(beta*x)"),
    "sgelu": ("saturation","max(gelu(x),x)"),
    "ssilu": ("saturation","max(silu(x),x)"),
    "smish": ("saturation","max(mish(x),x)"),
    "xgelu": ("cdf_gate","x*((1+2*alpha)*Phi(x)-alpha)"),
    "meta_acon": ("conditional_gate","(p1-p2)*x*sigmoid(G(X)*(p1-p2)*x)+p2*x"),
    "patch": ("forecast_backbone","PatchTST(X)"),
    "patch_frozen": ("forecast_backbone","PatchTST(X, temporal_extractor=frozen_random)"),
    "rlinear": ("forecast_backbone","RevIN_inverse(affine(RevIN(X)))"),
    "mse": ("loss_space","mean((yhat-y)^2)"),
    "window_mse": ("loss_space","mean(((yhat-mu_X)/s_X-(y-mu_X)/s_X)^2)")
}
for name in ("relu","gelu","silu"):
    EXPRESSIONS["ff_"+name] = ("ffn",name+"(X@W)@W2")
    EXPRESSIONS["gl_"+name] = ("gated_ffn","("+name+"(X@W)*(X@V))@W2")


def export():
    save("formulas",[dict(formula=k,family=f,expression=e) for k,(f,e) in EXPRESSIONS.items()])
