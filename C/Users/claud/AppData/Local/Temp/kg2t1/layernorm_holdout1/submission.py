import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(size: int,  eps: float, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    x = torch.randn(size, device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    w = torch.rand(size, device=TEST_DEVICE, dtype=torch.float32, generator=gen) + 0.5
    b = torch.randn(size, device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    return x, w, b, eps
    return (x, w, b, eps)


def ref_kernel(data):
    x, w, b, eps = data
    mu = x.mean()
    var = x.var(unbiased=False)
    return (x - mu) / torch.sqrt(var + eps) * w + b


def check_implementation(custom_kernel, test):
    data = generate_input(**test)
    ref = ref_kernel(data)
    out = custom_kernel(data)
    if isinstance(ref, tuple):
        if not (isinstance(out, tuple) and len(out) == len(ref)):
            return False
        return all(
            o.shape == r.shape and torch.allclose(o, r, atol=1e-3, rtol=1e-3)
            for o, r in zip(out, ref)
        )
    if not hasattr(out, "shape") or out.shape != ref.shape:
        return False  # allclose broadcasts; a wrong-shaped output must not pass
    return torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def custom_kernel(data):
    return ref_kernel(data)
