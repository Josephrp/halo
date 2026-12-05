import torch
from task import input_t, output_t

TEST_DEVICE = "cuda"


def generate_input(seq: int,  head_dim: int, seed: int):
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    gen = torch.Generator(device=TEST_DEVICE)
    gen.manual_seed(seed)
    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    k = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    v = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=torch.float32, generator=gen)
    return q, k, v
    return (q, k, v)


def ref_kernel(data):
    q, k, v = data
    seq, head_dim = q.shape
    scores = (q @ k.T) / (head_dim ** 0.5)
    return torch.softmax(scores, dim=-1) @ v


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
