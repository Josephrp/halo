"""Fresh-instance kernel problem generator: real workload *specs*, randomized instances.







Anti-memorization design: the workload families below are modeled on real GPU-Mode /



Popcorn kernels (softmax, layernorm, gelu, attention head, matmul, reductions), but every



instance randomizes shapes (log-uniform up to 2^24), dtypes, and operator parameters from a



per-case seed, so no two instances — and no train/eval item — are duplicates of any public



problem. Train and holdout reserve whole spec families (``--holdout-families``).







Output format is identical to ``kernelgen`` (task.yml + reference.py + task.py +



prompt.txt + submission.py + manifest.json + <split>.jsonl), so ``KernelEnvironment``



grades it unmodified. Pure stdlib + PyYAML, so it runs on a host without torch.



"""







from __future__ import annotations







import argparse



import json



import random



import re



import sys



from pathlib import Path







import yaml







from competition.kernelgen import PROMPT_TEMPLATE, REFERENCE_TEMPLATE







# Each spec: gen_body/ret/ref_body are format templates over the sampled params.



# sizes: (log2_min, log2_max) — real kernel grids go up to 2^24.



SPECS: dict[str, dict] = {



    "softmax_rows": {



        "args": "size: int, dim: int, seed: int",



        "sizes": (10, 12),  # square matrix: 2^24 x 2^24 would not fit; cap at 4096^2



        "dtypes": ["float32", "float64"],



        "dims": [0, 1],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((size, size), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, dim",



        "ret": "(x, dim)",



        "ref_body": "    x, dim = data\n    return torch.softmax(x, dim=dim)",



        "description": "Row/column softmax of a square matrix.",



    },



    "layernorm": {



        "args": "size: int, eps: float, seed: int",



        "sizes": (10, 24),



        "dtypes": ["float32", "float64"],



        "eps_choices": [1e-5, 1e-6, 1e-3],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.rand(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) + 0.5\n    b = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, w, b, eps",



        "ret": "(x, w, b, eps)",



        "ref_body": "    x, w, b, eps = data\n    mu = x.mean()\n    var = x.var(unbiased=False)\n    return (x - mu) / torch.sqrt(var + eps) * w + b",



        "description": "Layer normalization over a vector with learned weight and bias.",



    },



    "gelu_activation": {



        "args": "size: int, approximate: str, seed: int",



        "sizes": (10, 24),



        "dtypes": ["float32", "float64"],



        "approximate_choices": ["none", "tanh"],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 3\n    return x, approximate",



        "ret": "(x, approximate)",



        "ref_body": "    x, approximate = data\n    return torch.nn.functional.gelu(x, approximate=approximate)",



        "description": "GELU activation (exact or tanh approximation) on a vector.",



    },



    "matmul_tiled": {



        "args": "m: int, n: int, k: int, seed: int",



        "sizes": (5, 11),



        "dtypes": ["float32", "float64", "bfloat16", "float16"],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    a = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    b = torch.randn((k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return a, b",



        "ret": "(a, b)",



        "ref_body": "    a, b = data\n    return a @ b",



        "description": "Matrix multiply of two random matrices.",



    },



    "attention_head": {



        "args": "seq: int, head_dim: int, seed: int",



        "sizes": (6, 12),



        "dims": (16, 32, 64, 128),



        "dtypes": ["float32", "bfloat16"],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    k = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    v = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return q, k, v",



        "ret": "(q, k, v)",



        "ref_body": "    q, k, v = data\n    seq, head_dim = q.shape\n    scores = (q @ k.T) / (head_dim ** 0.5)\n    return torch.softmax(scores, dim=-1) @ v",



        "description": "Single-head scaled dot-product attention.",



    },



    "sum_reduce_2d": {



        "args": "rows: int, cols: int, dim: int, seed: int",



        "sizes": (8, 12),  # rows*cols stays <= 2^24



        "dtypes": ["float32", "float64"],



        "dims": [0, 1],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, dim",



        "ret": "(x, dim)",



        "ref_body": "    x, dim = data\n    return x.sum(dim=dim)",



        "description": "Sum reduction of a matrix along one dimension.",



    },



    "rmsnorm": {



        "args": "size: int, eps: float, seed: int",



        "sizes": (10, 24),



        "dtypes": ["float32", "float64"],



        "eps_choices": [1e-5, 1e-6, 1e-3],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.rand(size, device=TEST_DEVICE, dtype=DTYPE, generator=gen) + 0.5\n    return x, w, eps",



        "ret": "(x, w, eps)",



        "ref_body": "    x, w, eps = data\n    return x / torch.sqrt(torch.mean(x * x) + eps) * w",



        "description": "RMS normalization of a vector (the norm used by gpt-oss): x / sqrt(mean(x^2) + eps) * w.",



    },



    "swiglu_activation": {



        "args": "rows: int, cols: int, seed: int",



        "sizes": (8, 12),



        "dtypes": ["float32"],



        "dims": [0, 1],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    a = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    b = torch.randn((rows, cols), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return a, b",



        "ret": "(a, b)",



        "ref_body": "    a, b = data\n    return torch.nn.functional.silu(a) * b",



        "description": "SwiGLU gating of two matrices (the gpt-oss MLP gate): silu(a) * b elementwise.",



    },



    "rope_apply": {



        "args": "seq: int, head_dim: int, seed: int",



        "sizes": (6, 11),



        "dims": (32, 64, 128),



        "dtypes": ["float32"],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    k = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return q, k",



        "ret": "(q, k)",



        "ref_body": "    q, k = data\n    seq, head_dim = q.shape\n    theta = 150000.0\n    pos = torch.arange(seq, device=q.device, dtype=DTYPE)\n    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=DTYPE) / head_dim))\n    freqs = torch.outer(pos, inv_freq)\n    emb = torch.cat((freqs, freqs), dim=-1)\n    cos = emb.cos()\n    sin = emb.sin()\n    def rot(t):\n        h = head_dim // 2\n        t1, t2 = t[..., :h], t[..., h:]\n        return torch.cat((-t2, t1), dim=-1)\n    return q * cos + rot(q) * sin, k * cos + rot(k) * sin",



        "description": "Apply rotary position embeddings (theta=150000, as in gpt-oss) to q and k of shape (seq, head_dim).",



    },



    "moe_grouped_matmul": {



        "args": "e: int, m: int, n: int, k: int, seed: int",



        "sizes": (5, 10),



        "dtypes": ["float32"],



        "e_choices": [4, 8, 16, 32],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((e, m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.randn((e, k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, w",



        "ret": "(x, w)",



        "ref_body": "    x, w = data\n    return torch.bmm(x, w)",



        "description": "Grouped batched GEMM over MoE experts (gpt-oss style): x (e, m, k) @ w (e, k, n) -> (e, m, n).",



    },



    "mxfp4_dequant_matmul": {



        "args": "m: int, k: int, n: int, seed: int",



        "sizes": (5, 10),



        "dtypes": ["float32"],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    kb = k // 32\n    blocks = torch.randint(0, 16, (kb, n, 16), device=TEST_DEVICE, generator=gen).to(torch.uint8)\n    scales = torch.randint(0, 256, (kb, n), device=TEST_DEVICE, generator=gen).to(torch.uint8)\n    return x, blocks, scales",



        "ret": "(x, blocks, scales)",



        "ref_body": "    x, blocks, scales = data\n    k = x.shape[1]\n    kb = k // 32\n    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=x.device, dtype=x.dtype)\n    b = blocks[:kb].to(torch.long)\n    s = scales[:kb].to(torch.long)\n    sign = torch.where((s & 0x80) != 0, -1.0, 1.0)\n    exp = (s >> 3) & 0xF\n    man = s & 0x7\n    scale = torch.where(exp == 0, (man / 8.0) * (2.0 ** -6), (1.0 + man / 8.0) * (2.0 ** (exp - 7))) * sign\n    w = (e2m1[b] * scale.unsqueeze(-1)).permute(0, 2, 1).reshape(kb * 32, -1)\n    return x[:, : kb * 32] @ w",



        "description": "Dequantize an MXFP4 weight (uint8 e2m1 blocks of 16 + uint8 e4m3 scales, groups of 32 along k; gpt-oss MoE format) and compute x @ W.",



    },



    "sliding_window_attention": {



        "args": "seq: int, head_dim: int, seed: int",



        "sizes": (6, 11),



        "dims": (32, 64, 128),



        "dtypes": ["float32"],



        "gen_body": "    gen = torch.Generator(device=TEST_DEVICE)\n    gen.manual_seed(seed)\n    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    k = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    v = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return q, k, v",



        "ret": "(q, k, v)",



        "ref_body": "    q, k, v = data\n    seq, head_dim = q.shape\n    scores = (q @ k.T) / (head_dim ** 0.5)\n    i = torch.arange(seq, device=q.device).unsqueeze(1)\n    j = torch.arange(seq, device=q.device).unsqueeze(0)\n    window = (i - j) <= 128\n    causal = j <= i\n    scores = scores.masked_fill(~(window & causal), float('-inf'))\n    return torch.softmax(scores, dim=-1) @ v",



        "description": "Single-head causal attention with a sliding window of 128 (gpt-oss sliding-window layers).",



    },



    "int4_block_dequant_matmul": {

        "args": "m: int, n: int, k: int, bits: int, block: int, pin: int, seed: int",

        "sizes": (5, 10),

        "dtypes": ["float32", "bfloat16"],

        "choices": {"bits": [2, 3, 4, 8], "block": [32, 64, 128], "pin": [0, 1]},

        "gen_body": "    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    block = min(block, k)\n    levels = 2 ** (bits - 1)\n    codes = torch.randint(-levels, levels, (k, n), device=TEST_DEVICE, generator=gen).to(torch.int8)\n    scales = torch.rand((k // block, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    return x, codes, scales, bits, block, pin",

        "ret": "(x, codes, scales, bits, block, pin)",

        "ref_body": "    x, codes, scales, bits, block, pin = data\n    k = x.shape[1]\n    k2 = (k // block) * block\n    kb = k2 // block\n    levels = 2 ** (bits - 1)\n    c = codes[:k2].to(x.dtype)\n    if pin:\n        c = torch.clamp(c, -levels + 1, levels - 2)\n    w = (c.reshape(kb, block, -1) * scales[:kb].unsqueeze(1)).reshape(k2, -1)\n    return x[:, :k2] @ w",

        "description": "Dequantize a block-quantized weight (int8 codes + fp32 per-block-row scales, our ws int{bits}/block{block} format with pinning) and compute x @ W.",

    },

    "ternary_dequant_matmul": {

        "args": "m: int, n: int, k: int, block: int, seed: int",

        "sizes": (5, 10),

        "dtypes": ["float32", "bfloat16"],

        "choices": {"block": [32, 64, 128]},

        "gen_body": "    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    block = min(block, k)\n    codes = torch.randint(-1, 2, (k, n), device=TEST_DEVICE, generator=gen).to(torch.int8)\n    scales = torch.rand((k // block, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    return x, codes, scales, block",

        "ret": "(x, codes, scales, block)",

        "ref_body": "    x, codes, scales, block = data\n    k = x.shape[1]\n    k2 = (k // block) * block\n    kb = k2 // block\n    w = (codes[:k2].to(x.dtype).reshape(kb, block, -1) * scales[:kb].unsqueeze(1)).reshape(k2, -1)\n    return x[:, :k2] @ w",

        "description": "LittleBit-style 1.58-bit weight: codes in {-1,0,1} with per-block-row fp32 scales; dequantize and compute x @ W.",

    },

    "packed_int4_matmul": {

        "args": "m: int, n: int, k: int, block: int, seed: int",

        "sizes": (5, 10),

        "dtypes": ["float32", "bfloat16"],

        "choices": {"block": [32, 64, 128]},

        "gen_body": "    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    block = min(block, k)\n    packed = torch.randint(0, 256, (k // 2, n), device=TEST_DEVICE, generator=gen).to(torch.uint8)\n    scales = torch.rand((k // block, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    return x, packed, scales, block",

        "ret": "(x, packed, scales, block)",

        "ref_body": "    x, packed, scales, block = data\n    k = x.shape[1]\n    k2 = (k // block) * block\n    kb = k2 // block\n    p = packed[: k2 // 2]\n    hi = (p >> 4).to(x.dtype) - 8.0\n    lo = (p & 0xF).to(x.dtype) - 8.0\n    w = torch.stack((hi, lo), dim=2).reshape(k2, -1)\n    w = (w.reshape(kb, block, -1) * scales[:kb].unsqueeze(1)).reshape(k2, -1)\n    return x[:, :k2] @ w",

        "description": "4-bit codes packed two-per-uint8 (high nibble = even k, low = odd k; real byte savings) + per-block-row fp32 scales; unpack, dequantize, compute x @ W.",

    },

    "activation_quant_matmul": {

        "args": "m: int, n: int, k: int, seed: int",

        "sizes": (5, 10),

        "dtypes": ["float32", "bfloat16"],

        "gen_body": "    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    w = torch.randn((k, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    return x, w",

        "ret": "(x, w)",

        "ref_body": "    x, w = data\n    s = torch.clamp(x.abs().max(dim=1, keepdim=True).values / 127.0, min=1e-8)\n    xq = torch.clamp(torch.round(x / s), -127, 127)\n    return (xq * s) @ w",

        "description": "INT8 activation-quantized GEMM: fake-quantize x per row (amax/127 scale) then compute x_dequant @ W.",

    },

    "quant_mlp_two_layer": {

        "args": "m: int, n: int, k: int, block: int, seed: int",

        "sizes": (5, 10),

        "dtypes": ["float32", "bfloat16"],

        "choices": {"block": [32, 64, 128]},

        "gen_body": "    x = torch.randn((m, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    block = min(block, k, n)\n    c1 = torch.randint(-8, 8, (k, n), device=TEST_DEVICE, generator=gen).to(torch.int8)\n    s1 = torch.rand((k // block, n), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    c2 = torch.randint(-8, 8, (n, k), device=TEST_DEVICE, generator=gen).to(torch.int8)\n    s2 = torch.rand((n // block, k), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    return x, c1, s1, c2, s2, block",

        "ret": "(x, c1, s1, c2, s2, block)",

        "ref_body": "    x, c1, s1, c2, s2, block = data\n    k = x.shape[1]\n    n = c1.shape[1]\n    k2 = (k // block) * block\n    n2 = (n // block) * block\n    w1 = (c1[:k2].to(x.dtype).reshape(k2 // block, block, n) * s1[: k2 // block].unsqueeze(1)).reshape(k2, n)\n    w2 = (c2[:n2].to(x.dtype).reshape(n2 // block, block, k) * s2[: n2 // block].unsqueeze(1)).reshape(n2, k)\n    a = torch.nn.functional.silu(x[:, :k2] @ w1)[:, :n2]\n    return a @ w2",

        "description": "Two-layer MLP with both weights block-quantized (int4 codes + per-block-row fp32 scales): silu(x @ W1_dequant) @ W2_dequant.",

    },

    "quant_kv_attention": {

        "args": "seq: int, head_dim: int, block: int, seed: int",

        "sizes": (6, 11),

        "dims": (32, 64, 128),

        "dtypes": ["float32"],

        "choices": {"block": [16, 32, 64]},

        "gen_body": "    q = torch.randn((seq, head_dim), device=TEST_DEVICE, dtype=DTYPE, generator=gen)\n    block = min(block, seq)\n    kc = torch.randint(-8, 8, (seq, head_dim), device=TEST_DEVICE, generator=gen).to(torch.int8)\n    ks = torch.rand((seq // block, 1), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    vc = torch.randint(-8, 8, (seq, head_dim), device=TEST_DEVICE, generator=gen).to(torch.int8)\n    vs = torch.rand((seq // block, 1), device=TEST_DEVICE, dtype=DTYPE, generator=gen) * 0.02 + 0.001\n    return q, kc, ks, vc, vs, block",

        "ret": "(q, kc, ks, vc, vs, block)",

        "ref_body": "    q, kc, ks, vc, vs, block = data\n    seq, head_dim = q.shape\n    sb = (seq // block) * block\n    kb = sb // block\n    k = (kc[:sb].to(q.dtype).reshape(kb, block, head_dim) * ks[:kb]).reshape(sb, head_dim)\n    v = (vc[:sb].to(q.dtype).reshape(kb, block, head_dim) * vs[:kb]).reshape(sb, head_dim)\n    scores = (q[:sb] @ k.T) / (head_dim ** 0.5)\n    return torch.softmax(scores, dim=-1) @ v",

        "description": "Attention with int4-block-quantized K and V caches (one scalar scale per block of rows); dequantize K,V then scaled dot-product attention.",

    },

}











def _sample_params(spec: dict, rng: random.Random, shape_scale: int = 1) -> dict:



    lo, hi = spec["sizes"]



    hi_eff = min(24, lo + max(1, shape_scale) * (hi - lo))  # shape_scale widens the log2 range



    size = 1 << rng.randint(lo, hi_eff)



    params = {"DTYPE": "torch." + rng.choice(spec["dtypes"])}

    for pname, pvals in spec.get("choices", {}).items():

        params[pname] = rng.choice(pvals)



    if re.search(r"\be: int", spec["args"]):



        params["e"] = rng.choice(spec.get("e_choices", [4, 8, 16, 32]))



    if "dims" in spec:



        params["dim"] = rng.choice(spec["dims"])



    if "eps_choices" in spec:



        params["eps"] = rng.choice(spec["eps_choices"])



    if "approximate_choices" in spec:



        params["approximate"] = rng.choice(spec["approximate_choices"])



    if "dims" in spec and spec.get("args", "").startswith("seq"):



        params["seq"] = 1 << rng.randint(lo, hi_eff)



        params["head_dim"] = rng.choice(spec["dims"])



    elif "rows" in spec["args"]:



        params["rows"] = 1 << rng.randint(lo, hi_eff)



        params["cols"] = min(1 << rng.randint(lo, hi_eff), (1 << 24) // params["rows"])



        params["dim"] = rng.choice(spec["dims"])



    elif "m:" in spec["args"]:



        params["m"] = 1 << rng.randint(lo, hi_eff)



        params["n"] = 1 << rng.randint(lo, hi_eff)



        params["k"] = 1 << rng.randint(*spec["sizes"])



    else:



        params["size"] = size



        if "dim" in spec["args"]:



            params["dim"] = rng.choice(spec["dims"])



    return params











def _test_grid(spec: dict, params: dict, rng: random.Random, n_tests: int = 4) -> list[dict]:



    arg_names = [p.split(":")[0].strip() for p in spec["args"].split(",")]



    grid = []



    for i in range(n_tests):



        test = {}



        for name in arg_names:



            if name == "seed":



                test[name] = 1000 * (i + 1) + rng.randint(0, 999)



            elif name in ("size", "rows", "cols", "m", "n", "k", "seq", "head_dim"):



                base = params.get(name, 1024)



                test[name] = max(8, base // (2 ** i) if i else base)



            else:



                test[name] = params[name]



        grid.append(test)



    return grid











def generate_instance(root: Path, spec_name: str, case_id: str, seed: int, device: str, shape_scale: int = 1) -> tuple[Path, dict]:



    """Write one randomized case directory; return (case_dir, sampled_params)."""



    spec = SPECS[spec_name]



    rng = random.Random(seed)



    params = _sample_params(spec, rng, shape_scale)



    case_dir = root / f"{spec_name}_{case_id}"



    case_dir.mkdir(parents=True, exist_ok=True)



    tests = _test_grid(spec, params, rng)



    benchmarks = [dict(t, seed=t["seed"] + 100_000) for t in tests]



    task_yml = {



        "files": [



            {"name": "submission.py", "source": "@SUBMISSION@"},



            {"name": "task.py", "source": "task.py"},



            {"name": "reference.py", "source": "reference.py"},



        ],



        "lang": "py",



        "description": spec["description"],



        "config": {"main": "eval.py"},



        "tests": tests,



        "benchmarks": benchmarks,



        "ranking_by": "geom",



        "device": device,



    }



    (case_dir / "task.yml").write_text(yaml.safe_dump(task_yml), encoding="utf-8")



    # REFERENCE_TEMPLATE appends its own `seed: int` parameter; drop it from the spec args.



    args = ", ".join(p for p in spec["args"].split(",") if p.split(":")[0].strip() != "seed")



    ref_source = REFERENCE_TEMPLATE.format(



        args=args, device=device, gen_body=spec["gen_body"].format(**params), ret=spec["ret"], ref_body=spec["ref_body"]



    ).replace("DTYPE", params["DTYPE"])



    (case_dir / "reference.py").write_text(ref_source, encoding="utf-8")



    (case_dir / "task.py").write_text("from typing import Any\ninput_t = Any\noutput_t = Any\n", encoding="utf-8")



    # Inline the reference into the known-good submission: the verifier blocks



    # `import reference` from submissions, so a wrapper would fail its own case.



    (case_dir / "submission.py").write_text(



        ref_source + "\n\ndef custom_kernel(data):\n    return ref_kernel(data)\n", encoding="utf-8"



    )



    prompt = PROMPT_TEMPLATE.format(



        description=spec["description"], ref_source="def ref_kernel(data):\n" + spec["ref_body"]



    )



    (case_dir / "prompt.txt").write_text(prompt, encoding="utf-8")



    return case_dir, params











def generate_dataset(



    output: Path, device: str, train: int, holdout: int, seed: int = 0, holdout_families: int = 2,



    shape_scale: int = 1,



) -> dict:



    """Mint train/holdout instances with whole spec families reserved for holdout."""



    output.mkdir(parents=True, exist_ok=True)



    specs = list(SPECS)



    random.Random(seed).shuffle(specs)



    if not 0 < holdout_families < len(specs):



        raise ValueError(f"holdout_families must be in 1..{len(specs) - 1}, got {holdout_families}")



    split_specs = {"train": specs[holdout_families:], "holdout": specs[:holdout_families]}



    manifest: dict = {"train": [], "holdout": [], "families": split_specs, "generator": "kernelgen2"}



    for split, count, base in (("train", train, 100_000 + seed), ("holdout", holdout, 900_000 + seed)):



        for i in range(count):



            spec_name = split_specs[split][i % len(split_specs[split])]



            case_dir, params = generate_instance(output, spec_name, f"{split}{i}", base + i, device, shape_scale)



            manifest[split].append({"case": str(case_dir.relative_to(output)), "spec": spec_name, "params": params})



    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")



    for split in ("train", "holdout"):



        rows = 0



        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:



            for entry in manifest[split]:



                prompt = (output / entry["case"] / "prompt.txt").read_text(encoding="utf-8")



                handle.write(json.dumps({"prompt": prompt, "case": entry["case"]}) + "\n")



                rows += 1



        out_name = output / (split + ".jsonl")



        sys.stdout.write(f"wrote {rows} {split} rows to {out_name}" + chr(10))



    return manifest











def main() -> None:



    parser = argparse.ArgumentParser(description=__doc__)



    parser.add_argument("--output", type=Path, required=True)



    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))



    parser.add_argument("--train", type=int, default=24)



    parser.add_argument("--holdout", type=int, default=6)



    parser.add_argument("--seed", type=int, default=0)



    parser.add_argument("--holdout-families", type=int, default=2)



    parser.add_argument("--shape-scale", type=int, default=1, help="widen the log2 size range (1 = current sizes; larger = bigger kernels, slower verifier, more proxy/full divergence)")



    args = parser.parse_args()



    if args.train < 1 or args.holdout < 1:



        parser.error("train and holdout counts must be positive")



    if args.shape_scale < 1:



        parser.error("--shape-scale must be >= 1")



    manifest = generate_dataset(args.output, args.device, args.train, args.holdout, args.seed, args.holdout_families, args.shape_scale)



    sys.stdout.write(



        f"generated {len(manifest['train'])} train + {len(manifest['holdout'])} holdout instances "



        f"(holdout families: {', '.join(manifest['families']['holdout'])}) in {args.output}" + chr(10)



    )











if __name__ == "__main__":



    main()



