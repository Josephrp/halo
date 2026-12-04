"""Eval entry point that registers the kernel environment on stock Halo images.

`scripts/environments/inference/eval_env.py --env_type kernel` fails on an image whose
`halo/` predates the kernel environment ("Unknown environment type: 'kernel'"). This wrapper
registers the bundled copy first, then forwards all arguments to eval_env's main():

    python3 -m competition.eval_kernel --env_type kernel --dataset ... --base_url ... --model ...
"""

import sys

from halo.environments.registry import register_environment

try:
    from halo.environments.tasks.coding.kernels import KernelEnvironment
except ImportError:  # stock image: use the bundled copy shipped next to this file
    from competition.kernel_env_bundle import KernelEnvironment

register_environment("kernel", lambda config: KernelEnvironment(**config), override=True)

from scripts.environments.inference.eval_env import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "eval_env.py"
    main()
