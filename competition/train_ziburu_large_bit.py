"""Register the kernel task and its sequence-level VCV trainer for environmental GRPO.

The environment class lives in ``halo.environments.tasks.coding.kernels``; a cloud job
on the stock image does not carry it, so the launch bundle ships the same file as
``competition/kernel_env_bundle.py`` and we fall back to that copy.
"""

from competition.ziburu_large_bit import ZiburuLargeBitTrainer
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo import environmental

try:
    from halo.environments.tasks.coding.kernels import KernelEnvironment
except ModuleNotFoundError:  # stock image: the launch bundle carries the file
    from competition.kernel_env_bundle import KernelEnvironment

register_environment("kernel", lambda config: KernelEnvironment(**config), override=True)
environmental.DistributedAsyncEnvironmentalGRPOTrainer = ZiburuLargeBitTrainer


if __name__ == "__main__":
    with_distributed_teardown(environmental.main)()
