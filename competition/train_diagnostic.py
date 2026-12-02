"""Register the diagnostic environment before entering Halo's environmental trainer."""

from competition.diagnostic_environment import DiagnosticEnvironment
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo.environmental import main


register_environment("diagnostic", lambda config: DiagnosticEnvironment(**config))


if __name__ == "__main__":
    with_distributed_teardown(main)()
