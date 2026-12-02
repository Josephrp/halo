"""Register the diagnostic task and its one-token control-variate trainer."""

from competition.diagnostic_environment import DiagnosticEnvironment
from competition.vcv_trainer import VCVTrainer
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo import environmental

register_environment("diagnostic", lambda config: DiagnosticEnvironment(**config))
environmental.DistributedAsyncEnvironmentalGRPOTrainer = VCVTrainer


if __name__ == "__main__":
    with_distributed_teardown(environmental.main)()
