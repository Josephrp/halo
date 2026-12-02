"""Register the diagnostic environment before Halo's generic model evaluation."""

from competition.diagnostic_environment import DiagnosticEnvironment
from halo.environments.registry import register_environment
from scripts.environments.inference.eval_env import main

register_environment("diagnostic", lambda config: DiagnosticEnvironment(**config))


if __name__ == "__main__":
    main()
