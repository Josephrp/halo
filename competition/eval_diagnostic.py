"""Register the diagnostic environment before Halo's generic model evaluation."""

from halo.environments.registry import register_environment
from scripts.environments.inference.eval_env import main

from competition.diagnostic_environment import DiagnosticEnvironment


register_environment("diagnostic", lambda config: DiagnosticEnvironment(**config))


if __name__ == "__main__":
    main()
