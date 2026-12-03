# Kernel Tasks

`kernel` (`KernelEnvironment`) turns a directory of procedurally generated kernel cases into a
single-turn RL task: the model replies with one Python file defining `custom_kernel(data)`, and the
environment grades it in a per-episode sandbox session.

## Cases

A case directory holds the reference-kernels `task.yml` schema: `task.yml` (problem description plus
`tests` and `benchmarks` grids of `{shape..., seed}`), `reference.py` (`generate_input`, `ref_kernel`,
`check_implementation`), `task.py`, `prompt.txt`, and a placeholder `submission.py`.
`competition/kernelgen.py` mints disjoint train/holdout case sets and writes `<split>.jsonl` dataset
rows of `{"prompt": ..., "case": ...}`; the dataset's `context_fields` must name `case`, and the row
prompt must equal the case's `prompt.txt` (the environment refuses a mismatch).

## Grading

On the episode's one turn, the environment extracts the submitted source (the first fenced block when
the reply carries one), writes it as `submission.py` beside the case files in a sandbox session, and
runs a verifier that checks every hidden test with `check_implementation` and times the benchmark grid
against the reference (geometric mean speedup). Reward is `all_pass * min(geom_speedup, speedup_cap) /
speedup_cap`, so correctness gates everything and only then does speed pay. A submission that fails to
import or defines no `custom_kernel` scores 0. The environment also runs a cheap proxy grade (the first
`proxy_tests` tests, one benchmark) and records `outcome/kernel_proxy_q`, a noisy pre-commit estimate of the
full reward usable as a verifier control variate's q. Metrics: `outcome/solve_rate`, `outcome/kernel_speedup`,
`outcome/kernel_pass_frac`, `outcome/kernel_proxy_q`.

## Configuration

| `environment_kwargs` key | Default | Meaning |
|---|---|---|
| `cases_root` | required | Directory holding case directories and `manifest.json` |
| `sandbox_backend` | `HALO_SANDBOX_BACKEND` / `local` | Sandbox executor that runs the verifier; `modal`/`baseten` put grading on partner microVMs |
| `grade_timeout` | `120` | Seconds each verifier run may take in the sandbox |
| `grade_memory_mb` | `32768` | Address-space cap for the local/bubblewrap sandbox (the verifier imports torch; on a 96 GB Blackwell the CUDA context reserves more VA than 8 GB) |
| `speedup_cap` | `4.0` | Geometric-mean speedup that maps to full reward |
| `proxy_tests` | `1` | Tests the cheap proxy grade runs, for `kernel_proxy_q` |

The verifier imports torch inside the sandbox, so the sandbox image needs it (the Halo training image
has it; a remote GPU backend runs grading on the GPU).
