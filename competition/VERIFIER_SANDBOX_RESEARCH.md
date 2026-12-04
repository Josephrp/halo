# Verifier sandbox architecture — investigation & improvement proposal (Dec 4)

Scope: how the kernel verifier is executed today, what established implementations
(PrimeIntellect `verifiers`) do, and concrete mitigations for the failure modes of
untrusted kernel code: compiles-but-fails, CUDA panics / illegal memory access, hangs,
memory blowups, and reward hacking.

## 1. Current architecture (Halo)

`halo/environments/sandbox/` has pluggable backends behind `SandboxExecutor`:
`local` (child process under POSIX rlimits — CPU/AS/fsize, **no network or fs
namespace isolation**), `bubblewrap`, `inprocess`, `repl`, `jail_supervisor`,
`modal_sandbox`, `baseten` (remote microVM/sandbox API), `remote`. No Docker backend
exists in-tree.

`KernelEnvironment._grade_episode` calls `run_kernel_verifier`, which opens **one
session** and writes **all** files — `reference.py`, `task.py`, `task.yml`,
`task_proxy.yml`, `submission.py` — into that single workspace, then runs
`_VERIFIER_PROGRAM` there. On HF Jobs the backend is `local` with
`grade_memory_mb=32768` (RLIMIT_AS).

### Issues found in the current design

1. **Reward hacking by file access (critical).** The submission runs in the same
   directory as `reference.py` and `task.yml`. A kernel can `import reference` /
   `open("reference.py")` and call `ref_kernel`, or read the test seeds. With the new
   dense reward, copying the reference scores ≈ 1 + 1/speedup_cap — a free high
   reward. Fix: the verifier must not place `reference.py`/`task.yml` on disk next to
   the submission; pass reference source and task config **via stdin payload** and load
   them in-memory in the verifier process, with the submission in its own cwd.
2. **CUDA kernel panic hazard.** An illegal-memory-access kernel can wedge the CUDA
   context/driver, not just the child process — on a single-GPU training job this can
   hang the trainer's GPU. RLIMIT_AS does not bound CUDA device memory. Fix: cap device
   memory per process (`torch.cuda.set_per_process_memory_fraction` /
   `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb`), run `compute-sanitizer --tool memcheck`
   in a *separate cheap pass* only for sampled episodes (it is slow), and treat
   `CUDA error: illegal memory access` as a crash verdict (already counted via
   `n_crash`); watchdog must SIGKILL the whole process group, not just the leader.
3. **Hangs.** `grade_timeout` exists, but a hung CUDA kernel may ignore SIGTERM; the
   local backend needs process-group kill + a hard wall-clock deadline, and the session
   must be torn down (verdict = timeout crash).
4. **Compiles-but-fails is fine** (counted as fail, `n_pass`); the improvement is the
   crash/mismatch distinction we added, plus separating *compile error* from
   *runtime error* in the verdict for run_fix feedback.
5. **No network isolation on `local`.** A submission could fetch answers/exfiltrate.
   Fix: run the verifier session with network disabled (bubblewrap `-n` / unshare), or
   in a container with `--network none`.

## 2. What PrimeIntellect verifiers do (researched Dec 4)

`PrimeIntellect-ai/verifiers` v1 decomposes environments into taskset + harness +
**runtime**; runtimes include **Docker, Podman, Apptainer, E2B, Modal, Prime** — the
plain subprocess runtime was *removed* (PR #3190: "docker and prime both boot task
images, run as other users, enforce memory limits, expose a port, and confirm teardown").
Network egress is policy-controlled (allow/block lists applied at execution prep),
sandboxes run as non-root task-declared users, and teardown is confirmed. Their GPU RL
environments (e.g. kernel/GPU tasks) run verifier code in those isolated runtimes, not
in the training process.

## 3. Proposal

**Verdict: micro-containers are the right direction, but only for the verifier, not the
trainer.** Keep training in the Halo job; grade submissions in short-lived containers.

1. **Add a Docker sandbox backend** to `halo/environments/sandbox/` (factory entry
   `docker`), modeled on `baseten.py`/`modal_sandbox.py` contracts: image
   `halo:blackwell-1.3.0`, `--network none`, `--memory` + `--pids-limit`, non-root
   user, `--gpus` only when grading needs the GPU (verifier does), confirmed teardown.
   On HF Jobs the job container may not have docker-in-docker; fall back to `local`
   with hardened limits, and use the docker/modal/baseten backends on hosts that have
   them (our own GPU box, Modal).
2. **Verifier protocol change (fixes issue 1, cheap, no container needed):** change
   `run_kernel_verifier` to write **only `submission.py`** into the session workspace;
   pass `reference.py` source + `task.yml` inside the stdin JSON; `_VERIFIER_PROGRAM`
   loads reference via `importlib` from an in-memory module. Submission cwd contains
   nothing but its own file. Add a regression test: a submission that does
   `import reference` must score 0.
3. **CUDA safety in the verifier program:** set per-process memory fraction, wrap each
   test/bench call so `torch.cuda.synchronize()` errors are caught per-call, classify
   CUDA errors as `crash` (not mismatch), and always emit VERDICT last (already).
4. **Process-group watchdog** in `local.py`: kill(-pgid, SIGKILL) on timeout; treat as
   crash verdict with `error: "timeout"`.
5. **Sampling-based memcheck:** run `compute-sanitizer` on ~5% of episodes to catch
   races/illegal access that still return correct results; feed into calibration stats.
6. **Deployment split:** training + rollout server on HF Jobs rtx-pro-6000 (as now);
   verifier grading stays in-job via hardened `local` (fast, shares GPU) with the
   stdin-payload protocol; heavy audits (memcheck, full re-grade of all completions)
   go to Modal containers (`--network none`) via `modal_grade.py`.

## 4. Cost impact
Docker/modal verifier containers add no HF spend (Modal ~$5 budgeted); the protocol
change is code-only. No change to training cost.
