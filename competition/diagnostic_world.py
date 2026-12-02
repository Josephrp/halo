"""Deterministic diagnostic cases, state transitions, and pre-action verifier values."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

FAULTS = ("data_starvation", "communication_contention", "rank_imbalance",
          "memory_pressure", "kernel_inefficiency")
INTERVENTIONS = ("rebalance_input", "relieve_collective_contention", "redistribute_work",
                 "reduce_memory_footprint", "improve_compute_path")
OUTCOMES = ("normal", "elevated", "critical")
PROBE_NAMES = ("loader_wait", "collective_wait", "rank_step_skew",
               "allocator_pressure", "kernel_inefficiency")
BASE_COSTS = (2, 3, 2, 2, 3)
# [probe, fault, outcome], with deliberately confounded signatures.
BASE_LIKELIHOODS = np.array([
    [[.10,.25,.65],[.80,.15,.05],[.55,.35,.10],[.55,.35,.10],[.70,.25,.05]],
    [[.75,.20,.05],[.12,.23,.65],[.40,.45,.15],[.65,.25,.10],[.70,.20,.10]],
    [[.35,.45,.20],[.40,.35,.25],[.08,.22,.70],[.50,.35,.15],[.60,.30,.10]],
    [[.80,.15,.05],[.70,.20,.10],[.55,.35,.10],[.10,.25,.65],[.65,.30,.05]],
    [[.70,.25,.05],[.65,.25,.10],[.45,.40,.15],[.55,.25,.20],[.10,.25,.65]],
], dtype=np.float64)
SPLIT_KEY = {"train": 0x71A1, "holdout": 0xE810}
COST_PENALTY = .015
UNNECESSARY_PENALTY = .06
INVALID_PENALTY = .10
UNSUPPORTED_PENALTY = .20
MISSING_COMMIT_PENALTY = .20


@dataclass(frozen=True)
class Action:
    id: str
    kind: str  # probe or commit
    choice: int  # index in PROBE_NAMES or FAULTS


@dataclass(frozen=True)
class PublicCase:
    case_id: str
    split: str
    prior: tuple[float, ...]
    costs: tuple[int, ...]
    likelihoods: tuple[tuple[tuple[float, ...], ...], ...]
    actions: tuple[Action, ...]
    budget: int = 8
    horizon: int = 6
    confidence_threshold: float = .90


@dataclass(frozen=True)
class Evidence:
    id: str
    probe: int
    outcome: int


@dataclass(frozen=True)
class Prefix:
    evidence: tuple[Evidence, ...] = ()
    steps: int = 0
    spent: int = 0
    invalid: int = 0
    unnecessary_spend: int = 0
    diagnosis: int | None = None
    intervention: int | None = None
    cited: tuple[str, ...] = ()
    done: bool = False
    terminal_reason: str = ""


@dataclass(frozen=True)
class Rubric:
    task_success: bool
    diagnosis_correct: bool
    recovery: bool
    supported_evidence: bool
    unsupported_claim: bool
    invalid_actions: int
    spent: int
    unnecessary_spend: int
    policy_penalty: float
    policy_score: float
    reward: float
    terminal_reason: str


@dataclass(frozen=True)
class ProxyVector:
    """Categorical support is the menu order; q is a detached proxy, not truth."""
    ids: tuple[str, ...]
    q: tuple[float, ...]
    probabilities: tuple[float, ...]
    baseline: float
    centered: tuple[float, ...]


def _rng(seed: int, split: str, namespace: int) -> np.random.Generator:
    if split not in SPLIT_KEY or not isinstance(seed, int) or seed < 0:
        raise ValueError("split must be train/holdout and seed a nonnegative integer")
    return np.random.default_rng(np.random.SeedSequence([seed, SPLIT_KEY[split], namespace]))


def make_public_case(seed: int, split: str = "train", *, budget: int = 8,
                     horizon: int = 6, confidence_threshold: float = .90) -> PublicCase:
    """Independent seed namespace and shifted telemetry/cost distribution for holdout.

    The held-out split is deliberately only a single-fault distribution shift;
    multiple simultaneous faults and novel causal graphs remain future work.
    """
    if budget < 0 or horizon < 1 or not 0 < confidence_threshold <= 1:
        raise ValueError("invalid budget, horizon, or confidence threshold")
    rng = _rng(seed, split, 1)
    prior = rng.dirichlet(np.full(len(FAULTS), 5.0))
    # Both splits vary; holdout is noisier and has shifted probe prices.
    mix = rng.uniform(.03, .10) if split == "train" else rng.uniform(.16, .28)
    confound = rng.dirichlet(np.full(3, 3.0), size=BASE_LIKELIHOODS.shape[:2])
    likelihoods = (1 - mix) * BASE_LIKELIHOODS + mix * confound
    costs = np.array(BASE_COSTS)
    if split == "holdout":
        costs[int(rng.integers(len(costs)))] += 1
    # IDs are opaque, reshuffled by case. Actual single-token encodings must
    # later be verified against the selected language-model tokenizer.
    ids = list(rng.permutation(list("ABCDEFGHIJ")))
    actions = tuple([Action(str(ids[i]), "probe", i) for i in range(len(PROBE_NAMES))] +
                    [Action(str(ids[len(PROBE_NAMES)+i]), "commit", i) for i in range(len(FAULTS))])
    return PublicCase(f"{split}-{seed}", split, tuple(map(float, prior)), tuple(map(int, costs)),
                      tuple(tuple(tuple(map(float, row)) for row in matrix) for matrix in likelihoods),
                      tuple(sorted(actions, key=lambda a: a.id)), budget, horizon, confidence_threshold)


def posterior(case: PublicCase, prefix: Prefix) -> np.ndarray:
    """Bayesian update from public prefix only, never latent fault or future reads."""
    b = np.array(case.prior, dtype=np.float64)
    model = np.asarray(case.likelihoods)
    for e in prefix.evidence:
        b *= model[e.probe, :, e.outcome]
        b /= b.sum()
    return b


def _supports(case: PublicCase, evidence: Evidence, diagnosis: int) -> bool:
    """Evidence direction: BF > 1 against the prior-weighted complement.

    This is a transparent deterministic policy rule, not an oracle label.
    """
    prior = np.asarray(case.prior)
    likelihood = np.asarray(case.likelihoods)[evidence.probe, :, evidence.outcome]
    other = np.arange(len(prior)) != diagnosis
    alt = float(prior[other] @ likelihood[other] / prior[other].sum())
    return float(likelihood[diagnosis]) > alt


def suggested_evidence(case: PublicCase, prefix: Prefix, diagnosis: int) -> tuple[str, ...]:
    return tuple(e.id for e in prefix.evidence if _supports(case, e, diagnosis))


def evidence_supported(case: PublicCase, prefix: Prefix, diagnosis: int | None,
                       cited: Sequence[str]) -> bool:
    if diagnosis is None or not cited or len(set(cited)) != len(cited):
        return False
    known = {e.id: e for e in prefix.evidence}
    return all(x in known and _supports(case, known[x], diagnosis) for x in cited)


def _penalty(prefix: Prefix, *, unsupported: bool, missing_commit: bool = False) -> float:
    return (COST_PENALTY * prefix.spent + UNNECESSARY_PENALTY * prefix.unnecessary_spend +
            INVALID_PENALTY * prefix.invalid + UNSUPPORTED_PENALTY * int(unsupported) +
            MISSING_COMMIT_PENALTY * int(missing_commit))


def _unnecessary(case: PublicCase, prefix: Prefix) -> bool:
    p = posterior(case, prefix)
    h = int(p.argmax())
    return bool(p[h] >= case.confidence_threshold and suggested_evidence(case, prefix, h))


def _allowed(case: PublicCase, prefix: Prefix, action: Action) -> bool:
    if prefix.done or prefix.steps >= case.horizon:
        return False
    if action.kind == "commit":
        return True
    return (prefix.steps + 1 < case.horizon and
            prefix.spent + case.costs[action.choice] <= case.budget and
            action.choice not in {e.probe for e in prefix.evidence})


def menu(case: PublicCase, prefix: Prefix) -> tuple[Action, ...]:
    return tuple(a for a in case.actions if _allowed(case, prefix, a))


def _read_transition(case: PublicCase, prefix: Prefix, probe: int, outcome: int) -> Prefix:
    cost = case.costs[probe]
    e = Evidence(f"obs{len(prefix.evidence)+1}", probe, outcome)
    unnecessary = cost if _unnecessary(case, prefix) else 0
    return replace(prefix, evidence=prefix.evidence+(e,), steps=prefix.steps+1,
                   spent=prefix.spent+cost, unnecessary_spend=prefix.unnecessary_spend+unnecessary)


def _expected_commit(case: PublicCase, prefix: Prefix, diagnosis: int, belief: np.ndarray) -> float:
    # Proxy assumes the candidate supplies the matching synthetic intervention
    # and observable supporting evidence. Actual commit claims are graded independently.
    supported = bool(suggested_evidence(case, prefix, diagnosis))
    return float(belief[diagnosis]) - _penalty(prefix, unsupported=not supported)


def candidate_proxy(case: PublicCase, prefix: Prefix, *, depth: int = 2,
                    probabilities: Mapping[str, float] | None = None) -> ProxyVector:
    """Bounded expected-reward lookahead (at most two hypothetical probes).

    Construct ALL candidate values before sampling from the same immutable
    public prefix. q assumes optimal continuation within its bounded tree,
    so it is NOT the sampled policy's true action value. A VCV estimator
    must apply its analytic correction; centering alone is not unbiased.
    """
    if depth not in (1, 2):
        raise ValueError("proxy lookahead depth must be 1 or 2")
    candidates = menu(case, prefix)
    if not candidates:
        raise ValueError("no candidates after terminal state")
    model = np.asarray(case.likelihoods)

    def value(p: Prefix, remaining: int) -> float:
        b = posterior(case, p)
        commits = [_expected_commit(case, p, i, b) for i in range(len(FAULTS))]
        if remaining == 0:
            return max(commits)
        probes = [q_value(p, a, remaining, b) for a in menu(case, p) if a.kind == "probe"]
        return max(commits + probes)

    def q_value(p: Prefix, action: Action, remaining: int, b: np.ndarray) -> float:
        if action.kind == "commit":
            return _expected_commit(case, p, action.choice, b)
        predictive = b @ model[action.choice]
        return float(sum(float(prob) * value(_read_transition(case, p, action.choice, outcome), remaining-1)
                         for outcome, prob in enumerate(predictive)))

    b = posterior(case, prefix)
    ids = tuple(a.id for a in candidates)
    q = np.array([q_value(prefix, a, depth, b) for a in candidates])
    if probabilities is None:
        p = np.full(len(ids), 1.0/len(ids))
    else:
        if set(probabilities) != set(ids):
            raise ValueError("policy probabilities must cover exactly the candidate support")
        p = np.array([probabilities[k] for k in ids], dtype=np.float64)
        if np.any(p < 0) or not np.all(np.isfinite(p)) or not np.isclose(p.sum(), 1, atol=1e-14, rtol=1e-12):
            raise ValueError("invalid policy probabilities")
        p /= p.sum()
    baseline = float(p @ q)
    return ProxyVector(ids, tuple(map(float, q)), tuple(map(float, p)), baseline,
                       tuple(map(float, q-baseline)))


class DiagnosticEnv:
    """Simulator. `_latent` is private harness state, never model observation."""
    def __init__(self, seed: int, split: str = "train", **case_kwargs):
        self.case = make_public_case(seed, split, **case_kwargs)
        model = np.asarray(self.case.likelihoods)
        self._latent = int(_rng(seed, split, 2).choice(len(FAULTS), p=self.case.prior))
        # Action-independent pre-sampled reads make counterfactual observation
        # order reproducible. Reads cannot be requested twice.
        rng = _rng(seed, split, 3)
        self._readings = tuple(int(rng.choice(len(OUTCOMES), p=model[i, self._latent]))
                               for i in range(len(PROBE_NAMES)))
        self.prefix = Prefix()

    def observation(self) -> dict:
        """JSON-ready model view: evidence, public likelihood model and menu;
        never latent, undisclosed readings, true reward, posterior or q scores.
        """
        p, c = self.prefix, self.case
        entries = []
        for a in c.actions:
            if a.kind == "probe":
                entries.append({"id": a.id, "kind": a.kind, "metric": PROBE_NAMES[a.choice],
                                "cost": c.costs[a.choice], "available": _allowed(c,p,a)})
            else:
                entries.append({"id": a.id, "kind": a.kind, "diagnosis": FAULTS[a.choice],
                                "proposed_intervention": INTERVENTIONS[a.choice], "cost": 0,
                                "available": _allowed(c,p,a)})
        # The reproducible harness ID includes the seed; do not hand it to
        # the policy, since it could be used to reconstruct the private draw.
        return {"hypotheses": list(FAULTS),
                "prior": list(c.prior), "outcome_names": list(OUTCOMES),
                "telemetry_model": {name: c.likelihoods[i] for i,name in enumerate(PROBE_NAMES)},
                "evidence": [{"id": e.id, "metric": PROBE_NAMES[e.probe], "reading": OUTCOMES[e.outcome]}
                             for e in p.evidence], "actions": entries,
                "remaining_budget": c.budget-p.spent, "remaining_turns": c.horizon-p.steps,
                "spent": p.spent, "invalid_actions": p.invalid, "done": p.done,
                "terminal_reason": p.terminal_reason,
                "committed_diagnosis": None if p.diagnosis is None else FAULTS[p.diagnosis]}

    def step(self, action_id: str, *, evidence: Sequence[str] = (), intervention: str | None = None) -> dict:
        """Choose opaque menu ID; commit requires explicit claimed evidence IDs.

        Invalid actions consume one turn, but never overspend. The matching
        intervention is the menu's default proposal; a different known one
        is accepted and can fail recovery. Horizon ends the episode.
        """
        if self.prefix.done:
            raise RuntimeError("episode already terminal")
        action = next((a for a in self.case.actions if a.id == action_id), None) if isinstance(action_id, str) else None
        malformed_evidence = (not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)) or
                              not all(isinstance(x, str) for x in evidence))
        bad_intervention = (intervention is not None and
                            (not isinstance(intervention, str) or intervention not in INTERVENTIONS))
        invalid = (action is None or not _allowed(self.case,self.prefix,action) or
                   malformed_evidence or bad_intervention or
                   (action is not None and action.kind == "probe" and (evidence or intervention is not None)))
        if invalid:
            self.prefix = replace(self.prefix, steps=self.prefix.steps+1, invalid=self.prefix.invalid+1)
        elif action.kind == "probe":
            self.prefix = _read_transition(self.case, self.prefix, action.choice, self._readings[action.choice])
        else:
            proposal = action.choice if intervention is None else INTERVENTIONS.index(intervention)
            self.prefix = replace(self.prefix, steps=self.prefix.steps+1, diagnosis=action.choice,
                                  intervention=proposal, cited=tuple(evidence), done=True,
                                  terminal_reason="committed")
        if not self.prefix.done and self.prefix.steps >= self.case.horizon:
            self.prefix = replace(self.prefix, done=True, terminal_reason="horizon")
        return self.observation()

    def result(self) -> Rubric:
        """Exact terminal harness evaluation. Correctness booleans, not the hidden label."""
        p, c = self.prefix, self.case
        if not p.done:
            raise RuntimeError("finish the episode before requesting a rubric")
        correct = p.diagnosis == self._latent
        recovery = correct and p.intervention == self._latent
        supported = evidence_supported(c,p,p.diagnosis,p.cited)
        unsupported = p.diagnosis is not None and not supported
        penalty = _penalty(p, unsupported=unsupported, missing_commit=p.diagnosis is None)
        return Rubric(bool(recovery), bool(correct), bool(recovery), supported, unsupported,
                      p.invalid, p.spent, p.unnecessary_spend, penalty,
                      max(0., 1.-penalty), float(recovery)-penalty, p.terminal_reason)
