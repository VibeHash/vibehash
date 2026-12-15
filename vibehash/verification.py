"""Checks that a submitted work unit was really computed.

Layers, cheapest first:
  1. commit–reveal  — the reveal must match the signed commitment
  2. openings       — every checkpoint the beacon demands is present and in the Merkle tree
  3. sanity         — finite, starts at the round's model, final == last checkpoint, bounded update
  4. replay         — a verifier re-runs the challenged segments and compares
  5. redundancy     — replicated units must agree (handled in coordinator.py)
"""
from __future__ import annotations

import math

import numpy as np

from .crypto import h256, merkle_verify, verify
from .model import params_hash, relative_distance, train_segment
from .tasks import Commitment, Reveal, TrainingJob, WorkUnit, commit_digest


def check_commitment_signature(c: Commitment) -> bool:
    return verify(c.pubkey, c.message(), c.signature)


def check_reveal(c: Commitment, r: Reveal) -> bool:
    return c.unit_id == r.unit_id and c.worker == r.worker and c.digest == commit_digest(r.unit_id, c.pubkey, r.merkle_root, r.salt)


def challenge_segments(beacon: bytes, unit_id: str, worker: str, n_segments: int, q: int) -> list[int]:
    seed = int.from_bytes(h256(beacon, unit_id.encode(), worker.encode())[:8], "big")
    # numpy doesn't promise this stream stays the same across versions, and workers, checkers and every replay must
    # agree on it; tests/test_record_v2.py pins its output, so a numpy that changed it fails the tests.
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(n_segments, size=min(q, n_segments), replace=False).tolist())


def required_openings(job: TrainingJob, beacon: bytes, unit_id: str, worker: str, q: int) -> list[int]:
    """Checkpoints a worker must publish: first, last, and both ends of each challenged segment."""
    need = {0, job.n_segments}
    for s in challenge_segments(beacon, unit_id, worker, job.n_segments, q):
        need.update((s, s + 1))
    return sorted(need)


def check_openings(job: TrainingJob, r: Reveal, required: list[int]) -> bool:
    n = job.spec.n_params
    for i in required:
        if i not in r.openings:
            return False
        params, proof = r.openings[i]
        if params.shape != (n,) or not merkle_verify(params_hash(params), proof, r.merkle_root):
            return False
    return True


def check_sanity(job: TrainingJob, unit: WorkUnit, start: np.ndarray, r: Reveal) -> bool:
    final = r.final_params
    if final.shape != start.shape or not np.all(np.isfinite(final)):
        return False
    if job.finetune:  # its adapters start at zero, so the bound is Adam's own: how far a weight can move per step
        if not job.spec.sane(start, final, job.lr, job.steps_per_unit, job.max_update_ratio):
            return False
    elif relative_distance(final, start) > job.max_update_ratio:
        return False
    # Training must start from the round's model and end where the worker says it did.
    first, last = r.openings[0][0], r.openings[job.n_segments][0]
    return params_hash(first) == unit.start_hash and np.array_equal(last, final)


# How far a claim may be from the replay, as a fraction of what the training itself changed. A job's
# `tolerance` alone isn't enough: for big or nearly trained models one segment's whole update can be
# smaller than it, and then resubmitting the start weights untouched would pass. Honest CPU <-> GPU
# differences measured under 0.1% of the update (DESIGN §8).
UPDATE_TOLERANCE = 0.01


def reproduces(claim: np.ndarray, expected: np.ndarray, start: np.ndarray, tolerance: float, spec) -> bool:
    """Whether `claim` is an honest result of training from `start`, which a replay says ends at `expected`:
    within `tolerance` of the weights, and within UPDATE_TOLERANCE of the update (no finer than one rounding
    step of the job's precision, so a segment that barely changes anything can't fail on rounding alone).
    A spec with `parts` (a fine-tune's adapters and Adam's two moments) is held to this part by part: the moments
    are far smaller than the adapters, and in one norm a worker could change them at will and still pass."""
    parts = getattr(spec, "parts", None)
    if parts is not None:
        return all(_reproduces(claim[p], expected[p], start[p], tolerance, spec) for p in parts)
    return _reproduces(claim, expected, start, tolerance, spec)


def _reproduces(claim: np.ndarray, expected: np.ndarray, start: np.ndarray, tolerance: float, spec,
                change: float = UPDATE_TOLERANCE, slack: float = 1.0) -> bool:
    tolerance, change = slack * tolerance, slack * change
    if relative_distance(claim, expected) > tolerance:
        return False
    err = np.linalg.norm(claim - expected)
    return err <= max(change * np.linalg.norm(expected - start), np.finfo(spec.dtype).eps * np.linalg.norm(expected))


# How a fine-tune's checkpoints are compared, by version: a fine-tune round's record["rules"]["finetune_check"], and 1
# for rounds recorded before there was a choice, so every round replays by its own rule. Checkers use the newest.
#   1: reproduces(): B, m and v each within the job's tolerance of its size and 1% of its change; replicas the same, at
#      finetune.WHOLE_TOLERANCE. Honest workers on different devices failed it (round 7280 on 2026-11-02, below).
#   2: adam_reproduces() and replicas_agree(). Honest workers on two GPU generations failed it on the moments (below).
#   3: rule 2 with B deciding: the moments held only to MOMENT_BOUND, and a replica that challenged its twin and
#      withdrew is blameless (coordinator._settle_finetune), as one that conceded at once was.
#   4: rule 3's comparisons, for work trained and replayed by the fast trainer (finetune.train_segment_fast, FAST
#      below): a checker replays a claim's challenged segments with it and rejects only past CHECK_SLACK times rule
#      3's bounds; in a dispute the defender anchors the disputed segment at the op-by-op program's result, which the
#      node holds the claim to by rule 3 itself (dispute.play), and the game goes on from there as before.
FINETUNE_CHECK = 4
FINETUNE_FAST = 4  # the first rule whose work the fast trainer does
# Rule 4's numbers, measured on the cost-1 job (Qwen3-0.6B, rank 16, batch 8, lr 5e-4, 4-step segments) on an RTX 4070
# SUPER (DESIGN.md §8, reports/Fine-tune overhead to 7x.md). The fast trainer against the op-by-op program, from built-up
# moments: B 2e-5 of the segment's change apart, m and v 4e-5; from zero moments B 9e-4, all of it within rule 3 at
# 0.04 (zero) and 0.11 (built up) of its limits. The same trainer with a step's chats added in another order (as
# another card's kernels would): 0.015 and 0.09 of them. A unit trained on other data was 57% to 79% of the change
# away, half its steps 44% to 47%, half its chats 44% to 60%, a doubled learning rate 95%, the start weights
# resubmitted 100%. bfloat16 was measured too and refused: it lands 4% to 12% from the program, so a bound
# loose enough for it would pass a poisoned update of a tenth of a segment's change.
CHECK_SLACK = 2.0
# Rule 2's numbers, measured on round 7280's unit (Qwen3-0.6B, rank 16, 64 tokens, batch 8, lr 5e-4) trained on an RTX
# 4070 SUPER and replayed on the CPU, against the same unit trained with TF32 on (a cheaper, less precise worker):
#   - A gradient's cross-device noise depends on the data: about 7e-6 of its size on most batches, 1.3e-4 on the one
#     holding a sequence whose own gradient was 3.5e-4 apart. The moments are made of gradients, so their part of the
#     check can't be as tight as the job's 1e-4: honest m and v came out 2.8e-4 and 1.9e-4 apart, TF32 at least 3e-3.
#   - Each unit's Adam starts from zero moments, and its first step moves every weight of B by lr times the sign of its
#     gradient. Where a gradient is nearer zero than the two devices' rounding (1e-9 against noise up to 1e-5), the
#     sign comes out differently and the weight lands up to 2·lr away: 45 of 2.29M weights, enough on their own to fail
#     rule 1. Set aside, the rest of B was 2.1e-4 of the first segment's change apart; TF32's was 3.4e-2, with 3,927
#     weights flipped. Later segments, from built-up moments, replay to about 1e-6 of B's size (TF32: 4.5e-4).
MOMENT_TOLERANCE = 1e-3  # m and v: of their size (or the job's tolerance, if that's larger), and 1% of their change
FRESH_TOLERANCE = 1e-3  # B in a segment from zero moments, once its flips are set aside: of the segment's change
FLIP_SHARE = 1e-4  # B's weights that may land a flip apart from zero moments: 5 times the share measured
# Rule 3's moments. A GSM8K run (Qwen3-0.6B, rank 16, lr 5e-4, 4-step segments) on an RTX PRO 4500 (Blackwell) and an
# RTX 4090 (Ada), same PyTorch and driver, found honest m and v up to 1.26e-3 and 2.9e-3 apart across the two, over rule
# 2's 1e-3 (GitHub issue 85); same-type replays were bit-identical, and honest B used at most 0.44 of its limit. The
# same job's segments trained with TF32 on an RTX 4070 SUPER (scripts/xgpu_drift.py, on the gpu-run branch) have v
# 1.4e-3 to 7.5e-3 apart, so no bound on the moments tells TF32 from honest work on another GPU. B does: TF32's used
# 4.9 to 18 times its limit from moments built up, 29 to 37 times from zero moments (3,000 to 4,700 weights flipped).
# So B decides, and the moments are held to a bound three times the noise measured, which a worker who forged them or
# skipped work fails (each of xgpu_drift.py's six skipping cheats had m at least 9 times over it, and B at least 43
# times over its own).
# The price: TF32 on one step of four, whose moments came out within three times honest cross-GPU noise (m 1.7e-3 to
# 3.5e-3, v 5e-4 to 1.9e-3), failed 4 of 6 segments from built-up moments, by B, and none of 2 from zero moments.
# Rule 2 failed all 8, but it failed honest work across GPU generations too.
MOMENT_BOUND = 1e-2  # m and v: of their size (or the job's tolerance, if that's larger)
MOMENT_CHANGE = 0.1  # m and v: of their change, so moments left where they started fail where the size bound is loose


def adam_reproduces(claim: np.ndarray, expected: np.ndarray, start: np.ndarray, tolerance: float, spec, lr: float,
                    steps: int, rule: int = FINETUNE_CHECK, slack: float = 1.0) -> bool:
    """Rule 2 or 3 (FINETUNE_CHECK) for a fine-tune's segment of `steps` Adam steps from `start`, which a replay says
    ends at `expected`. m and v: by rule 2, within MOMENT_TOLERANCE of their size and 1% of their change; by rule 3,
    within MOMENT_BOUND of their size and MOMENT_CHANGE of their change. B, by both: from built-up moments, as rule 1
    has it (the job's tolerance of its size, 1% of its change); from zero moments (a unit's first segment), its
    FLIP_SHARE furthest weights are set aside, each still no further than two runs of Adam can put it, and the rest
    within FRESH_TOLERANCE of the segment's change. A worker that skipped training (the freezer), trained on other
    batches (a canary) or in TF32 still fails: measured above. `slack` widens every bound by that factor: a rule-4
    checker's (CHECK_SLACK), so that what it rejects the referee, holding the claim to the program's result at the
    plain bounds, rejects too."""
    b, m, v = spec.parts
    if rule >= 3:
        moments, change = max(tolerance, MOMENT_BOUND), MOMENT_CHANGE
    else:
        moments, change = max(tolerance, MOMENT_TOLERANCE), UPDATE_TOLERANCE
    if not all(_reproduces(claim[p], expected[p], start[p], moments, spec, change, slack) for p in (m, v)):
        return False
    if np.any(start[m]) or np.any(start[v]):  # Adam's steps from moments built up are smooth: nothing flips
        return _reproduces(claim[b], expected[b], start[b], tolerance, spec, slack=slack)
    return _flips_aside(claim[b], expected[b], start[b], slack * FRESH_TOLERANCE, spec, lr, steps)


def replicas_agree(claim: np.ndarray, expected: np.ndarray, start: np.ndarray, spec, lr: float, steps: int) -> bool:
    """Rules 2 and 3 for replicas of a fine-tune's unit, `steps` Adam steps from the round's start (zero moments): B
    alone, its FLIP_SHARE furthest weights set aside (as adam_reproduces), the rest within 1% of the unit's change. The
    moments are left out: they're zeroed once the round's results are averaged (LoraSpec.fresh), and each replica's are
    checked segment by segment by its checkers. Over a whole unit the flips' effect on later gradients builds up:
    measured, replicas' m 2e-2 apart after 16 steps, B 1.6e-3 of its change once the flips are set aside."""
    b = spec.parts[0]
    return _flips_aside(claim[b], expected[b], start[b], UPDATE_TOLERANCE, spec, lr, steps)


def _flips_aside(claim: np.ndarray, expected: np.ndarray, start: np.ndarray, fraction: float, spec, lr: float,
                 steps: int) -> bool:
    """B within `fraction` of its change once the FLIP_SHARE of weights furthest from `expected` are set aside, and
    none of those further than two runs of `steps` Adam steps can be apart (LoraSpec.max_step each)."""
    d = np.abs(np.asarray(claim, dtype=np.float64) - expected)
    if not np.all(d <= 2 * spec.max_step(lr, steps) * (1 + 1e-6)):  # (NaN fails it too)
        return False
    k = min(d.size, int(np.ceil(FLIP_SHARE * d.size)))
    rest = np.partition(d, d.size - k)[:d.size - k]
    return np.linalg.norm(rest) <= max(fraction * np.linalg.norm(expected - start),
                                       np.finfo(spec.dtype).eps * np.linalg.norm(expected))


def replay_segment(job: TrainingJob, unit: WorkUnit, seg: int, before: np.ndarray, after: np.ndarray, backend=None) -> bool:
    """A checker's replay of one segment. A fine-tune's by the newest rule: from rule 4 (FINETUNE_FAST) it trains with
    finetune.train_segment_fast and rejects only past CHECK_SLACK times rule 3's bounds."""
    c = job.checkpoint_every
    fast = fast_training(job)
    expected = train_segment(job.spec, job.data, before, unit.seed, seg * c, c, job.lr, job.batch_size, backend,
                             fast=fast)
    if job.finetune:
        return adam_reproduces(after, expected, before, job.tolerance, job.spec, job.lr, c,
                               slack=CHECK_SLACK if fast else 1.0)
    return reproduces(after, expected, before, job.tolerance, job.spec)


def fast_training(job: TrainingJob, rule: int = FINETUNE_CHECK) -> bool:
    """Whether a job's units are trained and replayed by the fast trainer (finetune.train_segment_fast): a LoRA
    fine-tune's from rule 4. A decision model's (decision.py) keeps its own program."""
    return job.finetune and getattr(job.spec, "kind", None) == "lora" and rule >= FINETUNE_FAST


def anchor_holds(job: TrainingJob, before: np.ndarray, claim: np.ndarray, reference: np.ndarray) -> bool:
    """Rule 4, in a dispute over a segment: whether a claimed checkpoint is close enough to the op-by-op program's
    result from the same start (the reference its defender anchored the segment at, dispute.play) to stand or fall by
    that result's own trace. Rule 3's comparison (adam_reproduces) at its plain bounds, half what a checker allows, so
    a claim an honest checker rejected can't be anchored."""
    return adam_reproduces(claim, reference, before, job.tolerance, job.spec, job.lr, job.checkpoint_every)


# How far a canary (coordinator.py) moves one segment's update away from what the training did: 15-25%, so 15 to 25
# times UPDATE_TOLERANCE and every honest replay rejects it, yet no further than honest segments' updates vary in size
# from one segment to the next (about ±20% at batch size 32), so its size doesn't give it away. Near full-batch jobs,
# whose neighbouring segments differ by ~2%, it can still show; but so would any fake far enough off to fail safely.
CANARY_SCALE = (0.15, 0.25)


def plant_canary(job: TrainingJob, openings: dict, segments: list[int], draw) -> dict:
    """A canary's openings: a real reveal's for its challenged `segments`, with one segment's update rescaled. Version 1
    planted a lazy worker's fake, whose isotropic noise shows without a replay: honest updates to the output layer's
    biases sum to ~0 (each softmax gradient row does), noise doesn't. A rescaled honest update keeps that structure.
    The forged checkpoint ends a challenged segment and starts none, so only one segment is off. No training, so it's
    cheap for the coordinator: a vector sum and one hash. `draw` is a crypto.Draw from the round secret."""
    ends = [s for s in segments if s + 1 not in segments]
    bad = ends[draw.below(len(ends))]
    forged = rescale_update(job.spec, openings[bad][0], openings[bad + 1][0], draw)
    proofs = _swap_leaf({i: openings[i][1] for s in segments for i in (s, s + 1)}, bad + 1, params_hash(forged), job.n_segments + 1)
    return {i: (forged if i == bad + 1 else openings[i][0], proof) for i, proof in proofs.items()}


def rescale_update(spec, before: np.ndarray, after: np.ndarray, draw) -> np.ndarray:
    """`after` moved so that the update from `before` is CANARY_SCALE bigger or smaller: a canary's forged checkpoint,
    for a whole unit's segment (plant_canary) or a sharded unit's cell (shards.plant_cell)."""
    lo, hi = CANARY_SCALE
    scale, sign = lo + (hi - lo) * draw.below(2**20) / 2**20, 1 if draw.chance(0.5) else -1
    after = np.asarray(after, dtype=np.float64)
    step = after - before  # in place from here on: models can be a GiB a checkpoint
    size = np.linalg.norm(step)
    if not size:  # it didn't move at all: any direction will do
        step, size = np.ones_like(after), np.sqrt(after.size)
    # A difference under a rounding step of the job's precision passes as rounding (reproduces()), so a segment that
    # barely moved the weights is pushed at least four steps, or an honest checker would approve it and be slashed.
    step *= sign * max(scale * size, 4 * np.finfo(spec.dtype).eps * np.linalg.norm(after)) / size
    step += after
    return spec.round(step)


def _swap_leaf(proofs: dict[int, list], index: int, leaf: bytes, n_leaves: int) -> dict[int, list]:
    """Merkle proofs of the same openings once leaf `index` is replaced by `leaf`: every sibling on that leaf's path to
    the root takes its new hash, so they all still prove against one root (a new one) and a checker who compares them
    sees nothing amiss. Proofs are bottom-up (crypto.merkle_proof); `n_leaves` tells where a level was padded."""
    def on_path(i: int, level: int, width: int) -> bool:  # is i's sibling at `level` the swapped leaf's ancestor?
        j = (i >> level) ^ 1
        if j >= width:  # merkle_root pads an odd level with a copy of its last node, which is then its own sibling
            j = i >> level
        return j == index >> level

    path, node, width = [], h256(b"leaf", leaf), n_leaves
    for level, (sibling, is_left) in enumerate(proofs[index]):
        path.append(node)
        sibling = node if on_path(index, level, width) else sibling
        node = h256(b"node", sibling, node) if is_left else h256(b"node", node, sibling)
        width = (width + 1) // 2
    out = {}
    for i, proof in proofs.items():
        new, width = [], n_leaves
        for level, (sibling, is_left) in enumerate(proof):
            new.append((path[level] if level < len(path) and on_path(i, level, width) else sibling, is_left))
            width = (width + 1) // 2
        out[i] = new
    return out


def adam_impossible(spec, before: np.ndarray, after: np.ndarray, steps: int) -> bool:
    """Whether a fine-tune's segment can't have come from Adam, judged from its two checkpoints alone, no model: v can't
    shrink faster than beta2 a step, and m can't move further than the squared gradients added to v allow (by
    Cauchy-Schwarz). Honest work never trips it; canaries mustn't either (coordinator._finetune_canaries), and the
    "knowing" test checker uses it to try to dodge them, as a lazy checker who knows Adam would."""
    import math
    from .finetune import OPTIMIZERS
    b1, b2, _ = OPTIMIZERS[spec.optimizer]
    pm, pv = spec.parts[1], spec.parts[2]
    mb, ma = spec.round(before[pm]), spec.round(after[pm])
    vb, va = spec.round(before[pv]), spec.round(after[pv])
    floor = b2 ** steps * vb
    if np.any(va < floor * (1 - 1e-5) - 1e-30):
        return True
    reach = (1 - b1) * math.sqrt(sum((b1 * b1 / b2) ** j for j in range(steps)) / (1 - b2)) * np.sqrt(np.maximum(va - floor, 0))
    return bool(np.any(np.abs(ma - b1 ** steps * mb) > reach * (1 + 1e-3) + 1e-6 * np.abs(ma) + 1e-30))


def replay_cost(job: TrainingJob, n_segments: int) -> int:
    return n_segments * job.checkpoint_every * job.spec.flops_per_step(job.batch_size)


def replay_openings(job: TrainingJob, unit: WorkUnit, openings: dict, segments: list[int],
                    behavior: str = "honest", backend=None, stop=None) -> tuple[bool, int | None] | None:
    """A verifier's job. Returns (ok, first bad segment), or None if `stop()` turned true before a segment: a worker's
    checks give way once the verify phase is over, to its disputes (client.WorkerClient._answer)."""
    if behavior == "lazy":
        return True, None
    if behavior == "false_accuser":
        return False, segments[0]
    if behavior == "knowing":  # lazy, but rejects what Adam couldn't have produced (tests only: adam_impossible)
        bad = [s for s in segments if job.finetune and adam_impossible(job.spec, openings[s][0], openings[s + 1][0],
                                                                         job.checkpoint_every)]
        return (False, bad[0]) if bad else (True, None)
    for seg in segments:
        if stop is not None and stop():
            return None
        if not replay_segment(job, unit, seg, openings[seg][0], openings[seg + 1][0], backend):
            return False, seg
    return True, None


def full_replay(job: TrainingJob, unit: WorkUnit, start: np.ndarray, backend=None) -> np.ndarray:
    """Arbitration: recompute the entire unit, checkpoint by checkpoint as a worker does.
    Expensive, only used on disputes."""
    theta, c, fast = start, job.checkpoint_every, fast_training(job)
    for seg in range(job.n_segments):
        theta = job.spec.round(train_segment(job.spec, job.data, theta, unit.seed, seg * c, c, job.lr, job.batch_size,
                                             backend, fast=fast))
    return theta


def detection_probability(fake_fraction: float, q: int, n_segments: int | None = None) -> float:
    """Chance a replay spot-check of q segments hits at least one faked segment.

    challenge_segments draws q distinct segments of a unit's n_segments, so with n_segments given this is the exact
    chance, 1 - C(k - m, q) / C(k, q) for m = fake_fraction * k faked. Without it, it's 1 - (1 - f)^q, the chance
    for draws with replacement: never above the exact one, so a safe bound, but loose for small units (33.0% against
    37.5% for one faked segment of 8)."""
    if n_segments is None:
        return 1 - (1 - fake_fraction) ** q
    faked = round(fake_fraction * n_segments)
    q = min(q, n_segments)
    return 1 - math.comb(n_segments - faked, q) / math.comb(n_segments, q)
