"""Rules that came with block version 6: fine-tune check rule 4 (verification.FINETUNE_CHECK).

Workers train and checkers replay with the fast trainer (finetune.train_segment_fast: a step's chats together, with
autograd, in float32), which lands within rounding of the op-by-op program but not on its bits. Each of a claim's two
checkers replays its challenged segments, as before, and rejects only past verification.CHECK_SLACK times rule 3's
bounds.
In a dispute the defender anchors the disputed segment at the program's own result, the node holds the claim to that by
rule 3, and the game goes on over the program's trace as before (dispute.play).
"""
from __future__ import annotations

import unittest

import numpy as np

from vibehash import ledger
from vibehash.verification import CHECK_SLACK, FINETUNE_CHECK, FINETUNE_FAST, adam_reproduces

try:
    import torch
except ImportError:  # the checks on real training need PyTorch; the rest don't
    torch = None
if torch is not None:
    from tests.finetune_fixtures import TinyModel
    from tests import test_finetune as tf  # (its classes by module, so they aren't collected again here)
    from tests.test_finetune import tmpdir
    from vibehash import finetune as ft

needs_torch = unittest.skipIf(torch is None, "needs PyTorch")
LR = 5e-4  # the largest rate finetune.settings_for gives, where rule 3's bounds were measured


class VersionTests(unittest.TestCase):
    def test_block_version_6_brings_rule_4(self):
        """A node from before would refuse a rule-4 round and couldn't referee an anchored game, so the block version
        moves with the rule: such a node refuses the block, and its workers are told to upgrade."""
        self.assertEqual((FINETUNE_CHECK, FINETUNE_FAST), (4, 4))
        self.assertGreaterEqual(ledger.VERSION, 6)  # (version 7 followed, with no change to the checks)
        self.assertGreater(CHECK_SLACK, 1, "a checker rejects only what the referee, at the plain bounds, also would")


@needs_torch
class FastTrainerTests(unittest.TestCase):
    """The fast trainer on the tiny models, on the CPU, against the op-by-op program (finetune.train_segment)."""

    def setUp(self):
        self.tiny = TinyModel(tmpdir(self)).use(self)
        self.spec, self.data = self.tiny.spec(), self.tiny.dataset()
        self.start = self.spec.init_params()
        self.mid = ft.train_segment(self.spec, self.data, self.start, 7, 0, 4, LR, 8)  # moments built up from here

    def check(self, claim, start, step, slack=CHECK_SLACK):
        """A rule-4 checker's verdict on `claim`, four steps from `start` at `step`: its own fast replay, compared."""
        expected = ft.train_segment_fast(self.spec, self.data, start, 7, step, 4, LR, 8)
        return adam_reproduces(claim, expected, start, ft.TOLERANCE, self.spec, LR, 4, slack=slack)

    def test_every_family_trains_within_rule_3_of_the_program(self):
        """From zero moments and from moments built up, the fast trainer's segment passes rule 3 at its plain bounds
        against the program's (what the referee holds an anchored claim to), and so a checker's comparison too."""
        for family in ("qwen3", "qwen2", "llama", "smollm3"):
            with self.subTest(family=family):
                tiny = TinyModel(tmpdir(self), family=family).use(self)
                spec, data = tiny.spec(), tiny.dataset()
                start = spec.init_params()
                mid = ft.train_segment(spec, data, start, 7, 0, 4, LR, 8)
                for theta, step in ((start, 0), (mid, 4)):
                    exact = ft.train_segment(spec, data, theta, 7, step, 4, LR, 8)
                    fast = ft.train_segment_fast(spec, data, theta, 7, step, 4, LR, 8)
                    self.assertTrue(adam_reproduces(fast, exact, theta, ft.TOLERANCE, spec, LR, 4))
                    self.assertTrue(adam_reproduces(exact, fast, theta, ft.TOLERANCE, spec, LR, 4))
                    b = spec.parts[0]
                    self.assertLess(np.linalg.norm(fast[b] - exact[b]), 1e-3 * np.linalg.norm(exact[b] - theta[b]))

    def test_another_order_of_adding_changes_only_rounding(self):
        """A card short of memory adds a step's chats a few at a time: another order of the same sums."""
        for theta, step in ((self.start, 0), (self.mid, 4)):
            parts = ft.train_segment_fast(self.spec, self.data, theta, 7, step, 4, LR, 8, micro=3)
            self.assertTrue(self.check(parts, theta, step, slack=1.0))

    def test_cheats_fail_a_rule_4_checker(self):
        """What the fast trainer's latitude must not let through: another unit's batches, nothing run, half the steps,
        a doubled learning rate, and an honest segment pushed 5% of its change further (worker.NUDGE)."""
        from vibehash.worker import NUDGE

        s, d = self.spec, self.data
        for theta, step in ((self.start, 0), (self.mid, 4)):
            honest = ft.train_segment_fast(s, d, theta, 7, step, 4, LR, 8)
            self.assertTrue(self.check(honest, theta, step))
            b = s.parts[0]
            push = np.random.default_rng(1).normal(0, 1, b.stop - b.start)
            nudged = honest.copy()
            nudged[b] += push * NUDGE * np.linalg.norm(honest[b] - theta[b]) / np.linalg.norm(push)
            cheats = {
                "other batches": ft.train_segment_fast(s, d, theta, 8, step, 4, LR, 8),
                "nothing run": theta,
                "half the steps": ft.train_segment_fast(s, d, theta, 7, step, 2, LR, 8),
                "doubled rate": ft.train_segment_fast(s, d, theta, 7, step, 4, 2 * LR, 8),
                "nudged": nudged,
            }
            for name, claim in cheats.items():
                with self.subTest(cheat=name, step=step):
                    self.assertFalse(self.check(claim, theta, step))


@needs_torch
class Rule4RoundTests(unittest.TestCase):
    """Rounds by rule 4 on the tiny model, driven by hand and replayed from their records (NodeFreeRoundTests')."""

    if torch is not None:
        network = tf.NodeFreeRoundTests.network
        round = tf.NodeFreeRoundTests.round
        _answer = tf.NodeFreeRoundTests._answer
        _play = tf.NodeFreeRoundTests._play
        replays = tf.NodeFreeRoundTests.replays
        results = tf.NodeFreeRoundTests.results

    def test_checkers_replay_every_challenged_segment_and_honest_work_is_accepted(self):
        """Each claim's two checkers replay all of its challenged segments, so none of them goes unseen; every honest
        claim is accepted with no dispute, and the round replays."""
        from vibehash.tasks import Verdict

        self.network([("honest", "honest")] * 5, lr=LR, canaries_per_round=1)
        rep = self.round()
        self.assertEqual(rep.record["rules"]["finetune_check"], 4)
        self.assertFalse(self.disputed)
        self.assertTrue(rep.results and all(res.verdict == Verdict.ACCEPTED for res in rep.results))
        by_claim = {}
        for t in self.tasks.values():
            if t.kind == "check":
                self.assertEqual(sorted(t.openings), sorted({i for s in t.segments for i in (s, s + 1)}))
                if not t.canary:
                    by_claim.setdefault((t.unit.unit_id, t.submitter), []).append(tuple(t.segments))
        self.assertTrue(by_claim and all(len(v) == 2 and v[0] == v[1] for v in by_claim.values()), by_claim)
        want = min(self.proto.coord.config.challenge_segments, self.job.n_segments)
        self.assertTrue(all(len(v[0]) == want for v in by_claim.values()), by_claim)
        self.replays([rep])

    def test_a_false_accuser_loses_to_an_anchored_defence(self):
        """A checker that rejects everything opens a game over each claim it checks. Each defender, which trained with
        the fast trainer, anchors the segment at the program's result; the node finds its claim within rule 3 of it;
        the accuser finds no op to refuse and withdraws. Every honest claim is accepted, and the round replays,
        anchors and all."""
        self.network([("honest", "honest"), ("honest", "honest"), ("honest", "false_accuser")],
                     lr=LR, replication_rate=0.0, canaries_per_round=0)
        liar = self.workers[-1].address
        rep = self.round()
        self.assertTrue(self.disputed)
        mine = [g for g in self.games.values() if g.challenger == liar]
        self.assertTrue(mine and all(g.outcome == "withdrawn" for g in mine), [(g.outcome, g.detail) for g in mine])
        anchors = rep.record["checks"].get("anchor", {})
        self.assertTrue(anchors and all(anchors.values()), anchors)
        self.assertEqual(set(anchors), {g.gid for g in mine})
        for (uid, worker), res in self.results(rep).items():
            self.assertEqual(res.verdict.value, "accepted", res.detail)
        self.assertNotIn(liar, {s[0] for s in rep.slashes} - {liar})
        self.replays([rep])

    def test_a_nudged_update_is_caught_and_cant_be_anchored(self):
        """A worker that pushes each segment 5% further than its training took it (worker.NUDGE): its checkers'
        replays reject it, and in the game its honest re-run of the program, the only anchor it can defend, is
        further from its claim than rule 3 allows. It loses at once, is slashed, and the round replays."""
        self.network([("honest", "honest"), ("honest", "honest"), ("nudge", "honest")],
                     lr=LR, replication_rate=0.0, canaries_per_round=0)
        cheat = self.workers[-1].address
        rep = self.round()
        self.assertTrue(self.disputed)
        res = self.results(rep)
        cheats = [v for k, v in res.items() if k[1] == cheat]
        self.assertTrue(cheats and all(v.verdict.value == "failed_replay" for v in cheats), [v.detail for v in cheats])
        self.assertTrue(all("isn't within rule 4" in v.detail for v in cheats), [v.detail for v in cheats])
        self.assertIn(cheat, {s[0] for s in rep.slashes})
        self.assertNotIn(cheat, rep.block.summary.worker_flops)
        for k, v in res.items():
            if k[1] != cheat:
                self.assertEqual(v.verdict.value, "accepted", v.detail)
        self.assertFalse(any(rep.record["checks"]["anchor"].values()))
        self.replays([rep])

    def test_a_defender_that_wont_anchor_loses_on_an_op(self):
        """A nudging worker that keeps its claim as the segment's end rather than anchor where the program ends must
        defend a trace that ends there: the challenger finds the step that doesn't, and the referee refuses an op."""
        from tests.protocol import _Blobs
        from vibehash.program import Program
        from vibehash.tracer import Party

        self.network([("honest", "honest"), ("honest", "honest"), ("nudge", "honest")],
                     lr=LR, replication_rate=0.0, canaries_per_round=0)
        cheat = self.workers[-1].address
        coord = self.proto.coord

        def moves(g, who):
            if who != cheat or g["turn"] != "split" or not g["anchor"]:
                return "default"
            job = coord.job(coord.r.job_id)
            party = Party(ft.runtime(job.spec, job.data, "cpu"), job.spec, job.data, _Blobs(coord))
            honest = party.split(Program.of(job, int(g["seed"])), g)
            return {"split": honest[:-1] + [g["b"]]}  # the program's states, ending at the nudged claim

        rep = self.round(moves=moves)
        lost = [g for g in self.games.values() if g.defender == cheat]
        self.assertTrue(lost and all(g.outcome == "challenger" for g in lost), [(g.outcome, g.detail) for g in lost])
        self.assertTrue(all("isn't within rule 4" not in g.detail for g in lost))
        self.assertIn(cheat, {s[0] for s in rep.slashes})
        self.replays([rep])


if __name__ == "__main__":
    unittest.main()
