# Public training, private test: business fine-tunes that never show the network a customer's data

**Status: a design, not code.** Where it says *today*, there is a file to read on `main` (release 0.5.31). Where it
says *to build*, there isn't yet. The plan needs no change to the chain's rules: every step on the network is a
decision-model fine-tune job as it exists today (DESIGN.md §8, "Decision models"). Facts and assumptions are labelled
apart; the assumptions are what Phase 0 measures.

## The problem

A business wants a System 1 decision model like Laya that routes its tickets, tags its clauses or sorts its messages.
Its labelled examples are the valuable and sensitive part. Today a fine-tune on the network shows them to strangers:

- **Fact.** `vibehash train` lays the rows out as token ids (`decision.prepare`) and posts the dataset with the job.
  Workers download it to train, check and score. The tokenizer is public, so token ids are the text.
- **Fact.** `--model-access owner` closes only the finished weights, and only where every node runs it. Workers still
  receive the training data and the checkpoints (docs/OPERATIONS.md).
- **Fact.** The draft service offer (a tuned model that has to beat the starting model on the customer's own test,
  or a full refund) promises the data stays on our machines. Today that promise and the network can't both hold.

So today the business product can't use the network. This plan makes it use the network for the part that is not
sensitive, the bulk of the training, and keeps every real row off it.

## The idea

1. The customer gives the task: the labels, a description of each, the question, and a handful of examples per
   label.
2. A generator writes a **synthetic training set**: thousands of realistic, labelled messages, none of them real.
3. The **public network trains on the synthetic set**, as an ordinary decision job. Workers see invented messages
   and the label names, nothing else.
4. Optionally, a short **private polish** on the real examples runs on a machine the customer trusts.
5. The **private test** is the customer's own labelled rows. It is scored on a machine the customer trusts. The
   pass/fail promise is decided on it, and only on it.

What each party sees:

| | Real rows | Label names, question | Synthetic rows | Public weights | Polished weights |
|---|---|---|---|---|---|
| Network workers | never | yes | yes | yes | never |
| Generator's LLM provider | the seed examples only | yes | yes | no | no |
| Operator (us) | only if the customer has us score | yes | yes | yes | if we polish |
| Customer | yes | yes | yes | yes | yes |

**The task itself is public.** Label names like `card_dispute_chargeback` tell a worker what kind of business this is.
That is the price of the network. A customer who can't accept it gets a private run (one machine, `agents/train_local.py`
or a local `vibehash testnet`), at a higher price, and the offer says so plainly.

**Fact.** Anyone can check that no real row went to the network: the posted dataset is public, so the customer can
decode it and search it for their own rows. A leak-check command (Phase 2) makes that one line.

## What is unknown, and what Phase 0 decides

The plan rests on one assumption: **a Laya fine-tune trained on synthetic rows gets close to one trained on real
rows.** Nobody has measured it here. Three outcomes, three products:

| Synthetic-only vs real-data accuracy on the private test | Product |
|---|---|
| Within about 3 points | Public synthetic training alone. Simplest; the real data never leaves the customer. |
| Further behind, but the private polish closes most of the gap | Public synthetic training, then a private polish. |
| Neither closes it | The network trains on public data only. The business product runs privately and pays no miner. |

The 3-point bar is a starting proposal, not a measured threshold. The owners set it.

## Phase 0: measure on public data (no customer, no network)

Run every arm on one GPU with the same trainer the network runs. Training on the network is the same arithmetic,
checked (DESIGN.md §8), so the network adds nothing to this measurement but time.

**Data.** Banking77 and CLINC150 (CLINC150 has an out-of-scope class, which tests whether the model learns to say
"none of these"). Treat each benchmark's official test split as the private final test. From its train split, take
the seed examples (k per label) and a private dev set, and keep the rest for the real-data arm.

**Arms.**

| Arm | Trained on |
|---|---|
| A. Base | nothing (zero-shot Laya) |
| B. Real | the whole real train split (the existing laya-banking77 and laya-clinc150 recipe) |
| C. Synthetic, labels only | synthetic rows written from the label names and descriptions, no seeds |
| D. Synthetic, with seeds | synthetic rows written with k = 5 real examples per label |
| E. D + polish | D, then a short private fine-tune on the same k seeds per label |
| F. D + full polish | D, then a private fine-tune on the whole real train split |

Also vary the synthetic set's size (for example 50, 200 and 1,000 rows per label) on D, to see where it levels off.

**Metrics, all on the private final test.**
- Accuracy, log loss, Brier score and expected calibration error (`decision.calibration`, today).
- **Coverage at a target precision**: the share of messages the model answers on its own when it may answer only
  above a confidence threshold picked on the dev set, and how many of those it gets right. This is the number a
  support team buys ("answers half of messages with 98.8% of those right", the laya-banking77 figure).
- Each with its 95% range, as the agents' results page already does.

**Contamination check.** Banking77 and CLINC150 are public and old, so the generator's LLM has likely read them. It
could copy test messages into the "synthetic" set and make the synthetic arms look better than they will on a real
customer's data. Before training, compare every synthetic row with every test row (normalised text and word 8-gram
overlap), drop near-copies and report how many there were. Then repeat arm D on a third task the generator can't have
seen: a small labelled set written for this measurement by people, never published.

**Cost (estimate).** Laya is 421M weights with rank-16 adapters, so each arm is minutes to an hour on a 12 GB card.
The generator's calls for six to nine synthetic sets are the larger cost. Not measured.

**Done when** there is a table of arms by metric for both benchmarks and the unseen task, with the contamination
counts, written into this file with the decision it leads to.

## Phase 1: the synthetic data generator (to build, in `agents/`)

**Today.** The Job Architect (`agents/architect.py`) writes chats for chat models only. Its split, where the LLM does
the fuzzy part and code checks every value before anything is spent, is the right shape for classifiers too. Nothing
in `agents/` knows Laya or labelled rows.

**To build:** a classifier mode that writes a CSV and a `labels.json` that `vibehash train --base
convaiinnovations/laya` takes as they are (`decision.read_rows`, `decision.read_descriptions`).

What it asks the LLM for, per label:
- messages in the customer's channel (chat, email, SMS, a form field), at the lengths and the level of mess real
  messages have: typos, missing punctuation, two questions in one, the wrong word for the thing;
- varied senders and situations, set by code from a list rather than left to the model, so the set doesn't collapse
  onto one voice;
- **hard cases near each label's border**, written in pairs with the neighbouring label, since those are what a model
  gets wrong;
- for a task with "none of these", off-topic and near-topic messages labelled out of scope.

What code checks before anything is posted:
- **Label agreement.** A second model labels each synthetic row blind. Rows where it disagrees with the intended label
  are dropped, and the drop rate per label is reported (a high rate means the label's description is unclear).
- **Duplicates.** Near-copies within the set go (normalised text, 8-gram overlap).
- **No real row in the public set.** Every synthetic row is compared with every real row the customer gave, test
  sets included, and near-copies are dropped. This runs on the private side, before the job is posted.
- **Balance.** Each label gets its share, and the counts are shown.
- **Fit.** The options fit Laya's question budget whole (`decision.prepare` already refuses labels that come out the
  same), and no message is cut short.

**Where the seeds go.** The seed examples are sent to the generator's LLM provider (today Meta's Model API, through
`agents/llm_call.py`). That is a real disclosure and the offer has to say so. Two ways to shrink it, for the owners to
choose: let the customer rewrite or pick the seeds, or run the generator on an open model on our own machine.

**Tests:** `tests/test_agents.py`, against the fake Muse server it already runs on loopback for the Architect.

## Phase 2: the private scorer and the leak check (to build, in `vibehash/`)

**Today.** `decision.probabilities` scores items with the job's own ops, and `decision.calibration` reports accuracy,
log loss, Brier and ECE. `decision.prepare` lays rows out exactly as the job did, but always holds back a tenth.
`vibehash predict` reads only tabular models (`tabular.load_model`), not Laya checkpoints.

**To build:**
- **`vibehash predict` for a downloaded Laya checkpoint**, with a `--score` mode for a labelled CSV. It lays the rows
  out with the job's label order and budgets (pinned in the spec), scores every row (no hold-back), and prints the
  metrics above with their ranges and the coverage at a precision the user names. It runs on the customer's machine
  and sends nothing anywhere. That makes the customer's own test something the customer can run.
- **A leak check**: given a job id and a CSV, download the job's posted dataset through `NodeClient`, decode it with
  the pinned tokenizer, and report any row of the CSV that appears in it, exactly or nearly. It answers "did any of
  my data go to the network?" with evidence.
- Both are node-local tools, not chain rules, and change no wire format.

**Tests:** a new test module per new module, on the tiny Laya-shaped model `tests/decision_fixtures.py` already
builds.

## Phase 3: the private polish (to build)

Only if Phase 0 says it pays.

- **Temperature on the dev set.** The download resets Laya's fitted temperatures to 1, because they were fitted to the
  base (`decision.export_merged`). Fitting one temperature on the customer's private dev set is seconds of work, sees
  nothing but the dev set, and should help calibration and so the coverage figure. Measure it in Phase 0 as an extra
  column; it is the cheapest win available.
- **A short fine-tune on the real rows,** starting from the merged checkpoint `job download` gives. Two ways, to be
  chosen by measurement: Laya's own single-GPU recipe (the `laya` package trains every weight, and `laya.Agent`
  already loads the merged folder), or a `vibehash testnet` on the private machine. The second needs `train --base`
  to accept a local folder; today it takes a Hugging Face repo and pins its commit (`decision.model_manifest`), so
  that would be a change.
- The polished model never goes to the network. Its receipt (settings, hashes of the data and the weights) stays with
  the customer.

## Phase 4: keeping the score honest (to build, in `agents/dispatcher.py`)

The dispatcher repairs a run until it reaches the level asked for. A repair loop that reads the test score slowly
fits the test, and the score it reports stops meaning anything. So:

- **Two private sets.** A *dev* set the repair loop may read as often as it likes (to rewrite label descriptions,
  regenerate weak labels' synthetic rows, pick the confidence threshold). A *final* set scored **once**, on the model
  that ships. The refund promise is decided on the final set alone.
- **Commit to the final set first.** Record its SHA-256 before any training. A later claim about the score then
  comes with proof the test didn't change after the results were seen. Where the hash is recorded is open: in the
  run's receipt is free; on the chain would need a place in a transaction, and a change to the job spec would be a
  wire change under CLAUDE.md's consensus rules, so the receipt comes first.
- **Report dev and final apart,** as the agents' results page already reports the last round and not the best one.

## Phase 5: the offer (not code)

- **Sell the outcome.** "Answers or routes X% of your messages on its own, Y% of those right, on your own test,"
  rather than "a fine-tuned model".
- **Say what goes where,** with the table at the top of this file in the offer itself.
- **Compare with the obvious alternative.** Buyers ask why not call a frontier model's API. Measure it on the same
  private tests (accuracy, coverage at the same precision, cost per million messages, latency, whether it runs on the
  customer's own server) and publish the table either way.
- **Who scores the final test** is a choice for the owners:
  - *the customer scores it* with `vibehash predict --score`: no real row ever leaves them, but they could misreport
    a score to get a refund;
  - *the operator scores it*: the data comes to us and stays off the network, and the score can't be gamed by either
    side without the committed hash showing it.

## What the network gets out of it, honestly

- **Fact.** A 421M encoder with rank-16 adapters trains in minutes to an hour on one gaming card. For one customer, the
  network doesn't save much time or money over a single rented GPU.
- **Assumption.** What it adds is a public, checkable record of what was trained on what (the dataset hash, the base's
  commit, every round), and paid work for miners that someone outside the project actually wants. A business demand
  for training is what a proof-of-useful-work chain has been missing.
- The pitch to customers rests on accuracy, cost and privacy. The pitch to miners rests on the demand. Neither should
  claim the other's reasons.

## What has to be true on the network first

- **Fact.** A decision job runs on any chain whose blocks are version 5 or later (DESIGN.md §8). The public network
  takes one once every validator runs a release with version 5.
- **Fact, and a risk.** The referee's bounds for decision models' ops were measured on a tiny Laya-shaped model, on
  the CPU and one GPU. At the real Laya's sizes, or on another GPU generation, an honest worker could lose a dispute it
  should win. The first public decision jobs need watching for disputes that end against honest work, before any
  customer's job depends on them.

## Open questions for the owners

1. The bar in Phase 0: how close synthetic-only has to come to real-data training to ship it alone.
2. The generator: Meta's Model API (the seeds go to Meta) or an open model on our own machine.
3. Who scores the final test, the customer or the operator.
4. Whether to offer opaque labels (`option_17` instead of `card_dispute_chargeback`) to hide the business from
   workers. Laya reads the label text, so this likely costs accuracy; Phase 0 can measure it as one more arm.
5. Where the final set's hash is recorded.

## Not known yet

- How the published laya-banking77, laya-clinc150 and laya-ledgar models were trained (on the network or on one
  GPU) and from which code. Their Hugging Face cards should say; arm B should reproduce their numbers first, so the
  other arms are compared with something measured here.
- Whether the referee holds at the real Laya's sizes on GPU generations other than the one measured.
