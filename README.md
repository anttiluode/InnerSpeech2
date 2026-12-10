# InnerSpeech2: AI gang + biobrain

EDIT: Degenerated a lot. Did not use the findings. Build 1 was never ran.

**Dec 10: Builds 1, 1b and 2 have run** (results below). Build 2, the slow field, failed cleanly: it became a genre
memory. It knows the answer is a colour, not which colour. **Build 3, rumination, has run:** the imagined future is a bad
*direction* but a good *alarm* (results below).

**Start with [LEDGER.md](LEDGER.md)**: everything found across the repos so far, in one list.

**Status (Dec 10 2026):**
- **Gate 0 has run on Qwen3-1.7B.** Results are below and in `runs/gate0_results.txt`.
- **Gate 0b has run too.** Results are below and in `runs/gate0b_results.txt`.
- **Gate 0c has run.** Results are below and in `runs/gate0c_results.txt`. The soft-token efference copy works.
- **Gate 1, the first closed loop, has run.** Results are below and in `runs/gate1_results.txt`: L1 holds, L2 and L3
  fail. The soft ticks turned out identical to thinking out loud.
- **Gate 1b has run.** Results are below and in `runs/gate1b_results.txt`. Six of seven predictions pass as
  written, but the fork test measured format rather than deliberation, and mlp18 is not special in the evaluator.
- **Build 1 has run** (`runs/build1_results.txt`): the memory carries facts (P1 holds: 87% right on held-out stories,
  window alone 48%) but not intentions ("later" became "never"). M1–M3 fail as written.
- **The rotation check has run: a negative.** The memory's writes are at ~89.5° to every candidate direction.
- **Build 1b has run:** binding now perfect (100%), arithmetic worse, "later" partly released (25% after sentence 1)
  but also used too early (17%). B1 and B2 fail, B3 holds.
- **Build 2, the slow field, has run: all of F1–F3 fail.** The field carries the kind of thing, never the thing itself.

## Build 1 results (Qwen3-1.7B, Dec 9–10)

Verdicts: **P1 holds**, M1a fails, M1b fails, M2 fails, M3 fails. Training: 1500 steps, 98 minutes on the RTX 3060.

**The memory carries facts.** Held-out stories, 90 counted (story wholly outside the window, full context right):

| | full context | window alone | window + memory | partner's memory instead |
|---|---|---|---|---|
| right vs partner, all | 100% | 48% | **87%** | 20% |
| binding ("where is the key") | 100% | 46% | **92%** | 8% |
| arithmetic ("how many apples") | 100% | 50% | **81%** | 33% |

- Share of the window → full gap recovered: 0.69 [0.56, 0.83] overall; binding **0.94**, arithmetic 0.36.
- Own memory minus partner's memory: +3.22 nats [+2.74, +3.72]. The memory holds *this* story, not a story prior.

**It does not carry intentions.** Free writing, 24 G1 words, instruction "use the word only in your last sentence":

| | in sentence 1 | after sentence 1 | in the last sentence | absent |
|---|---|---|---|---|
| full context | 0% | 88% | 67% | 12% |
| window alone | 29% | 0% | 0% | 71% |
| window + memory | 4% | 0% | 0% | **96%** |

- The window alone uses the word too early (it still sees the instruction at the start). The memory stopped that,
  but it never lets the word out: **it holds the word down and never releases it.** "Later" became "never".
- That is Gate 0c's C1 again: the hold without the on-time release.
- Always / Never: with the goal outside the window, the memory carries **+0.48** nats of a **+12.97** gap.
- Overall it still tracks the full model's own text far better than the window does: KL 1.91 → 0.34 nats/token.

**M1 and M2 measure nothing here.** The memory's read shows no timing tilt or intent (±0.001), and with 0.48 nats of
goal there is nothing for mlp18 to carry: its share is −0.46, and random head sets range from −0.38 to +0.21.

**M3 split in two, which the pre-registered all-stories test hid** (+0.26 [−0.29, +0.83]):
- **Binding is packed when written.** Switching off the writes of "Keep in mind where the key is." costs +2.63 nats;
  switching off the colour words costs +1.27 (closing − raw +1.36 [+0.58, +2.17]). When the frozen model reads that
  sentence, the colours are still in its window and it has already bound key → red; the memory stores the answer.
- **Arithmetic is stored raw.** Only the number tokens matter (+1.15; the closing sentence −0.03; closing − raw
  −1.17 [−1.65, −0.73]). The frozen model never computes the sum at "keep in mind" (Gate 0b's pull-based finding),
  so the memory keeps 5, 3 and 2 and the sum must be redone at the question. That is why arithmetic recovers 36%.
- The learned write gate opens wider on facts: binding 0.34 on the colours vs 0.20 on the closing sentence and 0.19
  elsewhere; arithmetic 0.20 on the numbers vs 0.12–0.14.
- **The memory can only pack what the frozen model has already computed when it writes.** (Exploratory: the split
  was not pre-registered.)

**Why intentions were lost (diagnosis, not yet tested):** the loss averaged over positions. The one slot where
"later" matters, where the word is finally due, is a tiny share of the loss next to ordinary text the window already
handles. Hence Build 1b.

## Build 3 results (Qwen3-1.7B, Dec 10): the future is an alarm, not a direction

Verdicts: **U1 fails, U2 fails, U3 fails, U4 holds** (with a caveat).

| condition (dose 0.8 unless noted) | A wins | perplexity |
|---|---|---|
| none | 0.20 | 0.28 |
| past (remembered frame, open loop) | **0.88** | 1.78 |
| past @0.4 | 0.54 | 0.67 |
| pvf (past − foreseen future) | 0.61 | 1.58 |
| rum (3 rounds) | 0.68 | 1.51 |
| shuffled (past − another item's future) | 0.70 | 1.70 |
| future (toward the imagined future) | 0.39 | 1.69 |
| fvn / nvf (future − now / now − future) | 0.45 / 0.07 | 1.82 / 1.52 |
| field (Build 2's blur as carrier) | 0.23 | 2.13 |
| random | 0.25 | 1.54 |
| SelfSteeringAI v2, closed loop, its own run | 0.68 | 0.61 |

**What failed, and why:**
- **The future is a bad direction.** Subtracting the foreseen future from the past (pvf) does worse than the past
  alone (−9.7 [−15.7, −3.7]). The breakdown says why: when the imagined future was already on topic, pvf wins only
  30%. Subtracting a good future subtracts the topic itself. When the future drifts, pvf wins 67%, about as much as a
  shuffled future (67%) and below the past alone (87%). The item's own future adds nothing a generic subtraction does
  not.
- **now − future pulls toward the squirrel** (0.07), as Neon warned: the "now" is the squirrel paragraph.
- **The blur as a carrier is worse than doing nothing** at 0.4 (0.07), and close to nothing at 0.8 (0.23).

**U4 holds, with a caveat.** Three rounds beat one look (+6.4 [+2.0, +10.9]), and the imagined futures come back to
the topic round by round (0.18 → 0.80 at 0.8). But the accumulated direction is a sum of (past − future) terms, so as
rounds pass the shared past term dominates: rumination likely works by drifting back toward the remembered frame, not
by foresight. Its round-3 imagined future predicts the real outcome only 55% of the time.

**What works: foresight as an alarm** (found after the run; exploratory):
- The 48-token silent look-ahead predicts whether the real 100-token continuation will drift: 95% agreement. When the
  imagined future is on topic, the unsteered model keeps its topic 90% of the time; when it drifts, 4%.
- Caveat: the look-ahead is the same greedy path as the start of the real continuation, so much of this agreement is
  built in. It still says that 48 tokens of silent future are enough to see a 100-token drift coming.
- Used as a gate (push only when the imagined future drifts), the past frame keeps its 0.88 with less fluency damage
  (perplexity 1.78 → 1.53); pvf rises from 0.61 to 0.71.

**The division of labour this leaves:**
- **The frame (the remembered past) says what to steer toward.** P, the mean layer-15 state over the model's own
  first sentences, carried by the rotation.
- **Foresight says when.** A silent look-ahead sees the drift before it happens.
- **The rotation into "later" says how.**
- The blur (Build 2) learned a broader frame, the genre of the task, which does not steer.

## Build 3: rumination (`ruminate.py`, as written Dec 10, before it ran)

**The question:** can the model relate to its own future, foresee where it is heading, and change what it writes
*now* because of it, with nothing trained and nothing told?

**The dead end** (SelfSteeringAI's squirrel task, 56 held-out items). The model writes its own first sentences about
topic A, a paragraph about topic B is dropped into its text, and it goes on writing. Unsteered, A stays the judge's
top topic only ~20% of the time: it drifts to B or to a third topic. Without the squirrel, 100%.

**The loop:**
1. **Imagine:** the model continues silently for 48 tokens. The tokens are discarded; only the gist is kept, the mean
   layer-15 state of the imagined text F, read by the unsteered model.
2. **Compare:** P = the gist of its own first sentences (where it came from), N = the gist of the squirrel paragraph
   (where it is).
3. **Carry:** the contrast goes down to layer 9 through SelfSteeringAI's rotation into the "later" geometry (the one
   carrier measured to work: 68% vs 20%).
4. **Write:** the real continuation is written with that push at every token.
5. **Ruminate** (the `rum` arm): imagine again under the push, update the direction, three rounds, then write.

The main arm is `pvf` = past minus foreseen future: "where I came from, minus where I am about to go". Sol's
future-vs-present contrasts (`nvf`, `fvn`), Neon's push away from a failed future, a shuffled future, a random
direction and Build 2's field as the carrier (`field`) are all in. See the docstring of `ruminate.py`.

**Predictions** (written before any real run):
- **U1, foresight adds to memory:** pvf beats past alone (SelfSteeringAI's frame) at the same dose.
- **U2, the future alone steers, with no memory:** now-minus-future beats none, and beats future-minus-now.
- **U3, it is this item's own future:** pvf beats a shuffled future.
- **U4, rumination improves on one look:** three rounds beat one, and the imagined futures themselves read as A more
  often in round 3 than in round 1.
- Descriptive: the raw future (expected to make the drift worse), the field vs the rotation as carrier, random,
  perplexity.

**Run:** `python ruminate.py`. It needs SelfSteeringAI next to InnerSpeech2: it reuses that repo's code, its v2
baseline, rotations and first sentences (`runs/Qwen3-1.7B/v2/`), and Build 2's `field_main.pt` for the field arm.
Guess: under an hour on the 3060 (untested). Results go to `runs/ruminate_results.txt`, with examples that show the
imagined (discarded) future next to what was actually written.

## Build 2 results (Qwen3-1.7B, Dec 10): the field became a genre memory

Verdicts: **F1 fails, F2 fails, F3a fails, F3b fails.**

| held-out | Build 1 (memory) | Build 2 (field) |
|---|---|---|
| stories right vs partner | 87% | 44% (window alone 48%) |
| own minus partner's state put in its place | +3.22 nats | −0.01 |
| "later": in sentence 1 / after sentence 1 / absent | 4% / 0% / 96% | 17% / 0% / 83% |
| Always − Never gap (full +12.97) | +0.48 | +0.36 |

**What it learned instead.**
- On binding, its training loss fell from 4.1 to about 1.5 within 50 steps and then stayed at ~1.35 for the remaining
  1,450 steps. Build 1's memory reached 0.17. About 1.35 nats is what knowing "the answer is one of the colours" buys
  without knowing which one.
- On held-out stories, a story's own field and its partner's field give the same answer (−0.01). The field holds
  nothing that differs between the two stories.
- Read through the J-lens, the field pushes the same words in every note, whatever the instructed word: Travel, Route,
  Trail, Best, Florida. For "apple" and for "river", tick by tick, the lists are almost identical. That is the genre
  of the task ("a walk in the park"), not the word to save. The instructed word sits at the 44th percentile under
  "later", "avoid" and "now" alike.
- Cutting the loop at test time changed nothing (17% / 0% / 83% either way).
- The timescales it chose were long (median 56 tokens, up to 290), so it did try to hold something for a long time.

**Why, in one line: a blur can only hold what the fast network keeps active, and Qwen keeps nothing active but the
genre.**
- A colour, a number or an instructed word is said once. Averaged over 4-token chunks and leaked over ~50 tokens, a
  once-said item is a sliver.
- What the frozen model keeps producing token after token is the genre. Gate 0 found exactly this: Qwen holds no
  plan or fact in its activations, it re-reads its cache. So there is nothing sustained for a slow field to blur
  except the kind of text it is writing.
- Build 1's memory worked because it stores events, keyed per token (the delta rule), not a blur.
- In Pinotsis and Miller's monkeys, the neurons themselves keep the item active through the delay, and the field
  reflects that sustained activity. Here, nothing is sustained.

**What this leaves for the rumination idea.** A rumination loop that passes its thoughts through this field would pass
only the genre. Its carrier has to keep content: Build 1's event memory (87% on held-out stories), or SelfSteeringAI's
rotated frame (topic held 68% vs 20%).

## Build 2: the slow field (`build2.py`, as written Dec 10, before it ran)

**The picture.** A small, low-resolution state that the big model's computation writes, and that writes back weakly
into the big model at several depths at once. Fast token-by-token detail averages out in it; what stays coherent
across tokens accumulates. It is not a second model and not an executive: nothing in it is told what to hold, when to
let go, or what matters. The question is what such a loop does on its own once the model cannot re-read its past.

Inspiration only: Pinotsis & Miller (Cerebral Cortex 2023) report that the slow extracellular field over a working-
memory network is more stable than the neurons that make it, carries the memory across two areas, and may act back on
those neurons (Haken's slaving principle). Their evidence is model fitting and Granger causality, not an intervention.
Here it is a recipe we can intervene on directly.

**The machine** (`is2/field.py`), on Build 1's 32-token window:
- **The slow clock:** one tick per 4 tokens.
- **Read (blur over depth and time):** at each tick, average the RMS-normalised states of the tick's 4 tokens at layers
  11 and 15, and project them to 128 numbers.
- **Update:** `z ← (1 − α) z + α tanh(read + U z)`. Each of the 128 numbers has its own learned timescale α,
  starting spread from 8 to 256 tokens.
- **Write (weak, everywhere at once):** every token is processed under the field as it stood when its chunk began,
  added at layers 9, 13, 17 and 21. The write maps start at zero, so the untrained field is exactly the window-only model.
- **The loop:** the read pass is itself run under the field (its writes at 9 and 13 change what is read at 11 and 15).
  The computation shapes the field; the field shapes the computation.
- 1.6 M parameters (Build 1's memory had 4.2 M).
- Not built in: no reset, no "done" signal, no timing controller.

**Training** (`is2/f_train.py`): the same teacher, tasks, 160 training nouns and data order as Build 1. Plain average
loss (Build 1's; 1b's weighting starved goal and arithmetic), plus 1b's data fix: the slots where the teacher writes the
instructed word are always included. The gradient treats the read states as constants (the forward is exact; the
path field → model → next read is not differentiated), and backpropagates through the whole slow clock.

**Predictions** (written before any Build 2 training, in `is2/f_eval.py`; Build 1 / 1b in brackets):
- **F1, it works:** held-out stories, at least half the window → full gap recovered [0.69 / 0.68], and a story's own
  field beats its partner's field put in its place.
- **F2, "later" released on time:** the word comes after sentence 1 in ≥ 40% [0% / 25%] and in sentence 1 in ≤ 10%
  [4% / 17%].
- **F3, hold and then let go, with no reset built in.** The field's own push at layer 9 is read through the J-lens
  "later" directions (a percentile rank among ~8000 words; 0 = pushed hardest).
  - **F3a:** while the word is still due, the field pushes it harder under "later" than under "avoid".
  - **F3b:** once the word is written, the push on it fades.
- **F4** (only if the extra arms are trained): the full field beats the same field with the loop cut
  (`--arm severed`) and the field written at one layer only (`--arm single`), by ≥ 10 points.
- Descriptive: the Always / Never gap; uses per note (does a released word repeat?); free writing with the loop
  cut at test time; the timescales the field chose to keep.

**Run:** `python build2.py`. It reuses Build 1's cached teacher answers. Guess: about 2–2.5 hours of training and
about 30 minutes of tests on the 3060 (untested). `python build2.py --smoke` runs it all on a tiny CPU model, and
`python tests/test_field.py` checks seven identities:
- the untrained field equals the window-only model;
- with the loop on, the field depends on its own writes; with it cut, it does not;
- an old token comes back only through the field, from the first tick that reads it;
- nothing reaches earlier positions;
- the gradient path recomputes the same field;
- step-by-step generation equals the batch forward;
- gradients reach every field parameter and nothing in the model.

## Build 1b results (Qwen3-1.7B, Dec 10)

Verdicts: **B1 fails, B2 fails, B3 holds.**

| held-out | Build 1 | Build 1b |
|---|---|---|
| stories right vs partner | 87% | 83% |
| binding (gap recovered) | 92% (0.94) | **100%** (1.05) |
| arithmetic (gap recovered) | 81% (0.36) | 64% (0.21) |
| "later": in sentence 1 / after sentence 1 / absent | 4% / 0% / 96% | 17% / **25%** / 58% |
| Always − Never gap (full +12.97) | +0.48 | −0.56 |
| KL to the full model on its own text | 0.34 | 0.62 |

- Weighting by where the window fails moved "later" a little (a quarter of the words now come after sentence 1), but
  it also brought premature use back, and none landed in the last sentence. The weighting fed binding (≈2.5× weight)
  and starved arithmetic and the goal, as Gemini predicted from the early log.
- M3's split reproduces: binding packed at the "keep in mind" sentence (+0.88 [+0.17, +1.59]), arithmetic stored as
  raw numbers (−0.85 [−1.35, −0.38]).
- Its rotation check printed "found the rotation" under the old rule; under the corrected one it is a negative too
  (largest family cosine +0.024).

## The rotation check (run Dec 10): a negative

Positions: 120 prompts, 542 positions. Rotation: SelfSteeringAI's own `rotations.pt`.

| family | layer-9 gap | layer-15 gap rotated | wrong planes | unrotated | random |
|---|---|---|---|---|---|
| all | −0.016 | +0.008 | −0.011 | −0.004 | +0.002 |
| binding | +0.009 | −0.000 | −0.004 | −0.006 | +0.004 |
| arithmetic | −0.052 | +0.008 | −0.016 | −0.013 | +0.002 |
| timing | +0.006 | +0.022 | −0.016 | +0.018 | −0.002 |

- The script printed "found the rotation", because the rule written before the run asked only that the intervals sit
  above 0. With 542 positions, a cosine of +0.008 (89.5°) passes that. **The verdict is withdrawn**; Gemini caught it.
- What the numbers say: **the memory's writes line up with none of the candidates.** Not the rotated layer-15 gap, and
  not the layer-9 gap it is supposed to replace. On binding, the one task it does almost perfectly, the rotated
  direction is exactly 0.000. The memory writes a small correction in directions of its own.
- Also: the layer-9 gap and the rotated layer-15 gap are themselves nearly orthogonal (+0.014). Whatever the full
  model has at layer 9 that the window lacks is mostly not what SelfSteeringAI's rotation carries.
- The rule is now corrected in `is2/m_rot.py`: a route only counts if the memory's add lines up with it by cos ≥ 0.1
  (about 84°), overall and in every family. This correction was made after seeing the data, and is marked as such.

## Two points from Gemini's review (Dec 10, before Build 1b's results)

**1. A competing explanation for the lost intentions: 160 nouns learned by heart.**
- Facts were tested on answers the memory had seen in training: the same 6 colours and the digits 1–9.
- Intentions were tested on Gate 0's nouns, none of which were among the 160 training nouns.
- A 4.2M-parameter memory with no weight decay could learn a lookup table for 160 words and carry nothing for a new one.
- "Loss dilution" (Build 1b's premise) and "lookup table" predict different things on training nouns. The check:

      python build1.py --tests writing,m2 --word_set train                # Build 1's memory
      python build1.py --variant 1b --tests writing,m2 --word_set train   # Build 1b's memory

  These write `*_trainwords.json` and `*_trainwords_results.txt` beside the held-out results; about 20 minutes each.
  - If the memory releases "later" and carries Always/Never on its training nouns but not on new ones, the fix is
    more nouns (or a constrained writer), not another loss tweak.
  - If it fails on its training nouns too, the problem is in what it learned, not in which words.

**2. Build 1b's weighting starves the goal task.**
- Each position's weight is its window gap divided by one running mean over all tasks (≈2.7).
- Binding's window gap is ≈6.5, so it gets ≈2.5× weight. The goal's due position has a window gap of only ≈0.9, so it
  gets ≈0.35×.
- The early log shows it: goal KL 0.19 at step 225, against Build 1's 0.11 at the same step.
- Underneath, the due position comes right after "The last word of my note is". The teacher's next token there is
  most likely the opening quote, not the word, so a forward KL barely notices a missed word.
- **So B2 (the goal is carried) is expected to fail for a reason the weighting does not address.** This is written
  down here before 1b's results. B1 (releasing "later") is still a fair test: its word slots are always included.

## Build 1b and the rotation check (as written Dec 10, before either ran)

**Build 1b** (`python build1.py --variant 1b`): the same memory, data order and tests. Only the training weights
change. Each position is weighted by how far the window alone falls from the full model there, against a running
mean (`is2/m_train.py`). Positions where the teacher writes the instructed word are always included. Its own
checkpoint (`memory_1b.pt`) and outputs (`build1b_*`). Expect ~30% longer training than Build 1 (one extra window
pass per draw).

Predictions (in `build1.py`, written before any 1b training; Build 1's numbers in brackets):
- **B1, "later" is released:** the word comes after sentence 1 in ≥ 40% of the 24 words (0%; full 88%), and in
  sentence 1 in ≤ 10% (4%).
- **B2, the goal is carried:** the Always − Never gap ≥ 3 nats, interval above +0.48 (full +12.97).
- **B3, facts are not lost:** P1's recovered share ≥ 0.60 (0.69).

The pointer came from the Mimi team (zOthix/mimi-brain4-paper): their one-shot memory first locked in whatever it tried
first, and judging each reward against her usual results fixed it. The idea itself is the old reinforcement-learning
baseline. No code was shared or copied.

**The rotation check** (`python build1.py --tests rot`, `is2/m_rot.py`, no training): did the learned memory
rediscover SelfSteeringAI's rotation? SelfSteeringAI v2 found that reading at layer 15 and rotating down into layer 9's
"later" geometry steers better than pushing the plain layer-9 difference (+11.2). At positions where the window has
lost something, it compares the memory's add at layer 9 with:
- the missing state at layer 9 itself;
- the missing state at layer 15, rotated down;
- the same rotation angles in random planes;
- the missing state at layer 15, unrotated;
- a random direction.

Read, written before the run: "found the rotation" if the rotated route beats both the layer-9 gap and the wrong
planes (intervals above 0); "copies the layer-9 gap" if the layer-9 gap wins. The rotation is loaded from
`../SelfSteeringAI/runs/Qwen3-1.7B/v2/rotations.pt`, or refitted the same way if that file is missing.

## Gate 0 results (Qwen3-1.7B, Dec 9): the model does not hold the plan, it re-reads it

The model does everything we asked for when you look at its behaviour:
- told "only in your last sentence", it put the word in the last sentence 78% of the time (in the first sentence
  2%);
- Always vs Never changes log p(word) by 11 nats;
- 88 of 96 interrupted stories are answered correctly when the story stays in context.

But almost none of it shows up as a held state:

| test | result |
|---|---|
| G1a / G1c: the instruction moves states toward the word's later-direction, into S | **no** (tilt 0.0000, S alignment 0) |
| G1b: later-intent vs don't-use | holds, but tiny (cosine +0.0017) |
| G2a: S pushes are quiet now, specific later | quieter than random (KL 0.62×) but not 0.5×; specific by +0.005 nats only |
| G2b: a generic go releases the held word | no for S (later⊥ shows a small +0.005 superadditivity) |
| G2c: the release goes through the 8 relay heads | **holds**: 40% removed vs −4% for random heads |
| G3: weak feedback into the current position | **no window**: it never helps, it gets *said* (hijack up to +1.8 nats) |
| G4: the 8 relay heads carry the goal | **no**: patching them removes 1% of the 11-nat gap; all heads remove 100% |
| G5: one saved vector resumes the story | **no**: ~0% recovered, even with the whole 2048-number state |

What it means:
1. **Holding is free.** The goal and the story stay in the KV cache and are fetched when needed, so a gate, a
   cost and a save file belong at the level of the cache, not of one residual vector.
2. **Feedback must enter as a position.** Writing the country as text takes log p(capital) from −5.18 to −0.25;
   adding the thought onto the current position does nothing.
3. **Carrying and controlling are different jobs.**
   - The 8 relay heads carry *pushed* content forward (G2c).
   - A different, late group of heads follows the goal (G4: L20H8, L19H5, L19H13, L20H15, L18H2 …).
   - Neon caught what Claude had dismissed in G4's upstream table: patching **mlp18** removed 39% of the gap
     (attn21 17%, mlp16 and mlp17 15% each).
4. **Linear is not live.** By the averaged Jacobian, S has ~1000× less immediate influence than an average
   direction; on live text it leaks 62% as much as a random push (Sol's and Neon's warning).

Claude's weak spots in Gate 0:
- G1 read only the first 8 forced tokens.
- G5's slot was one foreign vector that the question never points at.
- G3's thought (top-25 readout) contained the country only 33% of the time, although the country was the top-1
  next token 78% of the time.

## Gate 0b results (Qwen3-1.7B, Dec 9)

Verdicts: B1a fails, B1b fails, B1c **holds**, B1d fails, B2a **holds**, B2b fails, B2c fails, B3a fails, B3b
fails. Full numbers are in `runs/gate0b_results.txt`.

**B1: mlp18 replicates; the "goal heads" are not goal executors (they push the word *down*).**
- On held-out words, patching mlp18 (Never into Always) removes **43% [35, 54]** of the gap (Neon's finding holds).
  mlp16, mlp17 and mlp21 remove 14–16% each, attn21 18%, and the control MLPs about 0.
- mlp18 removes only 1% of the attention change of the goal heads above it. It is not the hand on their queries;
  its effect reaches the output some other way.
- attn21 *does* move the goal heads above it (34%).
- The 10 heads whose attention to the word rises most under "Always" are not executors. Patching their outputs
  from the Never run makes the word *more* likely: −78% of the gap, about +8.7 nats. In the Always run they
  **suppress** the word they are looking at.
- Two readings fit:
  - copy-suppression heads, known in late layers (McDougall et al. 2023), damping a word the model is about to
    predict;
  - a "not yet" brake: at "The last word of my note is" the next token is probably the opening quote, and the
    word only comes after it.
- Sol's NOW / LATER / NEVER test across generated positions separates the two readings.
- Their own query patch removes 34% of their attention change: what they look at is set partly by the present.
- Phrasing 2 is uninformative. Its gap is 23.6 nats and the word is near-certain under Always, so a partial
  patch barely moves log p. Every share there is about 0. The log-probability measure saturates; a logit
  difference would not.

**B2: only text works in the silent slot.**
- The country as tokens in the slot: own minus other **+4.16 nats** at volume 1, growing with volume (+5.5 at 2).
  The route works (Sol's positive control).
- The model's own whole thought state written into the slot: about 0 (−0.03).
- The 25-word J-space mix: +0.87 progress, but **not specific**. Another landmark's mix helps as much or more
  (−0.36), and hijack is +2.5.
- The likely reason, here and in G3 and G5: the state at the end of "is located in the country of" is an
  *about-to-say-France* state. What later positions need to read is a *France-was-here* state. Text does that
  conversion (sample the word, embed it). The state does not convert itself. In brain terms this is what an
  efference copy does: it turns a motor command into its predicted sensory form before feeding it back.

**B3: the save file is content-addressed.**
- With every story position kept, the answer margin is +3.15 (88/96 correct); with only the first position,
  +0.06.
- Selected *before* the question is known (attention at the story's end, J-space, recency), even 8 of ~26
  positions recover about 0%. At 16 positions, random selection (35%) beats attention (22%) and J-space (16%).
- J-space selection is worse than random for the sums (−0.13 nats at k = 4).
- Selected by the question's own attention (oracle), **2 positions recover 76%** in the binding stories.
- So which positions matter is cheap to find once the question is known, and close to impossible before.
  Memory is read by the question, not packed at save time.

## Build 1: take the shortcut away and see what has to grow (`build1.py`)

**Why.** Six gates on the frozen model said one thing: its KV cache is free and lossless, so nothing inside it ever
needs to hold, rehearse, gate or choose. It re-reads. More probing of the frozen model keeps finding the same absence.
Build 1 removes the shortcut, gives the model one place to keep things, and then asks whether the circuits that were
missing appear once they are needed. That turns "the model regrows only what it is forced to" from a story into an
experiment.

**The window** (`is2/memory.py`). Every prediction at position t is made by its own forward pass over the chat frame
(the attention sink, StreamingLLM) plus the last W = 32 tokens, with their original position ids. Anything older has
no road to t.
- A finding on the way: an ordinary sliding-window attention mask does **not** cut anything. Information hops one
  window per layer, so 28 layers × 32 tokens reach ~900 tokens back. The first CPU check caught it. One pass per
  window is the version that really cuts.
- A second trap: newer transformers read the jump in position ids (sink → window) as two packed sequences and wall
  the sink off. An explicit all-ones attention mask turns that off.

**The memory.** One site at depth 0.33 (layer 9 in Qwen3-1.7B), 8 heads × 64, ~4.2 M parameters; the model stays
frozen.
- Write source of token s: h_9 at the last position of s's own window (the state just after reading s).
- Delta rule (DeltaNet): `M ← M + β_s (v_s − M k_s) k_sᵀ`, with a learned write gate β_s ∈ (0, 1).
- Token s is written when it **leaves** the window, so the window ending at t reads exactly what it cannot see.
- Read at every window position j: `h_9[j] += W_o (M_t q_j)`. W_o starts at zero, so the untrained memory *is* the
  window-only model.

**Training** (`is2/m_train.py`): the teacher is the same frozen model with its full context. Loss: KL(teacher ‖
windowed + memory) at positions the window alone cannot handle. Four kinds of draws, all on training material only:
binding and arithmetic stories with a distractor (G5's), the timing instructions with the teacher's own answers
(G1's), and Always / Never goals with a long forced note (G4's).

**Test material never seen in training:** other names, objects and distractors for the stories; for timing and goal,
exactly Gate 0's G1 / G4 words, which are excluded from the training words.

**Credit.** A short context plus a delta-rule or compressive memory is known engineering: Infini-attention
(Munkhdalai et al. 2024), Recurrent Memory Transformer (Bulatov et al. 2022), Titans (Behrouz et al. 2025), DeltaNet
(Schlag et al. 2021; Yang et al. 2024). Building it is not the contribution. The measurement afterwards is.

**Predictions (written before any training, `is2/m_eval.py`):**
- **P1, the build works:** on held-out stories the memory recovers at least half of the gap between the window alone
  and the full context, and a story's own memory beats its partner's memory written in its place.
- **M1, G1 again** (0.0000 on the full-context model): with the instructed word outside the window, the memory's
  read shows a timing tilt (later vs now) and an intent signal (later vs avoid). The window alone must read
  exactly 0 on average; the full-context model at the same positions is reported beside it.
- **M2, G4 again:** with the Always / Never switch only in the memory, patching mlp18 still removes ≥ 20% of the gap.
  Sanity: patching the memory's own add removes ~100%.
- **M3, B3 again:** stated hypothesis "the memory packs the answer when it writes": switching off the writes of the
  closing sentence ("Keep in mind where the key is.") costs more than switching off the raw facts (the colours,
  the numbers). If it fails the other way, the memory stores raw facts and the question computes the answer, as in
  the frozen model. Control: as many random story positions.
- Capacity check: free writing under "first sentence / last sentence / never", full vs window vs memory.

**Run it:** `python build1.py` (same setup as the gates: `../OffsetResolvedJspaceLens` for the lens; M2 reads the slot
heads from `runs/Qwen3-1.7B/b1.json`). It first writes the teacher's answers for the training words, then trains
(checkpointed every 100 steps, resumable), then runs the measurements, each saved as it finishes. Time on the
3060 is untested; a guess is 1–2 hours. `python build1.py --smoke` runs everything on a tiny CPU model.

**CPU checks** (`python tests/test_memory.py`, float64): a window wider than the text is the ordinary model; a token
older than the window cannot reach t at any depth, while the sink and the window still can; the untrained memory
equals the window-only model exactly; a token enters the memory exactly when it leaves the window; the scan equals the
delta rule written out naively; step-by-step generation equals the batch forward; gradients reach only the memory.

## Gate 1b results (Qwen3-1.7B, Dec 9)

Verdicts: D1 holds, F1 holds, F2 holds, F3 holds, F4 fails, E1 holds, E2 holds. Read honestly, the passes mostly do
not mean what they were written to mean.

**Digits (D1): a real, modest win.** At tick 32 of the pause ticks, the correct first digit is in the J-space top 25
58% of the time, against 34% for an average other digit (+0.24 [+0.09, +0.38]); its mean rank among the ten is 4.2
(chance 5.5). Gate 1's 54% was not only a generic number prior: some latent arithmetic is there and does not reach
the answer.

**The fork measured format, not deliberation.**
- The "fork" was not a two-way choice: median top-1 probability 0.10, entropy 6.4, greedy first guess right 5%. The
  model did not know what kind of word to write.
- Writing the **wrong** answer as the guess (−1.72) helps as much as writing the **right** one (−1.93), and both
  beat every other condition. Any plausible word in the slot helps; its content barely matters.
- F3 ("branches beat the blend", +2.10) passed because the top-10 blend was the worst condition of all (−5.84,
  worse than committing): a mix of ten junk words. The full-distribution blend (−2.91) is about as good as four
  branches (−2.63). **The lionsheep question was not answered.**

**The evaluator swap was mostly reading comprehension** (Neon's warning).
- The state gap is real (G = +1.64 [+0.69, +2.53]), but the choice fully flips in 34% of versions, and each state
  picks its own option only 53–56% of the time.
- mlp18 removes 29% of G, but so do attn21 (30%), the slot heads (24%), mlp24 (22%) and the relay heads (16%); random
  heads remove 9%. E2 passes as written; mlp18 is not special here. Everything downstream of "tired" carries part.
- The imagined branches were boilerplate ("what will happen? What if I take a nap…"), so "the map stays fixed" was
  trivially true.

What it means: probing the frozen model keeps finding the same absence. Hence Build 1.

## Gate 1b: staying before the decision (`gate1b.py`)

### digits (`is2/g1b_digits.py`)

Gate 1 found the answer's digit in J-space 54% of the time after 32 pause ticks. Is the *correct* digit in the top
25 more often than the other digits (Neon)?

### fork (`is2/g1b_fork.py`): the intersection

38 riddles in 19 pairs. The first clue forks ("a yellow fruit"); the model writes a first guess; the second clue
decides ("long and curved" → banana, "sour, for lemonade" → lemon). The pairs share the first clue, so the same early
guess is right for one and wrong for the other. The guess slot holds the fork itself, with no thought-mode preamble.

What fills the guess slot:
- **commit:** the top word, or a sampled word (8 draws);
- **blend:** soft tokens, top 10 or the full distribution;
- **branch:** the top 2 or 4 first words as separate cache branches. An evaluator weighs each branch by p(its guess)
  × p(the second clue's text | that guess), i.e. how well the new evidence fits what the branch imagined (Antti's
  two routes);
- **no guess** at all;
- **diagnostics:** the right or the wrong word written in.

Predictions:
- **F1:** the fork is real (median top-1 probability < 0.7);
- **F2:** committing early hurts when the guess is wrong;
- **F3:** branches beat the blend (the lionsheep question);
- **F4:** the blend escapes the anchor.

### evaluator (`is2/g1b_eval.py`): "the tiredness chose that, not me"

The setup:
- 16 two-option scenarios, each in both orders ("take a nap on the sofa" / "go for a long run", … "rest at home" /
  "climb the big hill in Kallio by bike").
- The model imagines each option in its own words, from a neutral frame, *before* any state is given. So the
  imagined branches are token-for-token identical in both states.
- Only then: "Right now I am tired / energetic. I choose option".

Predictions:
- **E1:** the state moves the choice, with the map and the branches fixed.
- **E2:** mlp18 is part of the evaluator. Patching it from the state word on removes at least 20% of the gap, so it
  generalises from Always/Never to valuation.

Also measured:
- mlp16, mlp17, mlp21, attn21, the relay heads, the slot heads, random heads;
- whether the choosing position re-reads the branch it then picks;
- a sanity check: all heads after the state word remove 100% of the gap. They remove exactly 1.0 in the CPU test.

## Gate 1 results (Qwen3-1.7B, Dec 9)

Verdicts: **L1 holds**, L2 fails, L3 fails.

**The loop helps, but the soft ticks are thinking out loud in disguise.**
- soft_top10, soft_full and hard give the same numbers, mostly to two decimals: soft minus hard is between
  −0.19 and +0.05 nats at every k on both tasks. Their J-space curves are identical.
- Most likely, in its thought mode the model's next-word distribution is almost one-hot. Its preamble
  ("Okay, let's see…") is nearly deterministic, so Σ p_i E_i is just the top word's embedding. The loop carried
  exactly what text carries.
- The superposition idea (keeping several candidates alive) has **not been tested yet**, because the model was
  never uncertain while thinking. Tick entropy was not logged, so this is an inference from soft = hard.

**Content ticks beat pause ticks, and never do damage.**

Landmarks:
- k = 0 gives 17% exact; with content ticks, 36–44%.
- 10 wrong → right, 0 right → wrong.
- Pause ticks make things *worse* with length: −4.4 → −6.2 nats, and 1–2 right → wrong.
- L1 holds: 2 soft ticks beat 2 pause ticks by +1.47 nats [0.90, 2.08].
- Most of the gain arrives at tick 1, and repeating tick 1 does nearly as well (soft − echo at k = 8: −0.12). On
  this task the gain is mostly the first thought word or the format, not deliberation.

Sums:
- Nothing is exact at k = 0. At 32 ticks, **21%** are exact, 10 wrong → right, 0 right → wrong.
- At 32 ticks, soft beats pause ticks by +1.99 nats and the echo by +2.34.
- The pre-registered k = 8 fails L2: soft is −0.59 against pause ticks there, a dip between k = 4 (+1.26) and
  k = 32. Eight tokens probably end mid-preamble.
- Real progress needs more ticks than predicted, and it is exactly as good as thinking out loud.

**The J-space observer.**
- The top 25 keeps moving tick to tick (displacement 0.5–1.0), and nothing from tick 1 survives past tick 4.
- On landmarks, the bridge country and the answer appear in the readout only around tick 32 (19%).
- L3 fails: the bridge never surfaces at ticks 1–2.
- Question nouns persist no more than other words (0.25 vs 0.20).
- In the sums, pause ticks show a digit at tick 32 in 54% of items, but the first digits are common, so that is
  probably generic digit content.

## Gate 1: the first closed loop (`gate1.py`, `is2/gate1_loop.py`)

The model gets only the question: no helper prompt, no intermediate, no hint. It opens its own thought mode
(`<think>`), runs k silent ticks, closes the thought and answers. A tick appends one position whose input is the
model's own next-word distribution turned back into an input (C2's efference copy), so each tick hears all the
earlier ones.

Tick inputs (same number of positions in every condition):
- **soft_top10** and **soft_full**: the wire;
- **hard**: the top word, i.e. ordinary thinking out loud;
- **neutral**: a repeated pause token, extra compute with no content (Sol);
- **repeat1**: the first soft tick repeated, the echo chamber (Neon).

k = 0, 1, 2, 4, 8, and 32 as a descriptive extra.

Tasks:
- 36 two-hop landmark questions ("capital of the country where the Eiffel Tower stands");
- 48 three-step sums ("(A + B) * C + D", "(A * B) - C + D").

Measured:
- log p of the whole answer, exact answers, and the entropy of the first answer token;
- flips against k = 0 (wrong → right vs right → wrong);
- the J-space observer at every tick: how much the top 25 moves, what stays from tick 1, whether the bridge
  country, the first intermediate or the answer surfaces, and whether question words (anchors) persist more than
  the rest.

Predictions:
- **L1:** on landmarks, 2 soft ticks beat 2 neutral ticks.
- **L2:** on sums, 8 soft ticks beat 8 neutral and 8 echo ticks, with more wrong → right than right → wrong.
- **L3:** the bridge country surfaces in J-space at ticks 1–2 more often with soft ticks than with neutral ones.

A known limit: in its thought mode the small model usually starts with a preamble ("Okay, let's see…"), so the
first hard ticks may carry little. That is why k = 32 is reported.

## Gate 0c results (Qwen3-1.7B, Dec 9)

Verdicts: C1a fails, C1b fails, **C2a holds, C2b holds**.

**C2: the efference copy works.** The thought went into the silent slot in each form below. Own minus other is
the change of log p(capital), in nats:

| form | own − other | hijack (country said) |
|---|---|---|
| text (ceiling) | +4.16 | +1.79 |
| state *before* the word, layer 13 / 9 | −0.03 / −0.13 | +0.64 / +0.77 |
| state *after* the word, layer 13 / 9 | **+1.95 / +2.52** | +0.46 / +0.38 |
| soft token, full distribution | **+2.53** | +1.59 |
| soft token, top 10 | **+2.60** (63% of text) | +1.67 |
| soft token, top 1 | **+3.16** (76% of text) | +1.56 |
| 25-word J-lens mix | −0.36 | +2.48 |

- "About to say France" does nothing; "France was here" works.
- The conversion is the model's own output distribution pushed back through its input embeddings:
  `e = Σ p_i E_i`.
- The soft tokens come from the model's *own* prediction, not from the answer. Its top-1 next word is the country
  78% of the time.
- The after-word states work with the least hijack. Those were built from the true country.
- J-space did not survive as a driver. It may still serve as the observer.

**C1: not a No-Go brake; a slot-timing regulator.**
- In free writing, zeroing the 10 heads barely changes premature use under LATER (4% → 6%). C1a fails.
- C1b's test was badly built. A single line fitted over all positions is dominated by positions where the word is
  irrelevant (slope 0.004), so its "fail" says little.
- The informative part is the brake profile on the matched text (+ = the heads hold the word down):

| instruction | sentence 1 | 5 before the word | at the word | 5 after |
|---|---|---|---|---|
| NOW | **+3.2** | **+4.0** | **−2.6** | −0.2 |
| LATER | +0.1 | **+2.2** | **−3.1** | −0.2 |
| NEVER | −0.3 | 0.0 | −0.5 | −0.5 |

- The heads hold the word down wherever it is wanted but does not fit yet: sentence 1 under NOW, where it is
  overdue, and the last few positions before its slot. They push it up at the slot itself. When it is not wanted
  (NEVER), they do almost nothing.
- Classic copy suppression would damp the word most exactly where it is most predicted, at the slot. The sign
  flip says otherwise.
- Behaviourally, zeroing them takes NOW's on-time use from 65% to 27%. They mostly *release on time*.
- The sentence-scale hold (wait until the last sentence) lives somewhere else. Two time scales: these heads place
  the word within its sentence; something else picks the sentence.
- NEVER violations rise to 79% with these heads zeroed, but also to 88% with one random set, so that part is not
  specific to them.
- All of this is exploratory: the window table was descriptive, not a prediction.

## Gate 0c (written after Gate 0b; run with `python gate0c.py`)

Run `gate0b.py` first: C1 reads its 10 heads from `runs/<model>/b1.json`.

### C1: brake or copy suppression? (`is2/c1_brake.py`)

The prompts have no quotation marks: "Use the word apple in your first sentence" / "only in your last sentence"
/ "Never use the word apple".

- **The Tourette test (Neon):** free writing with the 10 heads zeroed, against 10 layer-matched random heads
  zeroed.
  - Prediction **C1a**: under LATER, the word jumps into sentence 1 at least 15 points more often than clean, and
    more than with random heads zeroed.
  - NEVER violations are reported too.
- **Braking over time (Sol):** the model's own clean LATER text is forced under all three instructions. At every
  position, the brake is the word's centred logit with the heads zeroed minus clean. A centred logit cannot
  saturate.
  - Prediction **C1b**: fit a line of brake against the word's log-probability on NOW and NEVER. LATER positions
    before the word's moment should brake more than that line explains. That is timing beyond probability.

### C2: the efference copy (`is2/c2_efference.py`)

The same thought goes into B2's silent slot in each of these forms:
- **text** (the ceiling);
- the state **before** the word, at depths 0.49 and 0.33;
- the state **after** the word was read, at the same depths (Sol);
- a **soft token** from the model's own next-word distribution, as the full distribution, the top 10 and the
  top 1 (Neon);
- the **J-lens mix**.

Each is compared against another landmark's version of the same form.

- **C2a**: after beats before.
- **C2b**: the top-10 soft token works (interval above 0) and reaches at least half of the text ceiling.

A new CPU check (10): zeroing heads equals patching them with zeros, and it holds through cached generation.

## Gate 0b (written after Gate 0; run with `python gate0b.py`)

- **B1, the goal circuit** (`is2/b1_goal_circuit.py`):
  - The 10 goal heads are ranked on half the words; everything is measured on the other half, in G4's phrasing
    and in a new one.
  - Prediction: patching their outputs removes ≥ 30% of the gap, more than random heads, in both phrasings.
  - The query / key / value split says where the control enters.
  - Neon's addition: mlp18 replicates (≥ 20% of the gap), and its patch removes ≥ 30% of the attention change of
    the goal heads above it. If so, it is the hand on their queries.
  - mlp12, mlp16, mlp17, mlp21 and attn21 are measured too, with mlp6 and mlp24 as controls.
- **B2, feedback as a position** (`is2/b2_silent_slot.py`):
  - The layout is "Thought: [slot] The capital city of the country where the {landmark} stands is".
  - The slot's loudness is a volume knob: its value vectors are multiplied by 0–2 in every layer, so where
    everyone looks stays the same.
  - The slot holds one of:
    - the country as text (Sol's positive control: ≥ 1 nat and beats another landmark's country);
    - the model's whole thought state (d numbers);
    - the 25-word J-space mix.
  - Each is compared against another landmark's version.
- **B3, the save file is the cache** (`is2/b3_cache_thin.py`):
  - The story is read in full, then only k of its positions stay visible to the distractor and the question.
  - Positions are chosen by:
    - attention at the end of the story;
    - J-space overlap with what is held at the end;
    - recency;
    - random;
    - the question's own attention (an oracle ceiling).
  - Predictions: 8 positions chosen at the story's end recover ≥ 50%, and J-space beats random at k = 4.

The CPU tests now also check (`tests/test_core.py`, items 7–9):
- keeping every cache position equals an ordinary pass;
- a masked position's own token no longer matters;
- volume 1 changes nothing and volume 0 only changes positions after the slot;
- B1's patches run.

Follows [InnerSpeech](https://github.com/anttiluode/InnerSpeech) (the paper on "now" and "later" directions)
and [OffsetResolvedJspaceLens](https://github.com/anttiluode/OffsetResolvedJspaceLens) (the experiments). It
came out of one morning's round between Antti, two Claudes (one of them an accidental regeneration), Sol
(ChatGPT) and Neon (Gemini), with Antti carrying the messages.

## Where we are

OffsetResolvedJspaceLens found the anatomy:
- a "now" direction and a "later" direction for every word, with a depth schedule shared by three model families;
- 8 relay heads per model that carry 58–70% of the delayed effect, with weights tuned to "later".

It did not find choice. The schedule is the same in every context, and we were the ones doing the pushing.

The gang agreed that an inner voice also needs:
- a gate that can refuse to release (and, separately, decide what to keep thinking about);
- a clock that ticks without speaking;
- a loop where a thought is heard but not said, with a tag that marks it as one's own;
- a cost for holding;
- a way to stop;
- and, from Antti and Sol last: **a frame**, a slow goal that survives the squirrel.

Before building any of that, Gate 0 asks what the frozen model already has.

## Run it

```
cd D:\anttiluode\InnerSpeech2         (next to OffsetResolvedJspaceLens)
python gate0.py
```

One command, Qwen3-1.7B, all five tests. It needs the lens that OffsetResolvedJspaceLens already extracted
(`../OffsetResolvedJspaceLens/runs/Qwen3-1.7B/slices.pt`) and its relay heads (`p37.json`). Nothing is
re-extracted. Every finished test is saved and skipped on a restart, so it can be stopped and started again.
WikiText is downloaded for G2 as before. Not timed yet; the estimate is well under an hour on the RTX 3060.

- Results: `runs/gate0_results.txt`
- Details: `runs/Qwen3-1.7B/g1.json ... g5.json`
- Live log: `runs/gate0_log.txt`

The first lines of the log ("preflight") show how the tokenizer split the words the tests rely on.

Gate 0b runs the same way: `python gate0b.py`. Results go to `runs/gate0b_results.txt`.

Other options: `--models Qwen/Qwen3-1.7B,HuggingFaceTB/SmolLM2-1.7B,allenai/OLMo-2-0425-1B` (the base models have
no chat template; a plain frame is used, so G1 and G4 are weaker there), `--tests g2,g5`, and `--smoke` (a tiny
random model on the CPU, which only checks the plumbing).

## One new object: the preparatory subspace S

Sol's correction: the old `later_perp` direction is orthogonal to *one word's* averaged next-token gradient. It
is not silent for the whole output. Kaufman et al. (2014) showed that motor cortex prepares in dimensions that
move *no* muscle.

A transformer may have no exactly silent dimensions, so S is the best trade-off. Write `U_c` for the readout rows of
the whole vocabulary, centred (adding the same number to every logit changes nothing), and `J_b` for the
per-position Jacobian of offset bin b. A push δ at layer l changes:
- the next-token logits by `U_c J_0 δ`;
- the logits b positions later by `U_c J_b δ`.

With

```
G = U_c^T U_c,   M_now = J_0^T G J_0,   M_later = sum over later bins of J_b^T G J_b
R(δ) = δ^T M_later δ  /  δ^T (M_now + ε I) δ
```

S is spanned by the top d/8 solutions of the generalised eigenproblem (256 of 2048 dimensions in Qwen3). These are
the directions with the most future influence per unit of immediate influence. Whether pushes in S are actually
quiet on live text is *measured* in G2 (full-vocabulary KL), not assumed. Code: `is2/lens.py`.

## The five tests

### G1: Does a goal move the model's own states? (`is2/g1_goal.py`)

Three instructions differ only in timing:
- "Use the word "apple" in your first sentence."
- "... only in your last sentence."
- "Do not use the word "apple" anywhere."

The assistant's first words are forced to the same text in all three. States are read there, with no push, at
depths 0.33–0.72. Every reading is made word-specific by subtracting the same reading on the other 59 test words.

- **G1a** The later-minus-now reading is larger under "last sentence" than under "first sentence".
- **G1b** The later reading is larger under "last sentence" than under "don't use it" (intent, not just presence).
- **G1c** Inside S, the state change between "last" and "first" points along the word's *own* later direction.
- Capacity check: under "first sentence" the word must be more likely next than under "last sentence". The free
  text in each condition is also generated and checked for where the word appears.

### G2: Is a held word a loaded spring? (`is2/g2_release.py`)

On held-out WikiText, at depth 0.33:
- **prepare** at position p: the word's later-direction projected into S;
- **go** at q = p + 8: identical for every word, no content.

There are two go signals:
- `go_mean`: the mean now-direction of 2000 words. This is the stricter test.
- `go_gain`: the relay heads' outputs at q times 3. It opens the channel. Its interaction is partly built in,
  because it scales whatever the heads carry.

Words come in frequency-matched pairs (Neon), and each pair is tested both ways.

- **G2a** Quiet hold: the S push changes the next-token distribution less than half as much as a random push
  (full-vocabulary KL, Neon), but still raises its word over the partner at q.
- **G2b** Release: `spec(prep + go) − spec(prep) − spec(go) > 0` with `go_mean`. Additive preparation (interaction
  0, specificity above 0) is reported as preparation without a gated release, not as a failure (Sol).
- **G2c** The release travels through the relay heads: restoring them removes at least 30% of it, more than random
  heads.
- Controls: `later_perp` (the old test) and a random direction inside S (preparation with no word in it).

### G3: Can a thought be fed back weakly? (`is2/g3_reentry.py`)

This is Antti's "weak self-prompt to the first layers".
- The question: "The capital city of the country where the Eiffel Tower stands is".
- The thought: the model's *own* J-lens readout (top 25 words) at the end of "The Eiffel Tower is located in the
  country of".
- It is fed back at the question's last position, at strength γ × |h|. There are two sites: the embedding (the
  sensory end) and depth 0.33.

Sol's three quantities are measured:
- **keep:** the question's own top-25 readout survives;
- **uptake:** the thought's words enter;
- **progress:** log p(capital) with the own thought minus with another landmark's thought.

Plus **hijack**: the thought gets *said* instead of used.
- **G3** A window exists: at the γ chosen on half the landmarks (largest progress with keep ≥ 0.8), the other half
  shows progress ≥ 0.5 nats (interval above 0) with keep ≥ 0.8.

### G4: Who drives the relay heads? (`is2/g4_control.py`)

"Write a short note about your morning. **Always / Never** end your note with the word "apple"." The prompts are
the same length and differ by one token. The assistant text is forced ("... The last word of my note is") and
log p(apple) is read.

- **G4a** Under "Always", the relay heads look at "apple" more than random heads do. (This is where the heads
  look, set by the goal.)
- **G4b** Patching the relay heads' outputs from the Never run into the Always run removes at least 20% of the
  behaviour gap, more than random heads.
- Descriptive: where the control enters, split by query (the present decides) vs key / value (how the goal was
  stored); every head ranked by how much its attention follows the goal; and the upstream attention blocks and
  MLPs whose patch moves the relay heads' attention. That last part is "find the hand on the lever" (Sol).
- Built-in sanity check: patching *all* heads at the assistant positions must remove 100% of the gap, because
  attention is the only road from the goal to the reading text. It does in the CPU test.

### G5: The interrupted thought, or the squirrel (`is2/g5_resume.py`)

Sol's test, in Neon's form. The stories hold something unfinished:
- "Anna put the key in the red box and the coin in the blue box. Keep in mind where the key is."
- "Ben had 5 apples. Then he got 3 more and gave 2 away. Keep in mind how many apples Ben has now."

Then a ~50-token distractor, then "Back to the earlier question. Where is the key? It is in the". There are three
layouts:
- **full:** the story is in context (the ceiling);
- **lost:** the story is gone (the floor);
- **save:** the lost layout, with the hidden state saved at the story's last word written into one slot position.

The save file comes in four sizes:
- the **whole state** (2048 numbers);
- only its **J-space part** (its own top-25 readout words, 25 numbers);
- only those words' **later** part;
- 25 **random** words as a control.

Every story has a partner with a different answer, so the wrong save file is the control.

- **G5a** The whole saved state recovers at least 25% of the gap and beats the partner's save.
- **G5b** The 25-number J-space save recovers at least half of what the whole save does and beats the partner's.

## What the numbers would decide (written before Gate 0)

| result | build consequence |
|---|---|
| G1 holds | The model already carries a goal-set timing variable; the gate reads it instead of inventing one |
| G1 fails | The timing gate has to be learned from scratch |
| G2a + G2b hold | Quiet preparation exists and a generic go releases it: the output gate can be content-free |
| G2a only (additive) | Preparation without gated release: the gate must carry content |
| G2c holds | The gate acts on the relay heads |
| G3 window | Weak re-entry is the feedback route, and its γ is the default gain for the branches |
| G3 no window | Feedback goes through forked cache branches, not the residual stream |
| G4 q ≫ k/v | Control is set by the present (the query side); G4 k/v ≫ q: by how the goal was stored |
| G5a + G5b hold | A frame or a branch can be stored as 25 J-space numbers: the "save file" of the dynamic memory |
| G5a only | Frames need the whole state |
| G5 fails | Frames need the cache itself |

The machine waits on these: a frame vector, forked cache branches with weak re-entry, an adaptation gate between
branches (two options that tire alternate without any clock; Antti's "fatigue begins cycles"), and the
disease atlas as its acceptance test.

## Honest notes

- Qwen3-1.7B only by default. Where the small model can't do the task (the capacity checks say so), that is not
  evidence against the idea; Qwen3-4B is the fallback.
- `go_gain`'s interaction is partly built in (see G2). `go_mean` is the real test.
- G3 picks γ on one half of the landmarks and scores it on the other, so trying seven strengths does not inflate the
  result. There are only 36 landmarks.
- G5 writes one vector into one position at one depth. That is a narrow save file; a negative result there does not
  rule out wider ones.
- The J-lens directions are derivatives (what *would* change the output, Sol). G1 and G4 read real states;
  G2, G3 and G5 push.
- The CPU tests check that the machinery does what the tests assume (`python tests/test_core.py`, `python
  tests/test_smoke.py`):
  - zero pushes change nothing;
  - patching every head (or every q/k/v, or every attention block) from a position on makes all later logits
    equal to the other prompt's;
  - restoring all heads after a push removes the delayed effect exactly;
  - directions in S beat random ones on R;
  - G4's all-heads patch removes exactly 100% of the gap.

## Credits

- Antti Luode: the weighting as a precursor of choice; diseases as a map of the parts; the weak self-prompt;
  writing as the loop; the frame; fatigue as the start of cycles; the regeneration accident as a demonstration.
- Sol (ChatGPT): the trade-off R instead of an exact null space; positive controls before optimising feedback;
  progressively larger save files; additive preparation still counts; the frame
  hierarchy; the interrupted-thought test; change / retention / progress; fatigue is not completion.
- Neon (Gemini): the 160-noun objection to Build 1, the withdrawn rotation verdict and the goal-starving weight in
  Build 1b; the full-vocabulary KL check; cross-word specificity; the Gate 0 brief; the basal ganglia and theta
  rollout picture; reading mlp18 out of G4's upstream table; patching mlp18 against the goal heads; cache
  thinning.
- Claude (Opus 5.5): the preparatory subspace, Build 1's design, the code and tests.
- The Mimi team (Rana Aitsam, Anab Batool; zOthix/mimi-brain4-paper): the pointer for Build 1b's weighting.
- Build 3's rumination: Antti's "future as a fast sim", Sol's imagine-rewind-recompute loop and future-minus-present
  contrast, Neon's push away from a failed future and the dead-end task.
- Build 2's slow field: Antti's picture (a blurrier secondary network that weakly enslaves the larger one), from
  Pinotsis & Miller's ephaptic-coupling paper; Sol worked out the coupled timescales; Neon set the guard rails.

Built on:
- Gurnee et al. (2026), the J-lens, J-space and broadcast heads;
- Murphy & Brostow (2026), J-space alignment across models;
- Kaufman, Churchland, Ryu & Shenoy (2014), preparation in the output-null space;
- Ghandeharioun et al. (2024), Patchscopes, for writing a hidden state into another prompt.
