# InnerSpeech2: AI gang + biobrain

**Status (Dec 9 2026): Gate 0 is written and tested on CPU, not yet run on a real model.** Nothing is built yet.
Five measurements on a frozen Qwen3-1.7B come first, and their numbers decide what gets built. All predictions
below were written into the code before any run.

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

## What the numbers would decide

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
- Sol (ChatGPT): the trade-off R instead of an exact null space; additive preparation still counts; the frame
  hierarchy; the interrupted-thought test; change / retention / progress; fatigue is not completion.
- Neon (Gemini): the full-vocabulary KL check; cross-word specificity; the Gate 0 brief; the basal ganglia and theta
  rollout picture.
- Claude (Opus 5.5): the preparatory subspace, the code and tests.

Built on:
- Gurnee et al. (2026), the J-lens, J-space and broadcast heads;
- Murphy & Brostow (2026), J-space alignment across models;
- Kaufman, Churchland, Ryu & Shenoy (2014), preparation in the output-null space;
- Ghandeharioun et al. (2024), Patchscopes, for writing a hidden state into another prompt.
