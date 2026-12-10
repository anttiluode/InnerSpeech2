# Ledger: what we have found (as of Dec 9 2026)

**Read this first in every new session.** It is the frame across the repos, so that each new experiment adds to it
instead of replacing it. Numbers were checked against each repo's README on Dec 9. Items marked *(not re-checked)* come
from Sol's recap.

**In one line.** We have:
- a shared **map** (J-space geometry);
- ways to **move** along it (rotation through depth, now/later, relay heads, mlp18, slot heads);
- a way to **hear ourselves** (the efference copy);
- **memory** in the cache.

What is missing is **staying before the decision**: branches, plus an evaluator.

**Antti's frame (Dec 9):** the map and the reader. A child learns the map fast and learns to use it later.

## 1. Geometry: the map

1. **Borrowed foundation.**
   - The J-lens and J-space, and the self-only / future-only lens variants: Gurnee et al. 2026.
   - Models agree up to a rotation: Murphy & Brostow 2026.
2. **Layers are rotations of each other, and the rotation steers.**
   - The rotation is fitted on ~3,700 other words. A held-out word's direction carried through it keeps 91–96% of
     the target layer's own effect.
   - The same angles in the wrong planes fail.
   - Holds in Qwen3, SmolLM2 and OLMo-2 (MathematicalQualiaClaude2, P22/P23). **The strongest geometric result.**
3. **Mental nouns turn more than concrete nouns in the middle layers.**
   - AUC 0.62 / 0.78 / 0.67.
   - The pre-registered "model, not lens" test (P12) failed in 2 of 3 families. **Real-looking, not proven.**
4. **Words are recognisable across models by how they move**, but the Dec 8 correction (P33) applies: two fixed
   directions plus one shared depth schedule explain it. What survives: shared word geometry and a shared depth
   schedule.
5. **Rotation through depth and the now/later mix are separate.** Both channels rotate on their own (P32).

## 2. Across languages and senses

6. **English ↔ Finnish** (FinnishEnglishPlatonicAlignment, Pythia-410M ↔ Finnish GPT-2).
   - J-space CKA 0.38, against 0.18 for the static unembedding and 0.03 for co-occurrence.
   - Steering through the rotation ranks the right translation first 38–55% of the time; shuffled rotations give 0%.
   - One model pair.
7. **Sound → Qwen** (PlatonicSense).
   - "Animal or machine?" crosses at AUC 0.94 without the name; "quiet or loud?" crosses by loudness.
   - Properties cross better than names *(the 12% name-swap figure is not re-checked)*.
   - **Writing a state in beats pushing a J-vector** at every layer.
   - Caveat: the hearing model learned from human labels.
8. **Where a signal enters matters:** sound order is understood better when it enters early *(not re-checked)*.
9. **EEG → LLM** (PlatonicBrain): run 1 was a clean negative. Stage 2 (query registers) is built and tested only on a
   synthetic world.

## 3. Now and later (OffsetResolvedJspaceLens, InnerSpeech)

10. **The split is Gurnee's idea.** Ours is the measurement: the now and later directions are nearly perpendicular
    early (87–90°).
11. **Depth schedule:** ~80% later near the input, ~85% now near the output. Replicated in three families and
    per-position.
12. **They steer differently:**
    - now wins at the next token (+3.17 / +1.22 / +1.39 nats);
    - later wins 5–16 tokens on;
    - a later push does not make the model say the word later.
13. **8 relay heads per model** carry 58–70% of the delayed effect, and their value–output weights favour later
    (1.5–2.1×). Not yet compared with Anthropic's broadcast heads.

## 4. InnerSpeech2 (Qwen3-1.7B, Dec 9)

14. **The plan is not held; it is re-read.**
    - Instructions are followed (word in the last sentence 78% of the time), but leave no later-direction trace in
      the states (G1).
    - One saved vector restores nothing (G5).
15. **Carrying ≠ controlling.** The relay heads carry 40% of a *pushed* word (G2c) but only 1% of an *instruction*
    (G4).
16. **mlp18 carries 43% [35–54%] of the Always/Never effect** on held-out words (B1c). It does this without
    steering the late heads' attention; attn21 does steer them (34%).
17. **10 late heads place a word within its sentence** (C1, exploratory).
    - They hold it down before its slot (+2.2 to +4.0 centred logit) and push it up at the slot (−2.6 to −3.1).
    - Zeroing them breaks on-time use (65% → 27%), not the long hold (premature 4% → 6%).
18. **Memory is read by the question** (B3).
    - With the question known, 2 positions recover 76% (binding stories).
    - Chosen before the question, 8 positions recover ~0%.
    - J-space selection is worse than random.
19. **The efference copy** (C2).
    - "About to say France" does nothing (−0.03 nats); "France was here" works (+1.95 to +2.52).
    - The model's own next-word distribution as a soft token gives 63–76% of the text effect.
    - Top-1 beats the blended top-10 / full: a first hint that blends are a third thing (the lionsheep).
20. **The loop closed** (Gate 1).
    - Thinking ticks help: landmarks 17% → 44%, sums 0% → 21%, never right → wrong.
    - Soft ticks = hard ticks, because the model is almost never unsure in its thought mode. Not yet better than
      thinking out loud.

20a. **Gate 1b** (Dec 9).
    - Digits: the correct digit stands out in J-space after 32 pause ticks (58% vs 34% for other digits; rank 4.2 vs
      5.5): latent arithmetic that does not reach the answer.
    - The fork test measured format, not deliberation: the first guess was a wide-open word (top-1 p 0.10), and
      writing the wrong answer helped as much as the right one. The lionsheep question is still open.
    - The evaluator swap moves the choice (G +1.64), but mlp18 is one of many carriers (29%; attn21 30%, slot heads 24%,
      random heads 9%).

## 5. What failed (kept on purpose)

21. **TuftFormer:** top-down feedback adds ≤ 0.002 nats/token over a plain adapter (P24, P26, P27).
22. **Rotation memory:** vector memory beats it, and real planes equal random planes (P28–P30).
23. **Weak additive feedback into the current position** (G3): no progress; the thought gets *said*.
24. **Compressed save files:** one vector, or a 25-word J-space save (G5).
25. **A timing brake** (C1a), and a goal shift toward the later-direction (G1a/G1c).

## 6. Side result

26. **FFTformerStudy** (synthetic): with 30 competing writes and a correction, a keyed matrix memory recalls 99.4%,
    against 48.4% for additive phase and 7.2% for phase-delta. The clearest pointer toward dynamic memory so far.

## 7. Still missing (the two-year goal)

- persistent dynamic memory;
- holding several frames or branches before deciding;
- an evaluator that changes value without changing the map;
- choosing what to think about;
- stopping on its own;
- a brain ↔ AI geometry match.

## 8. Build 1 (started Dec 9): take the shortcut away

27. **Why:** every gate found the same absence, because the free KV cache removes every reason to hold. Build 1
    gives the frozen model only a 32-token window and a trained delta-rule matrix memory as the only road to anything
    older, then puts Gate 0's instruments on it (P1, M1–M3 in the README). Known engineering (Infini-attention, RMT,
    Titans, DeltaNet); the measurements are the new part.
28. **A sliding-window mask does not cut context:** information hops one window per layer (28 × 32 ≈ 900 tokens).
    Only one pass per window removes old tokens for real (tests/test_memory.py).
29. **Build 1 ran (Dec 9–10). The memory carries facts:** held-out stories 87% right (window alone 48%, partner's
    memory 20%); binding recovers 94% of the gap to full context, arithmetic 36%.
30. **It does not carry intentions:** "only in your last sentence" → the word never comes (96% absent; full model
    67% in the last sentence). It holds the word down and never releases it. Always / Never: 0.48 of 12.97 nats.
31. **The memory can only pack what the frozen model has computed when it writes:** binding is stored as the answer
    (the "keep in mind" sentence's writes matter most), arithmetic as raw numbers (only the number tokens matter).
    The learned write gate opens wider on facts. Exploratory.
32. **The rotation check is a negative:** the memory's writes are at ~89.5° to SelfSteeringAI's rotated direction,
    and also to the layer-9 gap it replaces. A first "found the rotation" verdict passed only because the rule had no
    size floor; it is withdrawn (caught by Gemini).
33. **Open: dilution or lookup table?** Facts were tested on answers seen in training (colours, digits), intentions
    on unseen nouns (`--word_set train` checks it; not yet run).
34. **Build 1b:** weighting by where the window fails gave perfect binding and a partial release of "later" (25% after
    sentence 1), but premature use came back (17%) and arithmetic and the goal were starved. B1, B2 fail; B3 holds.
35. **Build 2 (written, not run): the slow field.** 128 numbers on a 4-token clock, read at two depths, written weakly
    at four, in a closed loop with the frozen windowed model; nothing told what to hold or when to let go.
36. **Build 2 ran: a genre memory.** F1–F3 all fail. Stories 44% (window 48%); own field = partner's field (−0.01);
    binding training loss stuck at ~1.35 nats (knowing "a colour", not which). Read through the J-lens it pushes
    Travel / Route / Trail in every note, whatever the word. A blur can only hold what the fast network keeps active,
    and frozen Qwen keeps only the genre active. Events need an event store (Build 1), not a blur.
37. **Build 3 (written, not run): rumination.** Imagine 48 tokens silently, discard them, keep the gist, push the
    present along (past − foreseen future) through SelfSteeringAI's rotation; three-round rumination arm. On the
    squirrel task, where unsteered Qwen keeps its topic only 20% of the time. Predictions U1–U4.
38. **Build 3 ran: the future is an alarm, not a direction.** U1–U3 fail: past − future (0.61) < past alone (0.88);
    subtracting an on-topic future erases the topic (30%); own future no better than a shuffled one. U4 holds (3 rounds
    > 1), probably by drifting back to the past frame. A 48-token silent look-ahead predicts the 100-token drift 95%
    (much of it built in: same greedy path); as a gate it keeps the wins with less damage. Frame = what, foresight =
    when, rotation = how.

## 9. Rules that have held up

- Predictions are written into the code before the run; failures are kept.
- Held-out words, random-head controls, and exact identity tests on every tool.
- Name findings by what was measured ("mlp18 removes 43%"). Biology words are idea generators, not results.
- Before calling anything new in public, do a literature sweep. Our few searches found nothing identical for items
  2, 11–13 and 15–19; that is not a review.
