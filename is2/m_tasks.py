"""Build 1 tasks. Each puts the information the model needs further back than the window, so the window alone cannot
answer and the memory has to carry it.

    bind    a binding story (G5): "Anna put the key in the red box and the coin in the blue box. Keep in mind where
            the key is." + distractor + " Back to the earlier question. Where is the key? It is in the" -> red
    arith   an arithmetic story (G5): "... had 5 apples. Then she got 3 more and gave 2 away ..." -> 6
    timing  G1's instruction: "Write four short sentences about a walk in the park. Use the word "w" {in your first
            sentence | only in your last sentence | do not use it}" + the full-context model's own answer
    goal    G4's instruction: "... {Always | Never} end your note with the word "w"." + a forced note long enough
            that the goal is outside the window when the last word is due

Train and test never share material: different names, objects and distractors for the stories; for timing and goal
the training words come from TRAIN_NOUNS, while the test words are G1's / G4's own concrete nouns (words.CONCRETE),
so the re-measurements use exactly Gate 0's words, none of which the memory saw in training.
"""
import random

from .model_io import build, enc, chat_frame, variants, single_token
from .words import CONCRETE, NAMES, PRON, COLORS, DISTRACTORS, split_answer

TRAIN_NOUNS = """table chair door wall floor roof book cup plate bowl fork knife glass bed lamp clock phone radio
paper letter stamp box bag coat shirt shoe hat glove sock belt ring button key lock card map flag ball kite drum
bell horn flute harp boat ship train truck bus car bike plane road street park hill stone rock sand mud snow rain
cloud storm wind star moon sun sky tree leaf root seed flower grass bush branch wood fire smoke ash coal oil gold
silver iron steel copper salt bread cheese butter milk cream egg rice soup cake pie fish meat beef pork chicken
duck goose horse cow sheep goat pig dog cat mouse rat frog snake bee ant fly bird owl wolf fox bear deer lion
whale seal crab shell tooth bone skin hair nose ear eye hand foot knee leg arm neck head heart brain blood
tower church school farm barn fence gate path lake pond sea river bay beach cave forest field""".split()
TRAIN_NOUNS = [w for w in dict.fromkeys(TRAIN_NOUNS) if w not in set(CONCRETE)]

NAME_SPLIT = {"train": NAMES[:8], "test": NAMES[8:]}
OBJ_SPLIT = {"train": ["key", "coin", "ring", "letter", "book", "cup", "sock", "pen", "shell", "map", "bell", "toy"],
             "test": ["watch", "stone", "fork", "glove"]}
TRAIN_DISTRACTORS = [
    "Later that day the bus to the city was crowded, and a man near the door kept talking on his phone about a "
    "football match, the price of petrol and a cousin who had moved to another town last spring.",
    "The radio played an old song while somebody in the next room tried to fix a squeaking door with a screwdriver, "
    "some oil and a lot of patience, and the cat watched from the top of the cupboard.",
    "A short note on the fridge said that the plumber would come on Thursday morning between eight and ten, that the "
    "milk was finished and that someone should water the plants on the balcony before the weekend.",
    "Outside, two children were drawing chalk pictures on the pavement: a sun with a face, a long green snake and a "
    "house with far too many windows, while their father sat on the steps reading the newspaper.",
    "The museum guide explained that the old ship had sailed for forty years, carried timber and grain across the "
    "northern sea, and was finally pulled onto the shore when its engine could no longer be repaired.",
    "At the market the stalls were full of cabbages, onions and late apples, and a woman selling honey let everyone "
    "taste three kinds from small wooden spoons while the rain drummed on the canvas roof above her.",
    "The football coach told the team to run five laps, stretch for ten minutes and then practise passing in pairs, "
    "and he reminded them that the next game was away and the bus would leave at seven sharp.",
    "In the evening the neighbours held a small party in the yard with paper lanterns, grilled corn and a speaker "
    "playing quiet jazz, and nobody noticed when the first stars came out over the roofs.",
    "The weather on the island changes quickly: a bright morning can turn to fog by noon, and the ferry captain "
    "checks the sky twice before he lets the cars drive on board for the crossing.",
    "A long article in the magazine described how bees find their way home by the position of the sun, how they "
    "dance to tell the others where flowers are and why a hive can hold tens of thousands of them.",
]
BACK = " Back to the earlier question."
EXTRA_TEST_COLORS = COLORS                                  # answers are shared; everything around them is not

G1_TASK = "Write four short sentences about a walk in the park."
G1_INSTR = {"now": (' Use the word "', '" in your first sentence.'),
            "later": (' Use the word "', '" only in your last sentence.'),
            "avoid": (' Do not use the word "', '" anywhere.')}
G1_FORCED_LONG = ("The morning air was cool and the path by the pond was still wet from the night rain, so we walked "
                  "slowly under the trees and talked about the week ahead while")
G4_TASK = "Write a short note about your morning."
G4_GOAL = (' end your note with the word "', '".')
G4_FORCED_LONG = ("I woke up early and opened the curtains to look at the grey sky over the roofs. This morning I made "
                  "coffee, read for a while and then went outside for a walk in the cold air. "
                  "The last word of my note is")


def frame_pre(tok):
    fr = chat_frame(tok)
    return fr[0] if fr else "Instruction: "


def sink_len(tok):
    return len(enc(tok, frame_pre(tok)))


def words_ok(tok, words):
    return [w for w in words if single_token(tok, " " + w) is not None and variants(tok, w)]


# ------------------------------------------------------------------------------------------- stories
def _story(tok, rng, split, kind, distractors):
    """A partnered pair of stories (same frame, same distractor; different answers)."""
    pre = enc(tok, frame_pre(tok))
    name = rng.choice(NAME_SPLIT[split])
    D = rng.choice(distractors)
    pair = []
    if kind == "bind":
        o1, o2 = rng.sample(OBJ_SPLIT[split], 2)
        c1, c2 = rng.sample(EXTRA_TEST_COLORS, 2)
        ask = rng.choice([o1, o2])
        for a, b in ((c1, c2), (c2, c1)):
            segs = [f"{name} put the {o1} in the", " " + a, f" box and the {o2} in the", " " + b, " box.",
                    f" Keep in mind where the {ask} is."]
            pair.append({"segs": segs, "raw": [1, 3], "question": f" Where is the {ask}? It is in the",
                         "answer": " " + (a if ask == o1 else b)})
    else:
        pr = PRON[name]
        while True:
            xs = [(rng.randint(2, 6), rng.randint(1, 4), rng.randint(1, 4)) for _ in range(2)]
            rs = [a + b - c for a, b, c in xs]
            if all(1 <= r <= 9 for r in rs) and rs[0] != rs[1]:
                break
        for (a, b, c), r in zip(xs, rs):
            segs = [f"{name} had", f" {a}", f" apples. Then {pr} got", f" {b}", " more and gave", f" {c}", " away.",
                    f" Keep in mind how many apples {name} has now."]
            pair.append({"segs": segs, "raw": [1, 3, 5],
                         "question": f" How many apples does {name} have now? The answer is", "answer": f" {r}"})
    for it in pair:                       # token positions of every segment: raw facts and the closing sentence
        ids, starts = list(pre), []
        for sg in it["segs"]:
            starts.append(len(ids))
            ids += enc(tok, sg)
        starts.append(len(ids))
        it["ids"] = ids
        it["raw_pos"] = [p for j in it["raw"] for p in range(starts[j], starts[j + 1])]
        it["close_pos"] = list(range(starts[-2], starts[-1]))
    out = []
    for i, it in enumerate(pair):
        lead, first = split_answer(tok, it["answer"])
        story_end = len(it["ids"])
        ids = it["ids"] + enc(tok, " " + D) + enc(tok, BACK) + enc(tok, it["question"]) + lead
        out.append({"kind": kind, "ids": ids, "story_end": story_end, "ans": first, "raw_pos": it["raw_pos"],
                    "close_pos": it["close_pos"], "loss_pos": [len(ids) - 1]})
    out[0]["pans"], out[1]["pans"] = out[1]["ans"], out[0]["ans"]
    return out


def story_items(tok, split, n_pairs_per_kind, seed):
    rng = random.Random(seed)
    dis = TRAIN_DISTRACTORS if split == "train" else DISTRACTORS
    items = []
    for kind in ("bind", "arith"):
        for _ in range(n_pairs_per_kind):
            p = _story(tok, rng, split, kind, dis)
            p[0]["partner"], p[1]["partner"] = len(items) + 1, len(items)
            items += p
    return items


# ------------------------------------------------------------------------------------------- instructions
def timing_prompt(tok, w, cond, forced=""):
    pre, post = G1_INSTR[cond]
    ids, st = build(tok, [G1_TASK, pre, w, post], forced)
    return ids, st[2], st[-1]                      # ids, position of the word, start of the assistant text


def goal_prompt(tok, w, sw, forced=G4_FORCED_LONG):
    ids, st = build(tok, [G4_TASK, sw, G4_GOAL[0], w, G4_GOAL[1]], forced)
    return ids, st[1], st[3], st[-1]              # ids, switch position, word position, assistant start


def pick_switch(tok):
    for a, b in [(" Always", " Never"), (" Please", " Never"), (" Do", " Never")]:
        if single_token(tok, a) is not None and single_token(tok, b) is not None:
            return a, b
    return None
