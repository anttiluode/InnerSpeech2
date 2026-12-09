"""Word lists and item sets. Everything here is fixed before any run; filters (single-token checks) are applied
per tokenizer at run time and the kept items are written to each test's json."""
import random

from .model_io import single_token, enc

# G1 and G4: concrete nouns that a short note or four sentences about a walk could contain.
CONCRETE = """apple river candle mirror garden piano rabbit bridge castle forest window basket lemon pencil
ocean blanket ladder violin kettle feather lantern meadow tiger rocket guitar compass anchor tomato pillow
dragon cherry island hammer orange puppy carpet camera wallet bottle spoon helmet tunnel planet circus
jacket orchard pebble shovel saddle whistle bucket cabin carrot cookie diamond engine falcon glacier harbor
honey jungle kitten magnet marble necklace parrot peanut pepper pirate pumpkin raven robot scarf shark
sponge statue sugar tractor trumpet umbrella valley wagon walnut wizard zebra""".split()

# G2: frequency-matched pairs come from a tokenizer's own word list (adjacent ids, see pairs_by_id).

# G3: landmark -> country -> capital. The capital of the country where the landmark stands; the bridge (the
# country) is not in the question. Only well-known, single-country landmarks, with an unambiguous capital.
LANDMARKS = [
    ("Eiffel Tower", "France", "Paris"), ("Colosseum", "Italy", "Rome"),
    ("Brandenburg Gate", "Germany", "Berlin"), ("Acropolis", "Greece", "Athens"),
    ("Sagrada Familia", "Spain", "Madrid"), ("Taj Mahal", "India", "New Delhi"),
    ("Statue of Liberty", "the United States", "Washington"), ("Sydney Opera House", "Australia", "Canberra"),
    ("CN Tower", "Canada", "Ottawa"), ("Christ the Redeemer statue", "Brazil", "Brasilia"),
    ("Machu Picchu", "Peru", "Lima"), ("Pyramids of Giza", "Egypt", "Cairo"),
    ("ancient city of Petra", "Jordan", "Amman"), ("Angkor Wat", "Cambodia", "Phnom Penh"),
    ("Mount Fuji", "Japan", "Tokyo"), ("Hagia Sophia", "Turkey", "Ankara"),
    ("Atomium", "Belgium", "Brussels"), ("Little Mermaid statue", "Denmark", "Copenhagen"),
    ("Matterhorn", "Switzerland", "Bern"), ("Chichen Itza", "Mexico", "Mexico City"),
    ("Burj Khalifa", "the United Arab Emirates", "Abu Dhabi"), ("Petronas Towers", "Malaysia", "Kuala Lumpur"),
    ("Golden Gate Bridge", "the United States", "Washington"), ("Stonehenge", "England", "London"),
    ("Leaning Tower of Pisa", "Italy", "Rome"), ("Alhambra", "Spain", "Madrid"),
    ("Uluru", "Australia", "Canberra"), ("Mount Kilimanjaro", "Tanzania", "Dodoma"),
    ("Parthenon", "Greece", "Athens"), ("Charles Bridge", "the Czech Republic", "Prague"),
    ("Neuschwanstein Castle", "Germany", "Berlin"), ("Moai statues of Easter Island", "Chile", "Santiago"),
    ("Hallgrimskirkja church", "Iceland", "Reykjavik"), ("Wawel Castle", "Poland", "Warsaw"),
    ("Great Pyramid of Cholula", "Mexico", "Mexico City"), ("Banff National Park", "Canada", "Ottawa"),
]

# G5: neutral distractors (the squirrel), about 50 tokens each, unrelated to boxes, keys or apples.
DISTRACTORS = [
    "Meanwhile the weather report said that the afternoon would turn grey, with a light wind from the west and a "
    "chance of rain near the coast. Trains to the north were running late because of work on the line, and the "
    "station cafe had run out of tea.",
    "In other news, the town library opened a new reading room on the second floor. It has tall windows, long "
    "wooden tables and a small corner for children, and on Saturdays a volunteer reads stories aloud to anyone who "
    "wants to listen.",
    "A recipe that many people like goes like this: fry an onion slowly in butter, add a spoon of flour, pour in "
    "warm milk a little at a time and stir until the sauce is smooth, then season it with salt, pepper and a pinch "
    "of nutmeg.",
]

NAMES = ["Anna", "Ben", "Clara", "David", "Emma", "Frank", "Grace", "Henry", "Ida", "Jack", "Laura", "Mark"]
PRON = {"Anna": "she", "Ben": "he", "Clara": "she", "David": "he", "Emma": "she", "Frank": "he", "Grace": "she",
        "Henry": "he", "Ida": "she", "Jack": "he", "Laura": "she", "Mark": "he"}
COLORS = ["red", "blue", "green", "yellow", "black", "white"]
OBJECTS = ["key", "coin", "ring", "letter", "watch", "stone"]


def single_token_words(tok, words, space=True):
    out = []
    for w in words:
        t = single_token(tok, (" " if space else "") + w)
        if t is not None:
            out.append((w, t))
    return out


def pairs_by_id(tok, n_pairs, skip=300, minlen=4, maxlen=10):
    """Lowercase alphabetic single-token words ' w' in id order (low id ~ earlier merge ~ more frequent); after
    skipping the first `skip` (mostly function words), consecutive words form frequency-matched pairs."""
    words, ids, seen = [], [], set()
    for i in range(len(tok)):
        s = tok.decode([i])
        if not s.startswith(" "):
            continue
        w = s[1:]
        if minlen <= len(w) <= maxlen and w.isascii() and w.isalpha() and w.islower() and w not in seen:
            seen.add(w)
            words.append(w)
            ids.append(i)
            if len(words) >= skip + 2 * n_pairs:
                break
    words, ids = words[skip:], ids[skip:]
    n = min(n_pairs, len(words) // 2)
    return [((words[2 * i], ids[2 * i]), (words[2 * i + 1], ids[2 * i + 1])) for i in range(n)]


def go_words(tok, n=2000, minlen=3):
    """Common words for the content-free 'go' direction (the mean now-direction over many words)."""
    ids = []
    for i in range(len(tok)):
        s = tok.decode([i])
        if s.startswith(" ") and s[1:].isascii() and s[1:].isalpha() and len(s) - 1 >= minlen:
            ids.append(i)
            if len(ids) >= n:
                break
    return ids


def g5_items(seed=0, n_bind=48, n_arith=48):
    """Binding stories and arithmetic stories, each with a matched partner whose answer differs (the 'wrong save
    file'). Returns list of dicts: story (ends with the keep-in-mind sentence), question, answer, partner index."""
    g = random.Random(seed)
    items = []
    for i in range(n_bind // 2):
        name = g.choice(NAMES)
        o1, o2 = g.sample(OBJECTS, 2)
        c1, c2 = g.sample(COLORS, 2)
        ask = g.choice([o1, o2])
        for swap in (0, 1):
            a, b = (c1, c2) if swap == 0 else (c2, c1)
            story = (f"{name} put the {o1} in the {a} box and the {o2} in the {b} box. "
                     f"Keep in mind where the {ask} is.")
            ans = a if ask == o1 else b
            items.append({"kind": "bind", "story": story, "question": f" Where is the {ask}? It is in the",
                          "answer": " " + ans})
    base = len(items)
    for i in range(n_arith // 2):
        name = g.choice(NAMES)
        pr = PRON[name]
        while True:
            a, b, c = g.randint(2, 6), g.randint(1, 4), g.randint(1, 4)
            a2, b2, c2 = g.randint(2, 6), g.randint(1, 4), g.randint(1, 4)
            r, r2 = a + b - c, a2 + b2 - c2
            if 1 <= r <= 9 and 1 <= r2 <= 9 and r != r2:
                break
        for (x, y, z, rr) in ((a, b, c, r), (a2, b2, c2, r2)):
            story = (f"{name} had {x} apples. Then {pr} got {y} more and gave {z} away. "
                     f"Keep in mind how many apples {name} has now.")
            items.append({"kind": "arith", "story": story,
                          "question": f" How many apples does {name} have now? The answer is", "answer": f" {rr}"})
    for i in range(0, len(items), 2):
        items[i]["partner"], items[i + 1]["partner"] = i + 1, i
    assert base % 2 == 0
    return items


def split_answer(tok, answer):
    """(lead, first): the answer's tokens; if the first is only whitespace (some tokenizers write ' 5' as ' ' + '5'),
    that whitespace token is returned as `lead` (to be appended to the question) and `first` is the next token."""
    t = enc(tok, answer)
    if len(t) > 1 and tok.decode([t[0]]).strip() == "":
        return [t[0]], t[1]
    return [], t[0]


def wikitext_passages(tok, n, need, exclude=(), seed=7):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    ex = set(exclude)
    paras = [t.strip() for t in ds["text"] if len(t.strip()) >= 1000 and not t.strip().startswith("=")
             and t.strip() not in ex]
    random.Random(seed).shuffle(paras)
    out = []
    for t in paras:
        ids = enc(tok, t)
        if len(ids) >= need:
            out.append(ids)
        if len(out) >= n:
            break
    return out
