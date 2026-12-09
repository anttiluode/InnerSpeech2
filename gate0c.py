"""InnerSpeech2, Gate 0c: brake or copy suppression, and the efference copy (frozen model, measurement only).

    python gate0c.py                      # Qwen3-1.7B, C1 and C2 (run gate0b.py first: C1 uses B1's heads)
    python gate0c.py --tests c2
    python gate0c.py --smoke              # tiny random model on CPU (plumbing only)

    C1  The 10 heads that push down the word they look at (B1): a timing brake or copy suppression? Free writing
        with the heads zeroed under "use apple now / only at the end / never" (Neon's Tourette test), and their
        braking over time on matched text, against what the word's probability alone explains (Sol).
    C2  The efference copy: the same thought fed back in a silent slot as text, as the state before the word, as
        the state after the word (Sol), as a soft token from the model's own next-word distribution at three
        sharpness levels (Neon), and as the J-lens mix.

Results: runs/gate0c_results.txt, runs/<model>/c1.json, c2.json, live log runs/gate0c_log.txt.
"""
import gate0b
from is2 import c1_brake, c2_efference

TESTS = {"c1": c1_brake, "c2": c2_efference}

if __name__ == "__main__":
    gate0b.main(TESTS, "gate0c", "InnerSpeech2 Gate 0c results", "after Gate 0b", __doc__)
