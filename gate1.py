"""InnerSpeech2, Gate 1: the first closed loop (frozen model, the question only, no hints).

    python gate1.py                       # Qwen3-1.7B (same setup as gate0.py: ../OffsetResolvedJspaceLens)
    python gate1.py --smoke               # tiny random model on CPU (plumbing only)

The model opens its own thought mode and hears its own next-word distribution fed back as silent soft tokens
(C2's efference copy), for 0, 1, 2, 4, 8 and 32 ticks, then answers. Compared with the same number of hard
tokens (thinking out loud), neutral pause tokens (compute without content) and the first soft tick repeated
(the echo chamber), on 2-hop landmark questions and 3-step arithmetic. The J-space observer watches every tick.

Results: runs/gate1_results.txt, runs/<model>/loop.json, live log runs/gate1_log.txt.
"""
import gate0b
from is2 import gate1_loop

TESTS = {"loop": gate1_loop}

if __name__ == "__main__":
    gate0b.main(TESTS, "gate1", "InnerSpeech2 Gate 1 results", "after Gate 0c", __doc__)
