"""InnerSpeech2, Gate 1b: staying before the decision (frozen model, measurement only).

    python gate1b.py                      # Qwen3-1.7B (run gate0b.py first: 1b-C reads B1's slot heads)
    python gate1b.py --tests fork
    python gate1b.py --smoke              # tiny random model on CPU (plumbing only)

    digits     Gate 1's 54%: is the correct digit special in J-space, or does every digit light up? (Neon)
    fork       The intersection: a riddle whose first clue forks; commit (hard, sampled), blend (soft tokens) or
               branch (separate cache branches weighed by how well the second clue fits each), against no guess.
               Does committing early hurt, and do branches beat the blend (the lionsheep)? (Antti, Sol, Neon)
    evaluator  The evaluator swap: two options imagined by the model before any state is given; then "right now I
               am tired / energetic". Does the state move the choice with the imagined branches fixed, and does
               mlp18 carry it? Where does the choosing position look? (Antti's ride; Neon's guardrails)

Results: runs/gate1b_results.txt, runs/<model>/digits.json, fork.json, evaluator.json; log runs/gate1b_log.txt.
"""
import gate0b
from is2 import g1b_digits, g1b_fork, g1b_eval

TESTS = {"digits": g1b_digits, "fork": g1b_fork, "evaluator": g1b_eval}

if __name__ == "__main__":
    gate0b.main(TESTS, "gate1b", "InnerSpeech2 Gate 1b results", "after Gate 1", __doc__)
