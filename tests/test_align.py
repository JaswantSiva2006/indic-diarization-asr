"""Tests for CTC Viterbi alignment and word->speaker assignment (torch-free; torch is stubbed)."""
import sys
import types
from pathlib import Path

import numpy as np

if "torch" not in sys.modules:
    try:
        import torch  # noqa: F401
    except ImportError:
        fake = types.ModuleType("torch")
        fake.no_grad = lambda: (lambda f: f)
        sys.modules["torch"] = fake
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from align import _ctc_viterbi, _fill  # noqa: E402

# emissions: 10 frames, vocab {0: blank, 1: a, 2: b}; 'a' peaks at frames 2-3, 'b' at 6-7
em = np.full((10, 3), np.log(0.05))
em[:, 0] = np.log(0.9)
for t in (2, 3):
    em[t] = np.log([0.05, 0.9, 0.05])
for t in (6, 7):
    em[t] = np.log([0.05, 0.05, 0.9])
spans = _ctc_viterbi(em, [1, 2], 0)
assert spans == [(2, 3), (6, 7)], spans
# repeated token needs a blank in between
em2 = np.full((8, 2), np.log(0.1))
em2[:, 0] = np.log(0.9)
em2[1] = em2[5] = np.log([0.1, 0.9])
assert _ctc_viterbi(em2, [1, 1], 0) == [(1, 1), (5, 5)]
assert _fill([(0, 1), None, (2, 3)], 0, 3) == [(0, 1), (1, 2), (2, 3)]
# long sequence (> 127 CTC states): the backtrace must not overflow the int8 pointer table
n_tok = 100
em3 = np.full((3 * n_tok, 3), np.log(0.05))
em3[:, 0] = np.log(0.9)
for k in range(n_tok):
    em3[3 * k + 1] = np.log([0.05, 0.9, 0.05]) if k % 2 == 0 else np.log([0.05, 0.05, 0.9])
sp = _ctc_viterbi(em3, [1 if k % 2 == 0 else 2 for k in range(n_tok)], 0)
assert sp is not None and sp[-1] == (3 * (n_tok - 1) + 1,) * 2, sp[-1:]

from pipeline_v2 import assign_speakers, smooth, speech_windows  # noqa: E402

segs = [(0.0, 5.0, "A"), (4.0, 9.0, "B"), (12.0, 14.0, "A")]
words = [(1, 2), (4.2, 4.6), (4.6, 6), (10, 10.5), (12.5, 13)]
spk = assign_speakers(words, segs)
assert spk == ["A", "A", "B", "B", "A"], spk  # 4.2-4.6 overlaps both equally -> first max (A)
assert smooth(["A", "B", "A"], [(0, 1), (1, 1.2), (1.2, 2)]) == ["A", "A", "A"]
w = speech_windows(segs, 20.0, max_win=25.0)
assert w == [(0.0, 9.15), (11.85, 14.15)], w  # pauses > 1.5 s are not packed into one window
print("align / assignment tests passed")
