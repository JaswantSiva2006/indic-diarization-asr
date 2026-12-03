"""Sanity tests for cpWER / WDER / WER and the text normaliser (run: python tests/test_metrics.py CSV)."""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data import load_clips  # noqa: E402
from metrics import cpwer, segments_to_words, wer_and_wder  # noqa: E402
from textnorm import LoanwordLexicon, base_norm, hyp_norm, ref_native  # noqa: E402

ref = segments_to_words([(0, 2, "A", "a b c d"), (2, 4, "B", "e f g h")])

# 1. perfect hypothesis with permuted labels -> 0 everywhere
hyp = segments_to_words([(0, 2, "x", "a b c d"), (2, 4, "y", "e f g h")])
c, w = cpwer(ref, hyp), wer_and_wder(ref, hyp)
assert c["cpwer"] == 0 and w["wer"] == 0 and w["wder"] == 0, (c, w)

# 2. right words, one speaker for everything -> WER 0, WDER 0.5, cpWER = 4 del + 4 ins / 8 = 1.0
hyp = segments_to_words([(0, 4, "x", "a b c d e f g h")])
c, w = cpwer(ref, hyp), wer_and_wder(ref, hyp)
assert w["wer"] == 0 and abs(w["wder"] - 0.5) < 1e-9 and abs(c["cpwer"] - 1.0) < 1e-9, (c, w)

# 3. one substitution, speakers right -> WER = cpWER = 1/8, WDER 0
hyp = segments_to_words([(0, 2, "x", "a b z d"), (2, 4, "y", "e f g h")])
c, w = cpwer(ref, hyp), wer_and_wder(ref, hyp)
assert abs(c["cpwer"] - 1 / 8) < 1e-9 and abs(w["wer"] - 1 / 8) < 1e-9 and w["wder"] == 0, (c, w)

# 4. last word of A attributed to B -> WDER 1/8, cpWER 2/8 (1 del + 1 ins)
hyp = segments_to_words([(0, 1.5, "x", "a b c"), (1.5, 4, "y", "d e f g h")])
c, w = cpwer(ref, hyp), wer_and_wder(ref, hyp)
assert abs(w["wder"] - 1 / 8) < 1e-9 and abs(c["cpwer"] - 2 / 8) < 1e-9, (c, w)
print("metric unit tests passed")

# 5. normaliser on the real references
if len(sys.argv) > 1:
    clips = load_clips(sys.argv[1])
    by = defaultdict(list)
    for cl in clips:
        by[cl.script].extend(t.text for t in cl.turns)
    lex = LoanwordLexicon.from_references(by)
    for s, tab in lex.table.items():
        ex = list(tab.items())[:6]
        print(s, len(tab), ex)
    t = clips[0].turns[3].text
    print("REF  :", t[:160])
    print("NATIV:", ref_native(t)[:160])
    print("HYP  :", hyp_norm("aaj apan CCBK special coffee 1 cricket YouTube channel", clips[0].script, lex))
    print(base_norm("नमस्कार, मी गौरव जोशी. <laughter> ‍ok"))
