import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from der import der_jer  # noqa: E402

ref = [(0, 10, "A"), (10, 20, "B"), (15, 18, "A")]  # 3 s overlap, total ref speech = 23 s
# identical with renamed labels -> 0
r = der_jer(ref, [(0, 10, "x"), (10, 20, "y"), (15, 18, "x")], 20)
assert abs(r["der"]) < 1e-9 and abs(r["jer"]) < 1e-9, r
# missing the overlap entirely -> miss 3 s / 23
r = der_jer(ref, [(0, 10, "x"), (10, 20, "y")], 20)
assert abs(r["der"] - 3 / 23) < 1e-6 and abs(r["miss"] - 3) < 1e-6, r
# everything one speaker x (maps to A): miss 3 (overlap 15-18) + confusion 5 (10-15) + 2 (18-20) -> 10/23
r = der_jer(ref, [(0, 20, "x")], 20)
assert abs(r["der"] - 10 / 23) < 1e-6 and abs(r["conf"] - 7) < 1e-6, r
# JER: A ref = 13 s, B = 10 s; sys x = 0-20 maps to A: jac 13/20 -> 0.35 ; B unmapped -> 1 ; mean 0.675
assert abs(r["jer"] - 0.675) < 1e-6, r
# false alarm
r = der_jer(ref, [(0, 10, "x"), (10, 20, "y"), (15, 18, "x"), (5, 8, "z")], 20)
assert abs(r["fa"] - 3) < 1e-6 and abs(r["der"] - 3 / 23) < 1e-6, r
print("DER/JER tests passed")
