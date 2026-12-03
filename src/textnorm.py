"""Text normalisation for fair WER on code-mixed Indic speech.

Reference convention: English loanwords and numbers are written in native script followed by the
English/digit form in parentheses, e.g. "कॉफी(coffee)", "एक(1)", "app-ಅನ್ನು". Different ASR systems
render the same spoken word as native script ("कॉफी"), Latin ("coffee") or digits ("1"). Scoring
these as errors measures orthographic convention, not recognition.

Two scoring views are produced:
  * raw   : NFC + punctuation/tag stripping only (native-script reference, no mapping);
  * norm  : additionally maps Latin-script / digit tokens of a hypothesis onto the native spelling
            used by the reference transcribers.  The mapping lexicon is harvested from the
            "native(english)" pairs in the references of the *same script*, and is applied
            identically to every system (baseline and improved), so it never favours one pipeline.
            It is used for scoring only; no pipeline ever sees it.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict

from data import char_script, dominant_script

_TAG_RE = re.compile(r"<[^>]*>|\[[^\]]*\]")
_PAREN_RE = re.compile(r"\s*\([^)]*\)")
_PAIR_RE = re.compile(r"(\S+?)\s*\(([^)]+)\)")
_ZW = dict.fromkeys(map(ord, "​‌‍﻿­"), None)
# keep letters, combining marks and digits; everything else becomes a space
_KEEP_CATS = ("L", "M", "N")


def _strip_punct(s: str) -> str:
    return "".join(ch if unicodedata.category(ch)[0] in _KEEP_CATS else " " for ch in s)


def base_norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s).translate(_ZW)
    s = _TAG_RE.sub(" ", s)
    s = s.replace("-", " ")
    s = _strip_punct(s).lower()
    return " ".join(s.split())


def ref_native(s: str) -> str:
    """Reference text -> native-script form (drop the (english) glosses)."""
    return base_norm(_PAREN_RE.sub("", s))


class LoanwordLexicon:
    """english/digit token -> native spelling, per script, harvested from reference glosses."""

    def __init__(self) -> None:
        self.table: dict[str, dict[str, str]] = {}

    @classmethod
    def from_references(cls, texts_by_script: dict[str, list[str]]) -> "LoanwordLexicon":
        lex = cls()
        for script, texts in texts_by_script.items():
            counts: dict[str, Counter] = defaultdict(Counter)
            for t in texts:
                t = unicodedata.normalize("NFC", t).translate(_ZW)
                for native, gloss in _PAIR_RE.findall(t):
                    native = base_norm(native.split("-")[0])
                    gloss_toks = base_norm(gloss.split("-")[0]).split()
                    nat_toks = native.split()
                    if not nat_toks or not gloss_toks:
                        continue
                    if len(gloss_toks) == 1 and len(nat_toks) == 1:
                        counts[gloss_toks[0]][nat_toks[0]] += 1
                    elif len(gloss_toks) > 1:  # "thank you" -> one native token
                        counts[" ".join(gloss_toks)][" ".join(nat_toks)] += 1
            lex.table[script] = {g: c.most_common(1)[0][0] for g, c in counts.items()}
        return lex

    def map_text(self, text: str, script: str) -> str:
        table = self.table.get(script, {})
        toks = text.split()
        out, i = [], 0
        while i < len(toks):
            tok = toks[i]
            if i + 1 < len(toks) and f"{tok} {toks[i + 1]}" in table and _is_foreign(tok, script):
                out.append(table[f"{tok} {toks[i + 1]}"])
                i += 2
                continue
            out.append(table.get(tok, tok) if _is_foreign(tok, script) else tok)
            i += 1
        return " ".join(out)


def _is_foreign(tok: str, script: str) -> bool:
    return any(c.isdigit() for c in tok) or any(char_script(c) == "Latin" for c in tok)


def hyp_norm(text: str, script: str, lex: LoanwordLexicon | None) -> str:
    t = base_norm(text)
    return lex.map_text(t, script) if lex is not None else t


def script_of_clip(ref_texts: list[str]) -> str:
    return dominant_script(" ".join(ref_texts))
