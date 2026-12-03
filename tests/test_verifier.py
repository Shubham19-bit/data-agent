"""Verifier tests. Run with `python -m pytest tests` or `python tests/test_verifier.py`.

The four `test_before_fix_*` cases are real answers that FAILED before the
matching fixes (logs/before_fix). The `test_guard_*` cases make sure the
fixes did not make the verifier accept wrong values.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.verifier import _matches, verify  # noqa: E402

DATA = str(ROOT / "data" / "Titanic-Dataset.csv")
FIXTURES = json.loads((ROOT / "tests" / "fixtures" / "before_fix_answers.json").read_text(encoding="utf-8"))


def _verdict(name):
    verdict, reasons = verify(FIXTURES[name]["answer"], DATA)
    return verdict, reasons


# --- the four failed runs -------------------------------------------------

def test_before_fix_null_port():            # rule 1: claim "null" vs cell None
    verdict, reasons = _verdict("null_port")
    assert verdict == "PASS", reasons


def test_before_fix_size_label():           # rule 2: claim "size 1" vs cell 1
    verdict, reasons = _verdict("size_label")
    assert verdict == "PASS", reasons


def test_before_fix_females_plural():       # rule 3: claim "females" vs cell "female"
    verdict, reasons = _verdict("females_plural")
    assert verdict == "PASS", reasons


def test_before_fix_cabin_truncated():      # rule 4: 0.2998544395924308 vs 0.29985443959243085
    verdict, reasons = _verdict("cabin_truncated")
    assert verdict == "PASS", reasons


# --- guards: the fixes must not accept wrong values -----------------------

def test_guard_null_vs_value():
    assert not _matches("null", "C")
    assert not _matches("C", None)


def test_guard_label_wrong_number():
    assert not _matches("size 2", 1)
    assert not _matches("size 1 or 2", 1)     # more than one number: not extracted


def test_guard_text():
    assert _matches(" Female ", "female")
    assert not _matches("male", "female")
    assert not _matches("s", "")               # a lone 's' is not stripped


def test_guard_tolerance():
    assert _matches("53.98", 53.98)
    assert _matches("53.97", 53.98)            # |diff| = 0.01 <= 10^-2
    assert not _matches("53.96", 53.98)
    assert not _matches("537", 538)            # whole numbers stay exact
    assert not _matches("1", 0.92)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL  {name}  {e}")
    sys.exit(1 if failed else 0)
