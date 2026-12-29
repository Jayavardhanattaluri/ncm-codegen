from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ncm_codegen.tokenizer import CodeTokenizer  # noqa: E402

SAMPLE_TEXTS = [
    'def add(a, b):\n    """Return the sum of a and b."""\n    return a + b\n',
    'def is_even(n: int) -> bool:\n    """Check whether n is even."""\n    if n % 2 == 0:\n        return True\n    return False\n',
    'def greet(name):\n    """Greet someone."""\n    message = f"Hello, {name}!"\n    print(message)\n    return message\n',
    'def squares(xs):\n    """Return squared values."""\n    return [x * x for x in xs if x is not None]\n',
    'def parse(text):\n    """Parse key=value pairs."""\n    out = {}\n    for line in text.splitlines():\n        if "=" in line:\n            k, v = line.split("=", 1)\n            out[k.strip()] = v.strip()\n    return out\n',
    'def fib(n):\n    """Compute Fibonacci numbers."""\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n',
]


@pytest.fixture(scope="session")
def tiny_tok(tmp_path_factory) -> CodeTokenizer:
    texts = SAMPLE_TEXTS * 20 + ["x = 1  # comment\n", "s = 'héllo wörld ✓'\n", "a == b != c <= d >= e ** f // g\n"] * 5
    tok = CodeTokenizer.train(texts, vocab_size=320, min_frequency=1)
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(path)
    # Verify reload works too.
    return CodeTokenizer.load(path)
