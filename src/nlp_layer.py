"""
nlp_layer.py — Sentence construction and fluency polish from gesture tokens.

Responsibilities:
- De-duplicate: collapse consecutive identical gestures into one token.
- Map raw labels to natural words/phrases (e.g. "thank_you" → "thank you").
- Fluency polish: apply capitalization, punctuation, and grammatical clause smoothing.
- Expose a `SentenceBuffer` class that `inference.py` and the Web UI drive.
"""

from collections import deque
from typing import Optional
import re

# ── Token → surface-form mapping ──────────────────────────────────────────────
_TOKEN_MAP: dict[str, str] = {
    "hello":       "hello",
    "yes":         "yes",
    "no":          "no",
    "please":      "please",
    "thank_you":   "thank you",
    "i_love_you":  "I love you",
    "peace":       "peace",
    "thumbs_up":   "good",
    "thumbs_down": "not good",
    "stop":        "stop",
}


def token_to_word(token: str) -> str:
    """Map a raw gesture label to its display/speech surface form."""
    return _TOKEN_MAP.get(token, token.replace("_", " "))


def polish_sentence(words: list[str]) -> str:
    """
    Format a list of word phrases into a grammatically fluent, punctuated sentence.

    Examples:
        ['hello'] -> "Hello!"
        ['hello', 'thank you'] -> "Hello, thank you!"
        ['please', 'stop'] -> "Please, stop!"
        ['yes', 'good'] -> "Yes, good."
        ['I love you'] -> "I love you!"
    """
    if not words:
        return ""

    # Join into preliminary text
    joined = " ".join(words).strip()
    if not joined:
        return ""

    # Common clause transitions (e.g. "hello please" -> "Hello, please")
    greetings = {"hello", "hi", "hey"}
    clause_starters = {"please", "thank you", "yes", "no"}

    # Clause segmentation if multiple distinct intent tokens
    if len(words) > 1:
        first = words[0].lower()
        rest = " ".join(words[1:])
        if first in greetings or first in clause_starters:
            joined = f"{words[0]}, {rest}"

    # Capitalize the first letter
    joined = joined[0].upper() + joined[1:]

    # Ensure standalone lowercase " i " becomes " I "
    joined = re.sub(r"\bi\b", "I", joined)

    # Determine end punctuation
    last_word = words[-1].lower()
    if any(ex in last_word for ex in ("hello", "stop", "i love you", "peace")):
        punct = "!"
    elif last_word in ("no", "yes"):
        punct = "!" if len(words) == 1 else "."
    else:
        punct = "."

    if not joined.endswith((".", "!", "?")):
        joined += punct

    return joined


class SentenceBuffer:
    """
    Collects gesture tokens, performs temporal de-duplication, and builds fluent sentences.

    Typical usage:
        buf = SentenceBuffer(max_tokens=20)
        buf.push("hello")
        buf.push("hello")       # Ignored as duplicate
        buf.push("thank_you")
        sentence = buf.flush()  # Returns "Hello, thank you!"
    """

    def __init__(self, max_tokens: int = 20) -> None:
        self._tokens: deque[str] = deque(maxlen=max_tokens)
        self._raw_tokens: deque[str] = deque(maxlen=max_tokens)
        self._last_token: Optional[str] = None

    def push(self, token: str) -> bool:
        """
        Add a token if it differs from the previous one.
        Returns True if the token was newly added.
        """
        if token == self._last_token:
            return False
        self._raw_tokens.append(token)
        self._tokens.append(token_to_word(token))
        self._last_token = token
        return True

    def flush(self, polish: bool = True) -> str:
        """
        Return the assembled sentence and reset the buffer.
        """
        words = list(self._tokens)
        if polish:
            sentence = polish_sentence(words)
        else:
            sentence = " ".join(words).strip()

        self._tokens.clear()
        self._raw_tokens.clear()
        self._last_token = None
        return sentence

    def peek(self, polish: bool = False) -> str:
        """Return the current (unflushed) sentence without clearing the buffer."""
        words = list(self._tokens)
        if polish:
            return polish_sentence(words)
        return " ".join(words).strip()

    def get_current_raw_tokens(self) -> list[str]:
        """Return a copy of the current raw gesture token list."""
        return list(self._raw_tokens)

    def __len__(self) -> int:
        return len(self._tokens)

    def is_empty(self) -> bool:
        return len(self._tokens) == 0
