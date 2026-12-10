"""
nlp_layer.py — Sentence construction and fluency polish from gesture tokens.

Responsibilities:
- De-duplicate: collapse consecutive identical gestures into one token.
- Hold filter: a gesture must be stable for HOLD_FRAMES frames before it counts.
- Map raw labels to natural words/phrases (e.g. "thank_you" -> "thank you").
- Fluency polish: apply capitalization, punctuation, and grammatical clause smoothing.
- Track the real average confidence of the gestures in a sentence.
- Expose a `SentenceBuffer` class that `inference.py` and the Web UI drive.
"""

from collections import deque
from typing import Optional
import re

# How many consecutive stable frames a gesture must hold before joining the sentence
HOLD_FRAMES = 2

# -- Token -> surface-form mapping --------------------------------------------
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
    "ok":          "okay",
    "call_me":     "call me",
    "cool":        "cool",
    "go":          "go",
    "good_luck":   "good luck",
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
        ['okay', 'good luck'] -> "Okay, good luck!"
    """
    if not words:
        return ""

    joined = " ".join(words).strip()
    if not joined:
        return ""

    greetings = {"hello", "hi", "hey"}
    clause_starters = {"please", "thank you", "yes", "no", "okay"}

    if len(words) > 1:
        first = words[0].lower()
        rest = " ".join(words[1:])
        if first in greetings or first in clause_starters:
            joined = f"{words[0]}, {rest}"

    joined = joined[0].upper() + joined[1:]
    joined = re.sub(r"\bi\b", "I", joined)

    last_word = words[-1].lower()
    if any(ex in last_word for ex in ("hello", "stop", "i love you", "peace", "good luck", "cool")):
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

    Typical usage (live loop):
        buf = SentenceBuffer(max_tokens=20)
        buf.update("hello", 0.97)      # every frame; joins only after HOLD_FRAMES stable frames
        sentence = buf.flush()         # "Hello!"
        buf.last_avg_confidence        # average confidence at flush time
    """

    def __init__(self, max_tokens: int = 20) -> None:
        self._tokens: deque[str] = deque(maxlen=max_tokens)
        self._raw_tokens: deque[str] = deque(maxlen=max_tokens)
        self._confs: deque[float] = deque(maxlen=max_tokens)
        self._last_token: Optional[str] = None
        self._candidate: Optional[str] = None
        self._candidate_count: int = 0
        self.last_avg_confidence: float = 0.0

    # -- hold filter ----------------------------------------------------------
    def update(self, label: str, confidence: float) -> bool:
        """Feed the stable label of every frame. It joins after HOLD_FRAMES consecutive frames."""
        if label == self._candidate:
            self._candidate_count += 1
        else:
            self._candidate = label
            self._candidate_count = 1
        if self._candidate_count >= HOLD_FRAMES:
            return self.push(label, confidence)
        return False

    def reset_hold(self) -> None:
        """Hand left the frame or confidence was low: restart the consecutive-frame count."""
        self._candidate = None
        self._candidate_count = 0

    # -- core -----------------------------------------------------------------
    def push(self, token: str, confidence: Optional[float] = None) -> bool:
        """
        Add a token if it differs from the previous one.
        Returns True if the token was newly added.
        """
        if token == self._last_token:
            return False
        self._raw_tokens.append(token)
        self._tokens.append(token_to_word(token))
        if confidence is not None:
            self._confs.append(float(confidence))
        self._last_token = token
        return True

    def flush(self, polish: bool = True) -> str:
        """Return the assembled sentence and reset the buffer."""
        words = list(self._tokens)
        if polish:
            sentence = polish_sentence(words)
        else:
            sentence = " ".join(words).strip()

        self.last_avg_confidence = (
            sum(self._confs) / len(self._confs) if self._confs else 0.0
        )

        self._tokens.clear()
        self._raw_tokens.clear()
        self._confs.clear()
        self._last_token = None
        self.reset_hold()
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
