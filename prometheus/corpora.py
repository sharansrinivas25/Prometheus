"""The five text domains, and the shared tokeniser they all use.

One base model is pretrained on Shakespeare. Adapters then specialise it onto
four other domains, chosen to span a range of distances from the base:

    austen      19th century English prose      moderate shift
    sherlock    19th century detective prose    moderate shift
    bible       archaic English, verse-numbered larger shift
    python      source code                     very large shift

The spread is the point. A rank that is plenty for Austen may be nowhere near
enough for Python, and that only shows up if the domains actually differ.

The tokeniser is fitted on the **union** of all five vocabularies (95
characters), not on Shakespeare alone (65). Fitting on Shakespeare would leave
the model unable to represent a brace or a backslash, so the Python adapter
would be scored on text it is structurally incapable of producing.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .base import CharTokenizer

DATA = Path("data")

#: name -> (url, text to start after, text to stop at)
SOURCES: dict[str, tuple[str, str | None, str | None]] = {
    "shakespeare": (
        "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
        "data/tinyshakespeare/input.txt", None, None),
    "austen": (
        "https://raw.githubusercontent.com/GITenberg/Pride-and-Prejudice_1342/"
        "master/1342.txt",
        "It is a truth universally acknowledged", "End of the Project Gutenberg"),
    "sherlock": (
        "https://raw.githubusercontent.com/GITenberg/"
        "The-Adventures-of-Sherlock-Holmes_1661/master/1661.txt",
        "To Sherlock Holmes she is always", "End of the Project Gutenberg"),
    "bible": (
        "https://raw.githubusercontent.com/mxw/grmr/master/src/finaltests/bible.txt",
        None, None),
    "python": (
        "https://raw.githubusercontent.com/python/cpython/main/Lib/argparse.py",
        None, None),
}

BASE_DOMAIN = "shakespeare"
ADAPTER_DOMAINS = ("austen", "sherlock", "bible", "python")

#: the Bible file is much larger than the others; truncated so no single domain
#: dominates, and so "more data" is not a confound when comparing adapters
MAX_CHARS = 1_200_000


@dataclass
class Domain:
    name: str
    text: str

    def __repr__(self) -> str:
        return f"Domain({self.name}, {len(self.text):,} chars)"


def download(name: str, path: Path | None = None) -> Path:
    if name not in SOURCES:
        raise ValueError(f"unknown domain {name!r}; expected one of {list(SOURCES)}")
    path = path or DATA / f"{name}.txt"
    if path.exists():
        return path
    url, start_s, end_s = SOURCES[name]
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(url, timeout=120).read().decode("utf-8", "replace")
    raw = raw.replace("\r\n", "\n")
    if start_s and (i := raw.find(start_s)) > 0:
        raw = raw[i:]                       # drop the Gutenberg licence header
    if end_s and (j := raw.find(end_s)) > 0:
        raw = raw[:j]                       # and the footer
    path.write_text(raw[:MAX_CHARS], encoding="utf-8")
    return path


def load_domain(name: str) -> Domain:
    return Domain(name, download(name).read_text(encoding="utf-8"))


def load_all() -> dict[str, Domain]:
    return {n: load_domain(n) for n in SOURCES}


def shared_tokenizer(domains: dict[str, Domain] | None = None) -> CharTokenizer:
    """A character tokeniser covering every domain.

    Fitted across all of them so a single vocabulary and a single embedding
    table serve every adapter. Adapters change the weights, never the shape of
    the model, and a per-domain vocabulary would break that.
    """
    domains = domains or load_all()
    return CharTokenizer("".join(d.text for d in domains.values()))
