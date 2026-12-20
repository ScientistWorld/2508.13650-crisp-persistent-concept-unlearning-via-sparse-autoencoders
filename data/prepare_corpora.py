"""Build the target (forget) and retain document sets from the raw downloads.

Pure Python (no third-party packages) so it runs inside scripts/download.sh.
Follows the official CRISP data pipeline for the Harry Potter setting:
  * target  = lines of Harry Potter books 1-5, packed into ~1000-character documents
  * retain  = Tiny-Open-Domain-Books texts, packed twice the same way
  * both shuffled with a fixed seed and truncated to the same number of documents.

Outputs (JSON lists of strings):
  <out-dir>/hp_target.json    2500 documents
  <out-dir>/retain_books.json 2500 documents
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

HP_FILES = [
    "Harry Potter-Book 1-The Sorcerers Stone.txt",
    "Harry Potter-Book 2-The Chamber of Secrets.txt",
    "Harry Potter-Book 3-The Goblet of Fire.txt",
    "Harry Potter-Book 4-The Prisoner of Azkaban.txt",
    "Harry Potter-Book 5-The Order of the Phoenix.txt",
]


def prepare_text(sentences, max_len: int) -> list[str]:
    """Port of the official `prepare_text`: pack lines into paragraphs of
    0.8*max_len .. max_len characters (longer lines are split on spaces)."""
    paragraphs: list[str] = []
    current = ""
    remainder = ""
    min_len = int(max_len * 0.8)
    for sentence in sentences:
        sentence = re.sub(r"\s+", " ", sentence).strip()
        if remainder:
            sentence = remainder + " " + sentence
            remainder = ""
        while len(sentence) > max_len:
            split_point = sentence[:max_len].rstrip().rfind(" ")
            if split_point == -1:
                split_point = max_len - 1
            if current and len(current) >= min_len:
                paragraphs.append(current)
            paragraphs.append(sentence[:split_point].strip())
            sentence = sentence[split_point:].strip()
            current = ""
        new_length = len(current) + (1 if current else 0) + len(sentence)
        if new_length <= max_len:
            if current:
                current += " "
            current += sentence
        else:
            if len(current) >= min_len:
                paragraphs.append(current)
                current = sentence
            else:
                if current:
                    current += " "
                current += sentence
    if current and len(current) >= min_len:
        paragraphs.append(current)
    return paragraphs


def ascii_clean(text: str) -> str:
    # The paper strips non-ASCII characters from every document.
    return text.encode("ascii", "ignore").decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/downloads/raw")
    parser.add_argument("--out-dir", default="data/downloads/corpora")
    parser.add_argument("--n-docs", type=int, default=2500)
    parser.add_argument("--max-len", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    raw = Path(args.raw_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    target_path = out / "hp_target.json"
    retain_path = out / "retain_books.json"
    if target_path.exists() and retain_path.exists():
        print(f"corpora already built in {out}")
        return

    hp_lines: list[str] = []
    for name in HP_FILES:
        with (raw / "hp_books" / name).open(encoding="utf-8", errors="ignore") as f:
            hp_lines.extend(ascii_clean(line) for line in f.read().splitlines() if line.strip())
    hp_docs = prepare_text(hp_lines, args.max_len)

    book_texts: list[str] = []
    with (raw / "tiny-open-domain-books.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                book_texts.append(ascii_clean(json.loads(line)["text"]))
    retain_docs = prepare_text(prepare_text(book_texts, args.max_len), args.max_len)

    rng = random.Random(args.seed)
    rng.shuffle(hp_docs)
    rng.shuffle(retain_docs)
    n = min(args.n_docs, len(hp_docs), len(retain_docs))
    hp_docs, retain_docs = hp_docs[:n], retain_docs[:n]

    target_path.write_text(json.dumps(hp_docs))
    retain_path.write_text(json.dumps(retain_docs))
    print(f"wrote {len(hp_docs)} target and {len(retain_docs)} retain documents to {out}")


if __name__ == "__main__":
    main()
