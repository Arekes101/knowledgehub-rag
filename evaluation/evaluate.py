"""Measures how often search finds the passage that answers a question. Needs no Gemini key.

Run it with: python -m evaluation.evaluate
"""

import argparse
import json
from pathlib import Path

from app.index import DocumentIndex, load_embedder
from app.pdf import Chunk, split_text

FOLDER = Path(__file__).parent
DEPTH = 10


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minimum", type=float, default=0, help="fail if hybrid search finds fewer in its top 5")
    parser.add_argument("--misses", action="store_true", help="list the questions that hybrid search gets wrong")
    arguments = parser.parse_args()

    index = DocumentIndex(load_embedder())
    for path in sorted((FOLDER / "documents").glob("*.txt")):
        index.add([Chunk(path.stem, 1, text) for text in split_text(path.read_text(encoding="utf-8"))])
    questions = json.loads((FOLDER / "questions.json").read_text(encoding="utf-8"))
    passages = sum(document["chunks"] for document in index.documents())
    print(f"{len(questions)} questions, {passages} passages\n")

    print(f"{'Search':<10}{'Top 1':>8}{'Top 3':>8}{'Top 5':>8}{'MRR':>8}")
    for mode in ("keyword", "semantic", "hybrid"):
        ranks = []
        for item in questions:
            found = [item["expected"] in match.chunk.text for match in index.search(item["question"], DEPTH, mode)]
            ranks.append(found.index(True) + 1 if True in found else None)
        top = {k: sum(rank is not None and rank <= k for rank in ranks) / len(ranks) for k in (1, 3, 5)}
        mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)
        print(f"{mode:<10}{top[1]:>8.1%}{top[3]:>8.1%}{top[5]:>8.1%}{mrr:>8.2f}")

    if arguments.misses:
        for item, rank in zip(questions, ranks, strict=True):
            if rank != 1:
                print(f"rank {rank}: {item['question']}")
    if top[5] < arguments.minimum:
        raise SystemExit(f"Hybrid search found {top[5]:.1%} in its top 5, expected at least {arguments.minimum:.1%}")


if __name__ == "__main__":
    main()
