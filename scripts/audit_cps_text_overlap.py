"""Check contiguous phrase overlap against a specified local PDF corpus."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pypdfium2


def words(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"-\s*\n\s*(?=[a-z])", "", text)
    return re.findall(r"[^\W\d_]+", text.casefold())


def grams(tokens, size):
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("documents", nargs="+", type=Path)
    parser.add_argument("--phrase-length", type=int, default=12)
    args = parser.parse_args()
    if args.phrase_length <= 0:
        parser.error("Phrase length must be positive")
    sources = sorted(args.corpus.glob("*.pdf"))
    if not sources:
        parser.error("The corpus contains no PDFs")
    documents = {path.name: grams(words(path.read_text(encoding="utf-8")), args.phrase_length)
                 for path in args.documents}
    results = []
    for path in sources:
        with pypdfium2.PdfDocument(path) as pdf:
            pages = []
            for page in pdf:
                content = page.get_textpage()
                pages.append(content.get_text_range())
                content.close()
                page.close()
        tokens = words("\n".join(pages))
        if not tokens:
            raise ValueError(f"No extractable text in {path.name}")
        source_grams = grams(tokens, args.phrase_length)
        results.append(dict(source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            words_extracted=len(tokens),
                            matches={name: len(values & source_grams) for name, values in documents.items()}))
    report = dict(scope="Exact contiguous normalized text only; limited supplied PDF corpus",
                  phrase_length=args.phrase_length, documents=list(documents), results=results)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(documents)} files against {len(results)} PDFs.")
    print(f"Exact phrase overlaps: {sum(sum(r['matches'].values()) for r in results)}")


if __name__ == "__main__":
    main()
