"""Download Wikipedia(en) + BookCorpus and dump cleaned plain-text shards.

We download the public, copyright-clean variants that are still hosted on the
HuggingFace Hub:

  - Wikipedia: `wikimedia/wikipedia` config `20231101.en` (≈ 20GB raw text).
    The legacy `wikipedia` loader requires apache_beam; the wikimedia mirror
    is pre-processed and trivially streamable.
  - BookCorpus: `bookcorpus/bookcorpus` (a community redistribution of the
    original Zhu et al. 2015 corpus). The original `bookcorpus` loader was
    deprecated in `datasets` v3, so we fall back to `bookcorpusopen` if the
    first is unavailable.

Each example is written as a single document on one line, with paragraphs
separated by `\\n`. Empty docs and very short (< 40 chars) docs are dropped.
Output shards are gzipped `.txt.gz` of ~512MB each to keep IO fast while
allowing parallel tokenisation downstream.
"""

from __future__ import annotations

import argparse
import gzip
import io
import logging
import os
import re
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("download_corpus")

SHARD_BYTES = 512 * 1024 * 1024  # 512 MB per shard (compressed estimate)
MIN_DOC_CHARS = 40

_WS = re.compile(r"[ \t]+")
_TRAILING_REFS = re.compile(r"\n(?:References|External links|See also|Further reading|Notes)\b.*$", re.DOTALL)


def _clean_wiki(text: str) -> str:
    # wikimedia/wikipedia already strips wiki markup. We just collapse
    # excessive whitespace and drop the trailing reference dump.
    text = _TRAILING_REFS.sub("", text)
    text = "\n".join(_WS.sub(" ", line).strip() for line in text.splitlines())
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _clean_book(text: str) -> str:
    text = _WS.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


class _Sharder:
    """Append-only sharded gzip writer.

    The first shard is opened lazily on the first `write()` so that callers
    that end up writing zero documents (e.g. when every BookCorpus mirror is
    unavailable) don't pollute the output directory with an empty .txt.gz
    that downstream globs would then pick up.
    """

    def __init__(self, out_dir: Path, name: str):
        self.out_dir = out_dir
        self.name = name
        self.idx = 0
        self.bytes_written = 0
        self.fh: gzip.GzipFile | None = None
        self.docs = 0

    @property
    def num_shards(self) -> int:
        return self.idx + 1 if self.docs else 0

    def _open(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{self.name}-{self.idx:05d}.txt.gz"
        log.info("Opening shard %s", path)
        self.fh = gzip.open(path, "wb")
        self.bytes_written = 0

    def write(self, doc: str) -> None:
        if len(doc) < MIN_DOC_CHARS:
            return
        if self.fh is None:
            self._open()
        chunk = (doc + "\n\n<<<DOC_BOUNDARY>>>\n\n").encode("utf-8")
        self.fh.write(chunk)
        self.bytes_written += len(chunk)
        self.docs += 1
        if self.bytes_written >= SHARD_BYTES:
            self.fh.close()
            self.idx += 1
            self._open()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def download_wikipedia(out_dir: Path, max_docs: int | None) -> int:
    log.info("Streaming Wikipedia (wikimedia/wikipedia 20231101.en)…")
    ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    sharder = _Sharder(out_dir, "wiki")
    seen = 0
    for ex in ds:
        sharder.write(_clean_wiki(ex["text"]))
        seen += 1
        if max_docs and sharder.docs >= max_docs:
            break
        if seen % 100000 == 0:
            log.info("  wiki: seen=%d kept=%d", seen, sharder.docs)
    sharder.close()
    log.info("Wikipedia done: kept %d docs in %d shards", sharder.docs, sharder.num_shards)
    return sharder.docs


def download_bookcorpus(out_dir: Path, max_docs: int | None) -> int:
    sharder = _Sharder(out_dir, "books")
    candidates = [
        ("bookcorpus/bookcorpus", None),
        ("bookcorpus", None),
        ("bookcorpusopen", None),
    ]
    ds = None
    last_err = None
    for repo, cfg in candidates:
        try:
            log.info("Trying %s%s…", repo, f" ({cfg})" if cfg else "")
            kwargs = {"split": "train", "streaming": True}
            if cfg:
                kwargs["name"] = cfg
            ds = load_dataset(repo, **kwargs)
            log.info("Using %s", repo)
            break
        except Exception as err:  # pragma: no cover
            last_err = err
            log.warning("%s failed: %s", repo, err)
    if ds is None:
        log.error("All BookCorpus candidates failed (last error: %s).", last_err)
        log.error("Continuing with Wikipedia only. To restore the original BERT corpus, "
                  "supply a local BookCorpus dump and rerun preprocessing.")
        sharder.close()
        return 0

    # bookcorpus is one sentence per row; bookcorpusopen is one book per row.
    sent_buf: list[str] = []
    for ex in ds:
        text = ex.get("text") or ex.get("title") or ""
        if not text:
            continue
        if len(text) < 200:
            # bookcorpus row-per-sentence format: accumulate into pseudo-docs of ~4KB.
            sent_buf.append(text.strip())
            if sum(len(s) for s in sent_buf) > 4000:
                sharder.write(_clean_book("\n".join(sent_buf)))
                sent_buf = []
        else:
            sharder.write(_clean_book(text))
        if max_docs and sharder.docs >= max_docs:
            break
        if sharder.docs and sharder.docs % 50000 == 0:
            log.info("  books: kept=%d", sharder.docs)
    if sent_buf:
        sharder.write(_clean_book("\n".join(sent_buf)))
    sharder.close()
    log.info("BookCorpus done: kept %d docs in %d shards", sharder.docs, sharder.num_shards)
    return sharder.docs


def main() -> int:
    p = argparse.ArgumentParser(description="Download wiki + bookcorpus")
    p.add_argument("--out-dir", required=True, help="Output base dir")
    p.add_argument("--raw-subdir", default="raw",
                   help="Subdirectory under --out-dir for raw shards "
                        "(used by smoke/debug presets to coexist with full).")
    p.add_argument("--skip-wiki", action="store_true")
    p.add_argument("--skip-books", action="store_true")
    p.add_argument("--max-wiki-docs", type=int, default=None,
                   help="Smoke-test cap on number of wiki docs (None=full corpus)")
    p.add_argument("--max-book-docs", type=int, default=None,
                   help="Smoke-test cap on number of book docs (None=full corpus)")
    args = p.parse_args()

    out = Path(args.out_dir)
    wiki_dir = out / args.raw_subdir / "wikipedia"
    book_dir = out / args.raw_subdir / "bookcorpus"

    n_wiki = 0
    n_book = 0
    if not args.skip_wiki:
        n_wiki = download_wikipedia(wiki_dir, args.max_wiki_docs)
    if not args.skip_books:
        n_book = download_bookcorpus(book_dir, args.max_book_docs)

    log.info("DONE: wiki_docs=%d, book_docs=%d, total=%d", n_wiki, n_book, n_wiki + n_book)
    return 0


if __name__ == "__main__":
    # All shards are explicitly closed inside the download functions, so we
    # force-exit via os._exit to bypass HF datasets' streaming-iterator
    # finaliser which can hang for minutes on Wikipedia after we break out
    # of the loop. There's no Python-side cleanup left to do at this point.
    rc = main()
    os._exit(rc)
