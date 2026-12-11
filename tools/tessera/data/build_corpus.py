# -*- coding: utf-8 -*-
"""阶段 1：构建 10~50 MB 纯英文 ASCII 语料（Project Gutenberg 纯文本）。

规则
----
* 只用 Gutenberg 的 plain text（pgNNNN.txt），不下载压缩包；
* 去掉 Gutenberg 头尾（*** START/END OF ... ***）；
* 统一 \\r\\n -> \\n；只保留可打印 ASCII 0x20-0x7E 与 \\n；
* 按空行切段；段落里原始非 ASCII 字符占比 > 1% 或清洗后长度 < 80 的整段丢弃；
* 文档 = 段落序列，每篇文档末尾插一个 0x02（EOS，沿用 train.py 的字节级约定）。

产物
----
  tools/tessera/data/corpus_en.txt        全部文档（EOS 分隔）
  tools/tessera/data/corpus_meta.json     来源 URL / 原始大小 / 清洗统计
  tools/tessera/data/raw/pgNNNN.txt       原始下载（便于复核）
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "corpus_en.txt"
META = HERE / "corpus_meta.json"
EOS = 0x02

# 纯英文、以 ASCII 散文为主的长文本（Gutenberg id）
BOOKS = [
    (11, "Alice's Adventures in Wonderland"),
    (12, "Through the Looking-Glass"),
    (16, "Peter Pan"),
    (35, "The Time Machine"),
    (36, "The War of the Worlds"),
    (45, "Anne of Green Gables"),
    (46, "A Christmas Carol"),
    (55, "The Wonderful Wizard of Oz"),
    (74, "The Adventures of Tom Sawyer"),
    (76, "Adventures of Huckleberry Finn"),
    (84, "Frankenstein"),
    (98, "A Tale of Two Cities"),
    (100, "The Complete Works of Shakespeare"),
    (113, "The Secret Garden"),
    (120, "Treasure Island"),
    (158, "Emma"),
    (161, "Sense and Sensibility"),
    (174, "The Picture of Dorian Gray"),
    (205, "The Great Gatsby"),
    (219, "Heart of Darkness"),
    (345, "Dracula"),
    (768, "Wuthering Heights"),
    (1080, "A Modest Proposal"),
    (1232, "The Prince"),
    (1260, "Jane Eyre"),
    (1342, "Pride and Prejudice"),
    (1400, "Great Expectations"),
    (1497, "The Republic"),
    (1661, "The Adventures of Sherlock Holmes"),
    (1952, "The Yellow Wallpaper"),
    (2542, "A Doll's House"),
    (2591, "Grimms' Fairy Tales"),
    (2600, "War and Peace"),
    (2701, "Moby Dick"),
    (3207, "Leviathan"),
    (3300, "The Wealth of Nations"),
    (4300, "Ulysses"),
]

URLS = [
    "https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt",
    "https://www.gutenberg.org/files/{i}/{i}-0.txt",
]


def fetch(i: int) -> Path | None:
    dst = RAW / f"pg{i}.txt"
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    for tpl in URLS:
        url = tpl.format(i=i)
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0 (research corpus build)"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) > 10_000:
                dst.write_bytes(data)
                print(f"[get] {i:>6} {len(data) / 1e6:6.2f} MB  {url}", flush=True)
                return dst
        except Exception as e:                       # noqa: BLE001
            print(f"[miss] {i:>6} {url} -> {type(e).__name__}: {e}", flush=True)
    return None


def body(text: str) -> str:
    """剥掉 Gutenberg 头尾"""
    lo = text.lower()
    a = lo.find("*** start of")
    if a >= 0:
        text = text[text.find("\n", a) + 1:]
    b = text.lower().find("*** end of")
    if b >= 0:
        text = text[:b]
    return text


def clean(path: Path) -> tuple[str, dict]:
    """-> (清洗后的文本，统计)"""
    raw = path.read_bytes()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:                                            # pragma: no cover
        return "", {"raw_bytes": len(raw), "kept_paras": 0, "drop_para": 0,
                    "nonascii_ratio": 1.0}
    txt = body(txt).replace("\r\n", "\n").replace("\r", "\n")
    paras, kept, drop = [], 0, 0
    for para in txt.split("\n\n"):
        p = para.strip("\n")
        if not p.strip():
            continue
        n = len(p)
        n_non = sum(1 for ch in p if ord(ch) > 126 or (ord(ch) < 32 and ch != "\n"))
        if n_non / max(n, 1) > 0.01:                 # 非 ASCII 占比过高的段落整段丢
            drop += 1
            continue
        q = "".join(ch for ch in p if (32 <= ord(ch) <= 126) or ch == "\n")
        q = "\n".join(line.rstrip() for line in q.split("\n")).strip("\n")
        if len(q) < 80:                              # 太短（标题/页码/目录）丢掉
            drop += 1
            continue
        paras.append(q)
        kept += 1
    n_chars = sum(len(p) + 1 for p in paras)
    return paras, {"raw_bytes": len(raw), "kept_paras": kept, "drop_para": drop,
                   "clean_chars": n_chars, "nonascii_ratio": 0.0}


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as ex:
        paths = list(ex.map(lambda b: fetch(b[0]), BOOKS))
    docs, sources = [], []
    for (bid, title), p in zip(BOOKS, paths):
        if p is None:
            sources.append({"id": bid, "title": title, "status": "download_failed"})
            continue
        paras, st = clean(p)
        if not paras:
            sources.append({"id": bid, "title": title, "status": "empty_after_clean"})
            continue
        docs.extend(p.encode("ascii") + bytes([EOS]) for p in paras)
        sources.append({"id": bid, "title": title,
                        "url": f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt",
                        **{k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in st.items()},
                        "doc_bytes": st["clean_chars"] + st["kept_paras"]})
    blob = b"".join(docs)
    OUT.write_bytes(blob)
    tot_raw = sum(s.get("raw_bytes", 0) for s in sources)
    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "Project Gutenberg plain text (pgNNNN.txt)",
        "n_books_ok": len(sources),
        "n_docs": len(docs),
        "n_books_total": len(BOOKS),
        "raw_bytes_total": tot_raw,
        "corpus_bytes": len(blob),
        "eos_count": blob.count(bytes([EOS])),
        "bytes_after_eos_removal": len(blob) - blob.count(bytes([EOS])),
        "nonascii_bytes": sum(1 for b in blob if b > 127),
        "alphabet": len(set(blob)),
        "rule": "去 Gutenberg 头尾；\\r\\n->\\n；只保留 0x20-0x7E 与 \\n；"
                "段落原始非 ASCII 占比>1% 或清洗后<80 字符丢弃；空行分段；"
                "每个段落作为一篇文档，末尾插 0x02",
        "seconds": round(time.perf_counter() - t0, 1),
        "books": sources,
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[corpus] {len(blob):,} B  ({len(blob)/1e6:.2f} MB)  "
          f"EOS={meta['eos_count']}  books={len(docs)}  "
          f"raw={tot_raw/1e6:.2f} MB  {meta['seconds']}s", flush=True)
    print(f"[corpus] -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
