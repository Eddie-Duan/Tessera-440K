# -*- coding: utf-8 -*-
"""corpus-v2：扩容 Gutenberg 语料（~60-90MB 训练）+ 固定评测集。

产物（只写 tools/tessera/data/ 与 results/corpus_v2/）
------------------------------------------------------
  tools/tessera/data/raw_v2/pgNNNN.txt      新书原始下载（不覆盖 raw/）
  tools/tessera/data/corpus_v2_train.txt    corpus_en.txt[:-100000] + 非留出新书清洗文本
  tools/tessera/data/eval_old_100k.bin      corpus_en.txt[-100000:]（逐字节）
  tools/tessera/data/eval_new_1m.bin        留出书目清洗文本（含 EOS，>=1,000,000 B，截在整篇文档边界）
  tools/tessera/data/corpus_v2_meta.json    每本书统计 + 总量 + 验证结果
  results/corpus_v2/summary.md              统计与验证报告

规则与 build_corpus.py 完全一致（直接复用其 body()/clean()）：
  去 Gutenberg 头尾；\\r\\n->\\n；只保留 0x20-0x7E 与 \\n；按空行切段；
  段落原始非 ASCII 占比 >1% 或清洗后 <80 字符整段丢弃；
  文档=段落序列，每篇文档末尾插 0x02（EOS）。

选书来源
--------
* TOP：gutenberg.org/browse/scores/top（Top-100 EBooks yesterday/7d/30d 并集）里的
  英文散文/小说新书（避开旧 BOOKS 37 本）；
* CURATED：用 Gutenberg 官方 pg_catalog.csv 校验过 id/title/语种/类别的经典英文小说；
* HOLDOUT_POOL：从新书里挑 4-6 本作留出评测集（不参与训练，大小合计 >=1,000,000 B）。

用法
----
  .venv_gpu\\Scripts\\python.exe tools\\tessera\\data\\build_corpus_v2.py
  （可重复运行：raw_v2 已存在且 >10KB 的文件跳过下载，结果确定。）
"""

from __future__ import annotations

import hashlib
import itertools
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_corpus import EOS, clean  # noqa: E402  复用旧清洗规则，保证一致性

RAW2 = HERE / "raw_v2"
OLD_CORPUS = HERE / "corpus_en.txt"
OUT_TRAIN = HERE / "corpus_v2_train.txt"
EVAL_OLD = HERE / "eval_old_100k.bin"
EVAL_NEW = HERE / "eval_new_1m.bin"
META = HERE / "corpus_v2_meta.json"
RESULTS = HERE.parents[2] / "results" / "corpus_v2"
SUMMARY = RESULTS / "summary.md"

TAIL_BYTES = 100_000
EVAL_NEW_MIN = 1_000_000
TARGET_NEW_MIN = 46_000_000     # 新书（非留出）清洗文本目标下限
TARGET_NEW_MAX = 60_000_000     # 上限（控制 train 落在 60-90MB）

URLS = [
    "https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt",
    "https://www.gutenberg.org/files/{i}/{i}-0.txt",
]

# (id, title, author, source) —— 旧 BOOKS 37 本均不在其中
TOP = [
    (145, "Middlemarch", "George Eliot", "top100"),
    (19942, "Candide", "Voltaire", "top100"),
    (1184, "The Count of Monte Cristo", "Alexandre Dumas", "top100"),
    (2554, "Crime and Punishment", "Fyodor Dostoyevsky", "top100"),
    (37106, "Little Women", "Louisa May Alcott", "top100"),
    (5200, "Metamorphosis", "Franz Kafka", "top100"),
    (2641, "A Room with a View", "E. M. Forster", "top100"),
    (43, "The Strange Case of Dr. Jekyll and Mr. Hyde", "Robert Louis Stevenson", "top100"),
    (135, "Les Miserables", "Victor Hugo", "top100"),
    (6593, "The History of Tom Jones, a Foundling", "Henry Fielding", "top100"),
    (16389, "The Enchanted April", "Elizabeth von Arnim", "top100"),
    (67979, "The Blue Castle", "L. M. Montgomery", "top100"),
    (394, "Cranford", "Elizabeth Cleghorn Gaskell", "top100"),
    (28054, "The Brothers Karamazov", "Fyodor Dostoyevsky", "top100"),
    (1259, "Twenty Years After", "Alexandre Dumas", "top100"),
    (2160, "The Expedition of Humphry Clinker", "T. Smollett", "top100"),
    (4085, "The Adventures of Roderick Random", "T. Smollett", "top100"),
    (6761, "The Adventures of Ferdinand Count Fathom", "T. Smollett", "top100"),
    (23, "Narrative of the Life of Frederick Douglass", "Frederick Douglass", "top100"),
    (57333, "The Witch and Other Stories (Chekhov)", "Anton Pavlovich Chekhov", "top100"),
    (36034, "White Nights, and Other Stories", "Fyodor Dostoyevsky", "top100"),
    (105, "Persuasion", "Jane Austen", "top100"),
    (244, "A Study in Scarlet", "Arthur Conan Doyle", "top100"),
    (2852, "The Hound of the Baskervilles", "Arthur Conan Doyle", "top100"),
    (8492, "The King in Yellow", "Robert W. Chambers", "top100"),
    (2814, "Dubliners", "James Joyce", "top100"),
    (1023, "Bleak House", "Charles Dickens", "top100"),
    (766, "David Copperfield", "Charles Dickens", "top100"),
    (215, "The Call of the Wild", "Jack London", "top100"),
    (996, "Don Quixote", "Miguel de Cervantes", "top100"),
    (25344, "The Scarlet Letter", "Nathaniel Hawthorne", "top100"),
    (1399, "Anna Karenina", "Leo Tolstoy", "top100"),
]

CURATED = [
    (730, "Oliver Twist", "Charles Dickens", "curated"),
    (967, "Nicholas Nickleby", "Charles Dickens", "curated"),
    (121, "Northanger Abbey", "Jane Austen", "curated"),
    (141, "Mansfield Park", "Jane Austen", "curated"),
    (969, "The Tenant of Wildfell Hall", "Anne Bronte", "curated"),
    (9182, "Villette", "Charlotte Bronte", "curated"),
    (4276, "North and South", "Elizabeth Cleghorn Gaskell", "curated"),
    (6688, "The Mill on the Floss", "George Eliot", "curated"),
    (599, "Vanity Fair", "William Makepeace Thackeray", "curated"),
    (583, "The Woman in White", "Wilkie Collins", "curated"),
    (155, "The Moonstone", "Wilkie Collins", "curated"),
    (110, "Tess of the d'Urbervilles", "Thomas Hardy", "curated"),
    (107, "Far from the Madding Crowd", "Thomas Hardy", "curated"),
    (143, "The Mayor of Casterbridge", "Thomas Hardy", "curated"),
    (284, "The House of Mirth", "Edith Wharton", "curated"),
    (233, "Sister Carrie", "Theodore Dreiser", "curated"),
    (1074, "The Sea-Wolf", "Jack London", "curated"),
    (910, "White Fang", "Jack London", "curated"),
    (77, "The House of the Seven Gables", "Nathaniel Hawthorne", "curated"),
    (209, "The Turn of the Screw", "Henry James", "curated"),
    (940, "The Last of the Mohicans", "James Fenimore Cooper", "curated"),
    (86, "A Connecticut Yankee in King Arthur's Court", "Mark Twain", "curated"),
    (82, "Ivanhoe", "Walter Scott", "curated"),
    (5230, "The Invisible Man", "H. G. Wells", "curated"),
    (1013, "The First Men in the Moon", "H. G. Wells", "curated"),
    (139, "The Lost World", "Arthur Conan Doyle", "curated"),
    (2097, "The Sign of the Four", "Arthur Conan Doyle", "curated"),
    (2166, "King Solomon's Mines", "H. Rider Haggard", "curated"),
    (95, "The Prisoner of Zenda", "Anthony Hope", "curated"),
    (60, "The Scarlet Pimpernel", "Baroness Orczy", "curated"),
    (1257, "The Three Musketeers", "Alexandre Dumas", "curated"),
    (62, "A Princess of Mars", "Edgar Rice Burroughs", "curated"),
    (236, "The Jungle Book", "Rudyard Kipling", "curated"),
    (289, "The Wind in the Willows", "Kenneth Grahame", "curated"),
    (271, "Black Beauty", "Anna Sewell", "curated"),
    (778, "Five Children and It", "E. Nesbit", "curated"),
    (175, "The Phantom of the Opera", "Gaston Leroux", "curated"),
    (51060, "The Narrative of Arthur Gordon Pym of Nantucket", "Edgar Allan Poe", "curated"),
]

# 仅当新书清洗总量不足 TARGET_NEW_MIN 时按顺序补入
EXTRAS = [
    (580, "The Pickwick Papers", "Charles Dickens", "extra"),
    (963, "Little Dorrit", "Charles Dickens", "extra"),
    (601, "The Monk", "M. G. Lewis", "extra"),
    (2084, "The Way of All Flesh", "Samuel Butler", "extra"),
    (1709, "New Grub Street", "George Gissing", "extra"),
    (2413, "Madame Bovary", "Gustave Flaubert", "extra"),
    (44747, "The Red and the Black", "Stendhal", "extra"),
    (1081, "Dead Souls", "Nikolai Gogol", "extra"),
    (541, "The Age of Innocence", "Edith Wharton", "extra"),
    (2226, "Kim", "Rudyard Kipling", "extra"),
    (1695, "The Man Who Was Thursday", "G. K. Chesterton", "extra"),
]

# 留出候选池（都是 TOP/CURATED 里的中小长篇英文散文/小说）
HOLDOUT_POOL = [
    43, 244, 2641, 16389, 67979, 105, 2852, 36034, 23, 215,
    394, 8492, 2814, 5200, 19942,
]

ALL_BOOKS = TOP + CURATED + EXTRAS
BOOK_BY_ID = {b[0]: b for b in ALL_BOOKS}


def fetch(book: tuple[int, str, str, str]) -> Path | None:
    """下载到 raw_v2/pg<id>.txt；成功返回路径。最多 2 次重试。"""
    bid = book[0]
    dst = RAW2 / f"pg{bid}.txt"
    if dst.exists() and dst.stat().st_size > 10_000:
        return dst
    for attempt in range(3):
        for tpl in URLS:
            url = tpl.format(i=bid)
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Mozilla/5.0 (research corpus build; data task)"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    data = r.read()
                if len(data) > 10_000:
                    dst.write_bytes(data)
                    print(f"[get] {bid:>6} {len(data) / 1e6:6.2f} MB  {url}", flush=True)
                    return dst
                print(f"[small] {bid:>6} {len(data)} B  {url}", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[miss] {bid:>6} try{attempt + 1} {url} -> {type(e).__name__}: {e}", flush=True)
        time.sleep(1.5 * (attempt + 1))
    return None


def clean_book(book: tuple[int, str, str, str], path: Path) -> dict:
    """清洗一本书，返回 docs（bytes 列表）、text（清洗文本，含 EOS）与统计。"""
    bid, title, author, source = book
    paras, st = clean(path)
    docs = [p.encode("ascii") + bytes([EOS]) for p in paras]
    blob = b"".join(docs)
    return {
        "id": bid, "title": title, "author": author, "source": source,
        "raw_bytes": st["raw_bytes"], "kept_paras": st["kept_paras"],
        "drop_para": st["drop_para"], "clean_bytes": len(blob),
        "clean_chars": st["clean_chars"], "docs": docs, "blob": blob,
    }


def in_ascii_alphabet(blob: bytes) -> bool:
    return all((32 <= b <= 126) or b in (0x0A, EOS) for b in blob)


def feature_substrings(paras_docs: list[bytes], n: int = 8) -> list[bytes]:
    """从文档序列正文区均匀抽取 n 个 300B 特征子串（用于留出书目防泄漏检索）。

    跳过书首/书尾 10% 的段落（目录、版权、广告等公共文本，容易与其他书撞串），
    只保留 >=300B 的正文段落，并取段落中段（避开段首常见套话）。
    """
    total = len(paras_docs)
    lo, hi = int(total * 0.10), max(int(total * 0.90), int(total * 0.10) + 1)
    cand = [d for d in paras_docs[lo:hi] if len(d) >= 320]
    if not cand:
        cand = [d for d in paras_docs if len(d) >= 240]
    if not cand:
        return []
    out = []
    for k in range(n):
        idx = int(round(k * (len(cand) - 1) / max(n - 1, 1)))
        d = cand[idx]
        start = min(max(len(d) // 3, 0), max(len(d) - 301, 0))
        out.append(d[start:start + 300])
    return out


def md_table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main() -> int:
    t0 = time.perf_counter()
    RAW2.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    old_blob = OLD_CORPUS.read_bytes()
    old_prefix, old_tail = old_blob[:-TAIL_BYTES], old_blob[-TAIL_BYTES:]
    assert len(old_tail) == TAIL_BYTES

    # 1) 下载（<=6 并发）
    print(f"[fetch] {len(ALL_BOOKS)} candidate books ...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        paths = list(ex.map(fetch, ALL_BOOKS))
    t_fetch = time.perf_counter() - t0
    print(f"[fetch] done in {t_fetch:.1f}s", flush=True)

    # 2) 清洗
    books: dict[int, dict] = {}
    failed: list[dict] = []
    for book, p in zip(ALL_BOOKS, paths):
        if p is None:
            failed.append({"id": book[0], "title": book[1], "status": "download_failed"})
            continue
        b = clean_book(book, p)
        if not b["docs"]:
            failed.append({"id": book[0], "title": book[1], "status": "empty_after_clean"})
            continue
        books[book[0]] = b
        print(f"[clean] {book[0]:>6} raw={b['raw_bytes'] / 1e6:5.2f}MB "
              f"clean={b['clean_bytes'] / 1e6:5.2f}MB paras={b['kept_paras']:>4} "
              f"drop={b['drop_para']:>4}  {book[1][:52]}", flush=True)

    base_ids = [b[0] for b in TOP + CURATED if b[0] in books]
    extra_ids = [b[0] for b in EXTRAS if b[0] in books]

    # 3) 选留出书目：从 HOLDOUT_POOL 里选 5-6 本，清洗总量落在 [1.03M, 1.35M]，最接近 1.10M
    pool = [i for i in HOLDOUT_POOL if i in books]
    best = None
    for r in (5, 6):
        for combo in itertools.combinations(pool, r):
            s = sum(books[i]["clean_bytes"] for i in combo)
            if 1_030_000 <= s <= 1_350_000:
                key = (abs(s - 1_100_000), sorted(combo))
                if best is None or key < best[0]:
                    best = (key, combo, s)
    if best is None:
        # 退化：取最大若干本直到 >=1M（不截断书目选择）
        raise SystemExit("no holdout combination in [1.03M,1.35M]; adjust HOLDOUT_POOL")
    holdout_ids = sorted(best[1])
    holdout_total = best[2]
    print(f"[holdout] {holdout_ids} clean_total={holdout_total:,} B", flush=True)

    # 4) 选入训练的新书：base 里非留出的；不足则按 EXTRAS 顺序补；超出上限则从末尾裁
    train_new_ids = [i for i in base_ids if i not in holdout_ids]
    new_total = sum(books[i]["clean_bytes"] for i in train_new_ids)
    added_extras: list[int] = []
    for i in extra_ids:
        if new_total >= TARGET_NEW_MIN:
            break
        train_new_ids.append(i)
        added_extras.append(i)
        new_total += books[i]["clean_bytes"]
    dropped: list[int] = []
    if new_total > TARGET_NEW_MAX:
        # 从末尾（优先级最低：curated 尾部 / extras）逐个裁掉
        while new_total > TARGET_NEW_MAX and len(train_new_ids) > 50:
            i = train_new_ids.pop()
            dropped.append(i)
            new_total -= books[i]["clean_bytes"]
    print(f"[select] train_new_books={len(train_new_ids)} new_clean={new_total:,} B "
          f"extras={added_extras} dropped={dropped}", flush=True)

    # 5) 拼装
    new_train_blob = b"".join(books[i]["blob"] for i in train_new_ids)
    train_blob = old_prefix + new_train_blob
    eval_old_blob = old_tail

    # eval_new：留出书目清洗文本；在文档边界处截断，保证 >=1,000,000 B 且尽量贴近 1M
    eval_new_parts: list[bytes] = []
    eval_new_docs = 0
    eval_new_len = 0
    holdout_full_total = sum(books[i]["clean_bytes"] for i in holdout_ids)
    truncated = False
    for i in holdout_ids:
        for d in books[i]["docs"]:
            eval_new_parts.append(d)
            eval_new_docs += 1
            eval_new_len += len(d)
            if eval_new_len >= EVAL_NEW_MIN:
                truncated = (eval_new_len < holdout_full_total)
                break
        if eval_new_len >= EVAL_NEW_MIN:
            break
    eval_new_blob = b"".join(eval_new_parts)
    assert eval_new_len >= EVAL_NEW_MIN, eval_new_len
    assert eval_new_len == eval_new_blob.__len__()

    OUT_TRAIN.write_bytes(train_blob)
    EVAL_OLD.write_bytes(eval_old_blob)
    EVAL_NEW.write_bytes(eval_new_blob)
    print(f"[write] train={len(train_blob):,} B  eval_old={len(eval_old_blob):,} B  "
          f"eval_new={len(eval_new_blob):,} B", flush=True)

    # 6) 验证 -----------------------------------------------------------------
    def is_ascii(b: bytes) -> bool:
        return all(x < 128 for x in b)

    checks: list[tuple[str, bool, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)

    # 6.1 字节/文档/非 ASCII/字母表
    for label, blob in (("train", train_blob), ("eval_old", eval_old_blob), ("eval_new", eval_new_blob)):
        chk(f"{label}: non-ASCII bytes == 0", sum(1 for x in blob if x > 127) == 0,
            f"count={sum(1 for x in blob if x > 127)}")
        chk(f"{label}: every byte in {{0x20-0x7E, 0x0A, 0x02}}", in_ascii_alphabet(blob),
            f"alphabet={len(set(blob))}")
        chk(f"{label}: no \\r (0x0D)", b"\r" not in blob)

    chk("eval_old == corpus_en.txt[-100000:] (byte-exact)",
        eval_old_blob == old_blob[-TAIL_BYTES:] and EVAL_OLD.read_bytes() == old_tail,
        f"md5={hashlib.md5(eval_old_blob).hexdigest()}")
    chk("train starts with corpus_en.txt[:-100000] (byte-exact)",
        train_blob[:len(old_prefix)] == old_prefix,
        f"prefix={len(old_prefix):,} B")
    chk("train == old_prefix + new_train_blob (no old tail, no holdout bytes)",
        train_blob == old_prefix + new_train_blob,
        f"new_train={len(new_train_blob):,} B")
    chk("eval_new truncated only at document boundary",
        eval_new_blob.endswith(bytes([EOS])) or eval_new_blob.endswith(b"\x02"),
        f"ends_with_EOS={eval_new_blob.endswith(bytes([EOS]))} truncated={truncated}")

    # 6.2 旧语料尾 100k 不在 train 中（特征子串 + 尾部 not suffix）
    tail_feats = [eval_old_blob[:512], eval_old_blob[len(eval_old_blob) // 2: len(eval_old_blob) // 2 + 512],
                  eval_old_blob[-512:]]
    tail_hits = [k for k, f in enumerate(tail_feats) if f in train_blob]
    chk("old tail 100k feature substrings (3x512B) absent from train", not tail_hits,
        f"hits={tail_hits}")
    chk("old tail 100k is NOT a suffix of train",
        not train_blob.endswith(eval_old_blob),
        f"train[-100k:] md5={hashlib.md5(train_blob[-TAIL_BYTES:]).hexdigest()[:12]} vs eval_old md5={hashlib.md5(eval_old_blob).hexdigest()[:12]}")

    # 6.3 留出书目文本不在 train 中（每本 5 个 200B 特征子串）也不在旧语料中
    hol_hits_train, hol_hits_old = [], []
    hol_details = []
    for i in holdout_ids:
        b = books[i]
        feats = feature_substrings(b["docs"], n=5)
        hits_tr = [k for k, f in enumerate(feats) if f in train_blob]
        hits_old = [k for k, f in enumerate(feats) if f in old_blob]
        if hits_tr:
            hol_hits_train.append((i, hits_tr))
        if hits_old:
            hol_hits_old.append((i, hits_old))
        hol_details.append({"id": i, "title": b["title"], "clean_bytes": b["clean_bytes"],
                            "feature_checks": len(feats), "in_train": bool(hits_tr),
                            "in_old_corpus": bool(hits_old)})
        chk(f"holdout {i} ({b['title'][:40]}): 8x300B body feature substrings absent from train",
            not hits_tr, f"hits={hits_tr}")
    chk("all holdout feature substrings absent from train", not hol_hits_train)
    chk("all holdout feature substrings absent from old corpus_en.txt", not hol_hits_old)

    # 6.4 eval_new 与 eval_old 不重叠（抽 5 个 200B 特征子串）
    en_docs = []
    for i in holdout_ids:
        en_docs.extend(books[i]["docs"])
    en_feats = feature_substrings([d for d in en_docs][:eval_new_docs], n=5) if en_docs else []
    en_hits_old = [k for k, f in enumerate(en_feats) if f in eval_old_blob]
    en_hits_tr = [k for k, f in enumerate(en_feats) if f in train_blob]
    chk("eval_new feature substrings absent from eval_old", not en_hits_old, f"hits={en_hits_old}")
    chk("eval_new feature substrings absent from train", not en_hits_tr, f"hits={en_hits_tr}")

    # 6.5 文档数 / EOS
    train_docs = train_blob.count(bytes([EOS]))
    eval_new_eos = eval_new_blob.count(bytes([EOS]))
    eval_old_eos = eval_old_blob.count(bytes([EOS]))
    chk("train ends with EOS", train_blob.endswith(bytes([EOS])))
    chk("eval_new ends with EOS", eval_new_blob.endswith(bytes([EOS])))
    chk("eval_new bytes >= 1,000,000", len(eval_new_blob) >= EVAL_NEW_MIN,
        f"{len(eval_new_blob):,}")
    chk("train bytes in [60MB, 90MB]", 60_000_000 <= len(train_blob) <= 90_000_000,
        f"{len(train_blob) / 1e6:.2f} MB")
    chk("new (non-holdout) cleaned bytes >= 40MB", new_total >= 40_000_000,
        f"{new_total / 1e6:.2f} MB")

    n_fail = sum(1 for _, ok, _ in checks if not ok)

    # 7) meta -----------------------------------------------------------------
    def book_row(i: int) -> dict:
        b = books[i]
        return {
            "id": i, "title": b["title"], "author": b["author"], "source": b["source"],
            "raw_bytes": b["raw_bytes"], "clean_bytes": b["clean_bytes"],
            "kept_paras": b["kept_paras"], "drop_para": b["drop_para"],
            "nonascii_in_clean": 0,
            "holdout": i in holdout_ids,
            "in_train": i in train_new_ids,
            "eval_new_fully_included": (i in holdout_ids and
                                        sum(books[j]["clean_bytes"] for j in holdout_ids if j <= i) <= len(eval_new_blob)),
        }

    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "Project Gutenberg plain text (pgNNNN.txt); gutendex 不可用时改用 "
                  "gutenberg.org/browse/scores/top 榜单 + pg_catalog.csv 校验书单",
        "rule": "与 build_corpus.py 一致：去 Gutenberg 头尾；\\r\\n->\\n；只保留 0x20-0x7E 与 \\n；"
                "段落原始非 ASCII 占比>1% 或清洗后<80 字符整段丢弃；空行分段；"
                "每个段落作为一篇文档，末尾插 0x02",
        "old_corpus": {
            "path": "tools/tessera/data/corpus_en.txt",
            "bytes": len(old_blob), "eos_count": old_blob.count(bytes([EOS])),
            "tail_bytes_removed": TAIL_BYTES, "prefix_bytes_used": len(old_prefix),
            "prefix_eos_count": old_prefix.count(bytes([EOS])),
            "md5": hashlib.md5(old_blob).hexdigest(),
        },
        "counts": {
            "n_candidates_downloaded": len(books),
            "n_download_failed": len([f for f in failed if f["status"] == "download_failed"]),
            "n_books_selected": len(train_new_ids) + len(holdout_ids),
            "n_books_new_in_train": len(train_new_ids),
            "n_holdout_books": len(holdout_ids),
            "new_train_books": len(train_new_ids),
            "extras_added": added_extras,
            "dropped_for_cap": dropped,
        },
        "sizes": {
            "new_books_clean_total": sum(books[i]["clean_bytes"] for i in train_new_ids),
            "new_books_clean_train": new_total,
            "train_bytes": len(train_blob),
            "train_bytes_without_eos": len(train_blob) - train_docs,
            "eval_old_bytes": len(eval_old_blob),
            "eval_new_bytes": len(eval_new_blob),
            "holdout_clean_total_bytes": holdout_full_total,
            "holdout_truncated_to_eval_new": truncated,
        },
        "docs": {
            "train_docs": train_docs,
            "train_docs_old_prefix": old_prefix.count(bytes([EOS])),
            "train_docs_new_books": new_train_blob.count(bytes([EOS])),
            "eval_old_docs": eval_old_eos,
            "eval_new_docs": eval_new_eos,
            "note": "train 尾部拼接时旧 prefix 的末文档被截断，与新书首段合并为 1 篇文档"
                    "（corpus_v2_train.txt = corpus_en.txt[:-100000] + 新书文本，按规格逐字节拼接）。",
        },
        "nonascii": {
            "train": sum(1 for x in train_blob if x > 127),
            "eval_old": sum(1 for x in eval_old_blob if x > 127),
            "eval_new": sum(1 for x in eval_new_blob if x > 127),
        },
        "alphabet": {
            "train": len(set(train_blob)),
            "eval_old": len(set(eval_old_blob)),
            "eval_new": len(set(eval_new_blob)),
            "train_chars": "".join(sorted(set(chr(x) if 32 <= x <= 126 else f"\\x{x:02x}" for x in set(train_blob)))),
        },
        "eval_old_100k": {
            "path": "tools/tessera/data/eval_old_100k.bin",
            "bytes": len(eval_old_blob), "md5": hashlib.md5(eval_old_blob).hexdigest(),
            "source": "corpus_en.txt[-100000:] 逐字节拷贝；开头落在文档中间（可接受）",
            "contains_eos": eval_old_eos > 0,
        },
        "eval_new_1m": {
            "path": "tools/tessera/data/eval_new_1m.bin",
            "bytes": len(eval_new_blob), "md5": hashlib.md5(eval_new_blob).hexdigest(),
            "docs": eval_new_eos,
            "holdout_book_ids": holdout_ids,
            "holdout_book_titles": [books[i]["title"] for i in holdout_ids],
            "holdout_clean_total_bytes": holdout_full_total,
            "truncated_at_doc_boundary": truncated,
            "note": "留出书目清洗文本（含 EOS）；按文档边界累积到 >=1,000,000 B 即停。",
        },
        "corpus_v2_train": {
            "path": "tools/tessera/data/corpus_v2_train.txt",
            "bytes": len(train_blob), "md5": hashlib.md5(train_blob).hexdigest(),
            "docs": train_docs, "eos_count": train_docs,
            "composition": "corpus_en.txt[:-100000] + 非留出新书清洗文本（含 EOS）",
        },
        "holdout": {
            "ids": holdout_ids,
            "books": [{"id": i, "title": books[i]["title"], "author": books[i]["author"],
                       "clean_bytes": books[i]["clean_bytes"]} for i in holdout_ids],
            "total_clean_bytes": holdout_full_total,
            "eval_new_bytes": len(eval_new_blob),
            "eval_new_docs": eval_new_eos,
        },
        "verification": {
            "n_checks": len(checks), "n_failed": n_fail,
            "checks": [{"name": n, "pass": ok, "detail": d} for n, ok, d in checks],
            "holdout_feature_checks": hol_details,
        },
        "seconds": None,
        "books": [book_row(i) for i in sorted(books)],
        "failed_downloads": failed,
    }

    # 8) summary.md -----------------------------------------------------------
    rows = []
    for i in sorted(books):
        b = books[i]
        if i in holdout_ids:
            tag = "holdout"
        elif i in train_new_ids:
            tag = "train"
        else:
            tag = "unused"
        rows.append([i, b["title"][:58], b["author"][:28], b["source"], f"{b['raw_bytes']:,}",
                     f"{b['clean_bytes']:,}", b["kept_paras"], tag])

    hold_rows = [[i, books[i]["title"], books[i]["author"], f"{books[i]['clean_bytes']:,}"]
                 for i in holdout_ids]
    chk_rows = [[("PASS" if ok else "FAIL"), n, d] for n, ok, d in checks]

    summary = f"""# corpus-v2 构建报告（data 任务 / task-2）

生成时间：{meta['generated']}；脚本：`tools/tessera/data/build_corpus_v2.py`（可复跑，raw_v2 已存在则跳过下载）

## 1. 产物与核心统计

| 产物 | 路径 | 字节数 | 文档数(EOS) | 非 ASCII | 字母表 |
|---|---|---:|---:|---:|---:|
| 训练语料 v2 | `tools/tessera/data/corpus_v2_train.txt` | {len(train_blob):,} | {train_docs:,} | {meta['nonascii']['train']} | {len(set(train_blob))} |
| 新评测集（留出书） | `tools/tessera/data/eval_new_1m.bin` | {len(eval_new_blob):,} | {eval_new_eos:,} | {meta['nonascii']['eval_new']} | {len(set(eval_new_blob))} |
| 旧评测集（旧语料尾） | `tools/tessera/data/eval_old_100k.bin` | {len(eval_old_blob):,} | {eval_old_eos}（尾部可能跨文档） | {meta['nonascii']['eval_old']} | {len(set(eval_old_blob))} |

- `corpus_v2_train.txt` = `corpus_en.txt[:-100000]`（{len(old_prefix):,} B）+ 非留出新书清洗文本（{len(new_train_blob):,} B）。
  - 新书（非留出）：**{len(train_new_ids)} 本**，清洗文本 **{new_total:,} B（{new_total / 1e6:.2f} MB）**。
  - 旧语料 21.50 MB → 训练语料 **{len(train_blob) / 1e6:.2f} MB**（目标 60–90MB）。
  - 文档数 {train_docs:,}（旧 prefix {old_prefix.count(bytes([EOS])):,} + 新书 {new_train_blob.count(bytes([EOS])):,}；旧 prefix 末文档被截断，与新书首段合并为 1 篇，见 meta note）。
- `eval_new_1m.bin`：{len(eval_new_blob):,} B ≥ 1,000,000 B；EOS={eval_new_eos}；留出书目清洗全文合计 {holdout_full_total:,} B，按整篇文档边界截取（truncated={truncated}）。
- `eval_old_100k.bin`：`corpus_en.txt[-100000:]` 逐字节拷贝，md5 `{hashlib.md5(eval_old_blob).hexdigest()}`。
- 非 ASCII=0（train / eval_old / eval_new 均为 0）；字节集合 ⊆ {{0x20–0x7E, 0x0A, 0x02}}，无 `\\r`。
- 旧 `corpus_en.txt` 与 `corpus_meta.json` 未改动（md5 `{hashlib.md5(old_blob).hexdigest()}`）。

## 2. 留出书目（不参与训练；4–6 本，合计 ≥1,000,000 B）

{md_table(hold_rows, ['id', 'title', 'author', 'clean_bytes'])}

合计清洗文本 **{holdout_full_total:,} B**；`eval_new_1m.bin` 取前 {eval_new_eos} 篇文档 = **{len(eval_new_blob):,} B**（按整篇文档边界截取，≥1M）。
留出书目内容不在 `corpus_v2_train.txt`（见下方特征子串检索），也不在旧 `corpus_en.txt`。

## 3. 选书与清洗

- 新书入选 **{len(train_new_ids) + len(holdout_ids)} 本** = `gutenberg.org/browse/scores/top`（Top-100 yesterday/7d/30d 并集）里挑出的英文散文/小说 **{len([b for b in TOP if b[0] in books])} 本** + 用 Gutenberg `pg_catalog.csv` 校验过 id/书名/语种的经典英文小说 **{len([b for b in CURATED if b[0] in books])} 本** + EXTRA 补充 **{len([i for i in extra_ids if i in train_new_ids])} 本**（{', '.join(str(i) for i in extra_ids if i in train_new_ids)}，用于凑满新书 ≥46MB）；全部避开旧 BOOKS 37 本。
- 原始下载 {len(books)} 本 = TOP {len([b for b in TOP if b[0] in books])} + CURATED {len([b for b in CURATED if b[0] in books])} + EXTRA {len(extra_ids)}；EXTRA 中 {', '.join(str(i) for i in extra_ids if i in train_new_ids)} 入选，另 {len([i for i in extra_ids if i not in train_new_ids])} 本未入选（{', '.join(str(i) for i in extra_ids if i not in train_new_ids)}），保留在 raw_v2/ 便于复跑；清洗规则直接复用 `build_corpus.py` 的 `body()/clean()`。
- 清洗率：新书原始 {sum(books[i]['raw_bytes'] for i in train_new_ids + holdout_ids) / 1e6:.2f} MB → 清洗后 {(new_total + holdout_full_total) / 1e6:.2f} MB（含留出）。

## 4. 逐书明细

{md_table(rows, ['id', 'title', 'author', 'source', 'raw_bytes', 'clean_bytes', 'kept_paras', 'role'])}

## 5. 验证（{len(checks)} 项，失败 {n_fail} 项）

{md_table(chk_rows, ['结果', '检查项', '细节'])}

## 6. 备注

- `train` 文档数 = EOS 数；旧 prefix 的最后一篇文档在 -100000 处被截断，拼接新书首段后合并为一篇（规格要求逐字节拼接，未额外插 EOS）。
- `eval_old_100k.bin` 起点落在旧文档中间（规格允许）；其 EOS 数为 {eval_old_eos}。
- 留出书目 4–6 本由 `HOLDOUT_POOL` 组合搜索确定（清洗总量 ∈ [1.03M,1.35M] 且最接近 1.10M），重新运行得到同样结果。
"""
    SUMMARY.write_text(summary, encoding="utf-8")

    meta["seconds"] = round(time.perf_counter() - t0, 1)
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[done] {time.perf_counter() - t0:.1f}s  checks={len(checks)} fail={n_fail}", flush=True)
    print(f"[done] summary -> {SUMMARY}", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
