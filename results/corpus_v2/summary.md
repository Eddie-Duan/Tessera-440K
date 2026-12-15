# corpus-v2 构建报告（data 任务 / task-2）

生成时间：2026-12-15 17:22:49；脚本：`tools/tessera/data/build_corpus_v2.py`（可复跑，raw_v2 已存在则跳过下载）

## 1. 产物与核心统计

| 产物 | 路径 | 字节数 | 文档数(EOS) | 非 ASCII | 字母表 |
|---|---|---:|---:|---:|---:|
| 训练语料 v2 | `tools/tessera/data/corpus_v2_train.txt` | 67,559,820 | 136,121 | 0 | 90 |
| 新评测集（留出书） | `tools/tessera/data/eval_new_1m.bin` | 1,000,133 | 1,666 | 0 | 84 |
| 旧评测集（旧语料尾） | `tools/tessera/data/eval_old_100k.bin` | 100,000 | 7（尾部可能跨文档） | 0 | 69 |

- `corpus_v2_train.txt` = `corpus_en.txt[:-100000]`（21,401,242 B）+ 非留出新书清洗文本（46,158,578 B）。
  - 新书（非留出）：**66 本**，清洗文本 **46,158,578 B（46.16 MB）**。
  - 旧语料 21.50 MB → 训练语料 **67.56 MB**（目标 60–90MB）。
  - 文档数 136,121（旧 prefix 44,506 + 新书 91,615；旧 prefix 末文档被截断，与新书首段合并为 1 篇，见 meta note）。
- `eval_new_1m.bin`：1,000,133 B ≥ 1,000,000 B；EOS=1666；留出书目清洗全文合计 1,099,957 B，按整篇文档边界截取（truncated=True）。
- `eval_old_100k.bin`：`corpus_en.txt[-100000:]` 逐字节拷贝，md5 `22e644043d1dd8e6e29286e7b19d8d5c`。
- 非 ASCII=0（train / eval_old / eval_new 均为 0）；字节集合 ⊆ {0x20–0x7E, 0x0A, 0x02}，无 `\r`。
- 旧 `corpus_en.txt` 与 `corpus_meta.json` 未改动（md5 `37c8796eb6a5db01c99cb52a3119cc3c`）。

## 2. 留出书目（不参与训练；4–6 本，合计 ≥1,000,000 B）

| id | title | author | clean_bytes |
|---|---|---|---|
| 43 | The Strange Case of Dr. Jekyll and Mr. Hyde | Robert Louis Stevenson | 106,099 |
| 215 | The Call of the Wild | Jack London | 161,915 |
| 394 | Cranford | Elizabeth Cleghorn Gaskell | 311,850 |
| 16389 | The Enchanted April | Elizabeth von Arnim | 326,839 |
| 19942 | Candide | Voltaire | 193,254 |

合计清洗文本 **1,099,957 B**；`eval_new_1m.bin` 取前 1666 篇文档 = **1,000,133 B**（按整篇文档边界截取，≥1M）。
留出书目内容不在 `corpus_v2_train.txt`（见下方特征子串检索），也不在旧 `corpus_en.txt`。

## 3. 选书与清洗

- 新书入选 **71 本** = `gutenberg.org/browse/scores/top`（Top-100 yesterday/7d/30d 并集）里挑出的英文散文/小说 **32 本** + 用 Gutenberg `pg_catalog.csv` 校验过 id/书名/语种的经典英文小说 **38 本** + EXTRA 补充 **1 本**（580，用于凑满新书 ≥46MB）；全部避开旧 BOOKS 37 本。
- 原始下载 81 本 = TOP 32 + CURATED 38 + EXTRA 11；EXTRA 中 580 入选，另 10 本未入选（963, 601, 2084, 1709, 2413, 44747, 1081, 541, 2226, 1695），保留在 raw_v2/ 便于复跑；清洗规则直接复用 `build_corpus.py` 的 `body()/clean()`。
- 清洗率：新书原始 69.25 MB → 清洗后 47.26 MB（含留出）。

## 4. 逐书明细

| id | title | author | source | raw_bytes | clean_bytes | kept_paras | role |
|---|---|---|---|---|---|---|---|
| 23 | Narrative of the Life of Frederick Douglass | Frederick Douglass | top100 | 249,061 | 211,611 | 174 | train |
| 43 | The Strange Case of Dr. Jekyll and Mr. Hyde | Robert Louis Stevenson | top100 | 163,495 | 106,099 | 123 | holdout |
| 60 | The Scarlet Pimpernel | Baroness Orczy | curated | 526,182 | 316,082 | 894 | train |
| 62 | A Princess of Mars | Edgar Rice Burroughs | curated | 399,822 | 338,834 | 856 | train |
| 77 | The House of the Seven Gables | Nathaniel Hawthorne | curated | 649,593 | 493,972 | 491 | train |
| 82 | Ivanhoe | Walter Scott | curated | 1,167,511 | 647,600 | 1036 | train |
| 86 | A Connecticut Yankee in King Arthur's Court | Mark Twain | curated | 681,337 | 565,068 | 923 | train |
| 95 | The Prisoner of Zenda | Anthony Hope | curated | 322,863 | 180,513 | 382 | train |
| 105 | Persuasion | Jane Austen | top100 | 497,555 | 401,016 | 663 | train |
| 107 | Far from the Madding Crowd | Thomas Hardy | curated | 830,444 | 451,981 | 1006 | train |
| 110 | Tess of the d'Urbervilles | Thomas Hardy | curated | 895,508 | 596,205 | 1316 | train |
| 121 | Northanger Abbey | Jane Austen | curated | 468,036 | 343,818 | 418 | train |
| 135 | Les Miserables | Victor Hugo | top100 | 3,369,207 | 2,572,164 | 5751 | train |
| 139 | The Lost World | Arthur Conan Doyle | curated | 451,824 | 405,561 | 822 | train |
| 141 | Mansfield Park | Jane Austen | curated | 929,142 | 752,345 | 1059 | train |
| 143 | The Mayor of Casterbridge | Thomas Hardy | curated | 700,364 | 392,538 | 849 | train |
| 145 | Middlemarch | George Eliot | top100 | 1,865,684 | 1,196,056 | 1810 | train |
| 155 | The Moonstone | Wilkie Collins | curated | 1,135,528 | 726,768 | 1560 | train |
| 175 | The Phantom of the Opera | Gaston Leroux | curated | 504,834 | 430,096 | 1395 | train |
| 209 | The Turn of the Screw | Henry James | curated | 259,197 | 142,019 | 110 | train |
| 215 | The Call of the Wild | Jack London | top100 | 199,757 | 161,915 | 246 | holdout |
| 233 | Sister Carrie | Theodore Dreiser | curated | 942,063 | 587,642 | 1526 | train |
| 236 | The Jungle Book | Rudyard Kipling | curated | 303,640 | 175,951 | 368 | train |
| 244 | A Study in Scarlet | Arthur Conan Doyle | top100 | 268,777 | 157,429 | 257 | train |
| 271 | Black Beauty | Anna Sewell | curated | 333,280 | 244,768 | 510 | train |
| 284 | The House of Mirth | Edith Wharton | curated | 777,957 | 499,621 | 813 | train |
| 289 | The Wind in the Willows | Kenneth Grahame | curated | 358,358 | 189,337 | 365 | train |
| 394 | Cranford | Elizabeth Cleghorn Gaskell | top100 | 421,578 | 311,850 | 376 | holdout |
| 541 | The Age of Innocence | Edith Wharton | extra | 609,882 | 553,229 | 1596 | unused |
| 580 | The Pickwick Papers | Charles Dickens | extra | 1,855,171 | 971,546 | 2082 | train |
| 583 | The Woman in White | Wilkie Collins | curated | 1,419,450 | 982,924 | 1960 | train |
| 599 | Vanity Fair | William Makepeace Thackeray | curated | 1,765,821 | 1,688,489 | 2982 | train |
| 601 | The Monk | M. G. Lewis | extra | 828,870 | 686,663 | 1057 | unused |
| 730 | Oliver Twist | Charles Dickens | curated | 955,858 | 520,379 | 1267 | train |
| 766 | David Copperfield | Charles Dickens | top100 | 2,033,321 | 1,263,063 | 2794 | train |
| 778 | Five Children and It | E. Nesbit | curated | 316,178 | 266,962 | 978 | train |
| 910 | White Fang | Jack London | curated | 428,909 | 356,062 | 683 | train |
| 940 | The Last of the Mohicans | James Fenimore Cooper | curated | 891,495 | 646,346 | 1067 | train |
| 963 | Little Dorrit | Charles Dickens | extra | 1,973,273 | 1,271,292 | 2538 | unused |
| 967 | Nicholas Nickleby | Charles Dickens | curated | 1,951,140 | 1,111,083 | 2292 | train |
| 969 | The Tenant of Wildfell Hall | Anne Bronte | curated | 995,080 | 580,584 | 906 | train |
| 996 | Don Quixote | Miguel de Cervantes | top100 | 2,391,678 | 1,808,296 | 2131 | train |
| 1013 | The First Men in the Moon | H. G. Wells | curated | 414,066 | 288,101 | 538 | train |
| 1023 | Bleak House | Charles Dickens | top100 | 2,044,802 | 1,147,040 | 2398 | train |
| 1074 | The Sea-Wolf | Jack London | curated | 622,270 | 419,957 | 887 | train |
| 1081 | Dead Souls | Nikolai Gogol | extra | 856,911 | 634,372 | 686 | unused |
| 1184 | The Count of Monte Cristo | Alexandre Dumas | top100 | 2,785,469 | 1,346,053 | 3044 | train |
| 1257 | The Three Musketeers | Alexandre Dumas | curated | 1,388,843 | 651,729 | 2107 | train |
| 1259 | Twenty Years After | Alexandre Dumas | top100 | 1,474,886 | 567,705 | 1930 | train |
| 1399 | Anna Karenina | Leo Tolstoy | top100 | 2,067,952 | 1,212,244 | 2516 | train |
| 1695 | The Man Who Was Thursday | G. K. Chesterton | extra | 355,410 | 211,547 | 431 | unused |
| 1709 | New Grub Street | George Gissing | extra | 1,097,058 | 602,529 | 1479 | unused |
| 2084 | The Way of All Flesh | Samuel Butler | extra | 917,657 | 768,227 | 1127 | unused |
| 2097 | The Sign of the Four | Arthur Conan Doyle | curated | 261,152 | 150,803 | 260 | train |
| 2160 | The Expedition of Humphry Clinker | T. Smollett | top100 | 887,418 | 820,835 | 596 | train |
| 2166 | King Solomon's Mines | H. Rider Haggard | curated | 480,174 | 327,186 | 685 | train |
| 2226 | Kim | Rudyard Kipling | extra | 626,851 | 262,901 | 571 | unused |
| 2413 | Madame Bovary | Gustave Flaubert | extra | 694,919 | 508,017 | 1326 | unused |
| 2554 | Crime and Punishment | Fyodor Dostoyevsky | top100 | 1,202,773 | 677,258 | 1074 | train |
| 2641 | A Room with a View | E. M. Forster | top100 | 415,820 | 177,513 | 464 | train |
| 2814 | Dubliners | James Joyce | top100 | 405,706 | 270,837 | 559 | train |
| 2852 | The Hound of the Baskervilles | Arthur Conan Doyle | top100 | 388,057 | 243,464 | 434 | train |
| 4085 | The Adventures of Roderick Random | T. Smollett | top100 | 1,119,312 | 966,581 | 577 | train |
| 4276 | North and South | Elizabeth Cleghorn Gaskell | curated | 1,054,663 | 568,321 | 889 | train |
| 5200 | Metamorphosis | Franz Kafka | top100 | 141,933 | 100,961 | 79 | train |
| 5230 | The Invisible Man | H. G. Wells | curated | 306,387 | 160,935 | 315 | train |
| 6593 | The History of Tom Jones, a Foundling | Henry Fielding | top100 | 2,033,862 | 1,548,836 | 2838 | train |
| 6688 | The Mill on the Floss | George Eliot | curated | 1,212,404 | 690,060 | 998 | train |
| 6761 | The Adventures of Ferdinand Count Fathom | T. Smollett | top100 | 994,515 | 925,149 | 1027 | train |
| 8492 | The King in Yellow | Robert W. Chambers | top100 | 441,224 | 250,007 | 552 | train |
| 9182 | Villette | Charlotte Bronte | curated | 1,153,758 | 781,523 | 1430 | train |
| 16389 | The Enchanted April | Elizabeth von Arnim | top100 | 476,425 | 326,839 | 646 | holdout |
| 19942 | Candide | Voltaire | top100 | 229,720 | 193,254 | 613 | holdout |
| 25344 | The Scarlet Letter | Nathaniel Hawthorne | top100 | 526,324 | 409,001 | 408 | train |
| 28054 | The Brothers Karamazov | Fyodor Dostoyevsky | top100 | 2,039,141 | 1,076,651 | 1499 | train |
| 36034 | White Nights, and Other Stories | Fyodor Dostoyevsky | top100 | 682,213 | 620,238 | 1075 | train |
| 37106 | Little Women | Louisa May Alcott | top100 | 1,113,434 | 998,935 | 3217 | train |
| 44747 | The Red and the Black | Stendhal | extra | 1,124,516 | 1,040,639 | 2969 | unused |
| 51060 | The Narrative of Arthur Gordon Pym of Nantucket | Edgar Allan Poe | curated | 429,545 | 401,712 | 339 | train |
| 57333 | The Witch and Other Stories (Chekhov) | Anton Pavlovich Chekhov | top100 | 5,352,112 | 4,935,238 | 13923 | train |
| 67979 | The Blue Castle | L. M. Montgomery | top100 | 428,204 | 208,976 | 461 | train |

## 5. 验证（29 项，失败 0 项）

| 结果 | 检查项 | 细节 |
|---|---|---|
| PASS | train: non-ASCII bytes == 0 | count=0 |
| PASS | train: every byte in {0x20-0x7E, 0x0A, 0x02} | alphabet=90 |
| PASS | train: no \r (0x0D) |  |
| PASS | eval_old: non-ASCII bytes == 0 | count=0 |
| PASS | eval_old: every byte in {0x20-0x7E, 0x0A, 0x02} | alphabet=69 |
| PASS | eval_old: no \r (0x0D) |  |
| PASS | eval_new: non-ASCII bytes == 0 | count=0 |
| PASS | eval_new: every byte in {0x20-0x7E, 0x0A, 0x02} | alphabet=84 |
| PASS | eval_new: no \r (0x0D) |  |
| PASS | eval_old == corpus_en.txt[-100000:] (byte-exact) | md5=22e644043d1dd8e6e29286e7b19d8d5c |
| PASS | train starts with corpus_en.txt[:-100000] (byte-exact) | prefix=21,401,242 B |
| PASS | train == old_prefix + new_train_blob (no old tail, no holdout bytes) | new_train=46,158,578 B |
| PASS | eval_new truncated only at document boundary | ends_with_EOS=True truncated=True |
| PASS | old tail 100k feature substrings (3x512B) absent from train | hits=[] |
| PASS | old tail 100k is NOT a suffix of train | train[-100k:] md5=265cb845f95f vs eval_old md5=22e644043d1d |
| PASS | holdout 43 (The Strange Case of Dr. Jekyll and Mr. H): 8x300B body feature substrings absent from train | hits=[] |
| PASS | holdout 215 (The Call of the Wild): 8x300B body feature substrings absent from train | hits=[] |
| PASS | holdout 394 (Cranford): 8x300B body feature substrings absent from train | hits=[] |
| PASS | holdout 16389 (The Enchanted April): 8x300B body feature substrings absent from train | hits=[] |
| PASS | holdout 19942 (Candide): 8x300B body feature substrings absent from train | hits=[] |
| PASS | all holdout feature substrings absent from train |  |
| PASS | all holdout feature substrings absent from old corpus_en.txt |  |
| PASS | eval_new feature substrings absent from eval_old | hits=[] |
| PASS | eval_new feature substrings absent from train | hits=[] |
| PASS | train ends with EOS |  |
| PASS | eval_new ends with EOS |  |
| PASS | eval_new bytes >= 1,000,000 | 1,000,133 |
| PASS | train bytes in [60MB, 90MB] | 67.56 MB |
| PASS | new (non-holdout) cleaned bytes >= 40MB | 46.16 MB |

## 6. 备注

- `train` 文档数 = EOS 数；旧 prefix 的最后一篇文档在 -100000 处被截断，拼接新书首段后合并为一篇（规格要求逐字节拼接，未额外插 EOS）。
- `eval_old_100k.bin` 起点落在旧文档中间（规格允许）；其 EOS 数为 7。
- 留出书目 4–6 本由 `HOLDOUT_POOL` 组合搜索确定（清洗总量 ∈ [1.03M,1.35M] 且最接近 1.10M），重新运行得到同样结果。
