/******************************************************************************
 * tess_tok_selftest.c —— 主机端自测：sw/tess_tok.h 的 BPE 编码/解码表
 *
 * 编译（Git Bash / MSYS2 gcc）：
 *   gcc -O2 -Wall -Wextra -o sw/tess_tok_selftest.exe sw/tess_tok_selftest.c
 *
 * 运行：
 *   sw/tess_tok_selftest.exe          内置向量 + 单字符覆盖 + 往返（不依赖 Python）
 *   sw/tess_tok_selftest.exe --batch  批量协议（stdin 每行 "E <hex>" 或 "D <id,id,...>"，
 *                                     供 sw/tess_tok_selftest.py 与 tools/tessera/bpe/bpe.py
 *                                     逐 token 对拍；也算出 HEAD 表与 tokenizer.json 的一致性）
 *
 * 返回 0 = 全部通过；1 = 有失败。
 ******************************************************************************/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "tess_tok.h"

static int g_pass = 0;
static int g_fail = 0;

static void chk(const char *name, int ok, const char *detail)
{
    if (ok) {
        g_pass++;
        printf("PASS %s\n", name);
    } else {
        g_fail++;
        printf("FAIL %s%s%s\n", name, detail ? ": " : "", detail ? detail : "");
    }
}

/* ---------------- 十六进制工具 ---------------- */
static int hexval(int c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int hex2bytes(const char *hex, uint8_t *out, int max)
{
    int n = 0;
    while (hex[0] && hex[1]) {
        int hi = hexval((unsigned char)hex[0]);
        int lo = hexval((unsigned char)hex[1]);
        if (hi < 0 || lo < 0 || n >= max) return -1;
        out[n++] = (uint8_t)((hi << 4) | lo);
        hex += 2;
    }
    return hex[0] ? -1 : n;
}

/* ---------------- 内置向量 ---------------- */
typedef struct {
    const char *name;
    const char *text;
    const uint16_t *ids;
    int n;
} vec_t;

static const uint16_t V_DEFAULT[] = {39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135};
static const uint16_t V_TESSERA[] = {80, 388, 96, 61, 3};
static const uint16_t V_FIRST[]   = {36, 152, 155, 27, 1, 1};
static const uint16_t V_ROMEO[]   = {48, 45, 43, 35, 45, 27};
static const uint16_t V_Z8[]      = {86, 86, 86, 86, 86, 86, 86, 86};
static const uint16_t V_THE[]     = {121};
static const uint16_t V_HELLO[]   = {38, 298, 75, 119, 105, 72, 64, 3};

static const vec_t VECS[] = {
    {"default prompt", "It was the best of times, it was", V_DEFAULT,
     (int)(sizeof(V_DEFAULT) / sizeof(V_DEFAULT[0]))},
    {"tessera!", "tessera!", V_TESSERA, (int)(sizeof(V_TESSERA) / sizeof(V_TESSERA[0]))},
    {"First:\\n\\n", "First:\n\n", V_FIRST, (int)(sizeof(V_FIRST) / sizeof(V_FIRST[0]))},
    {"ROMEO:", "ROMEO:", V_ROMEO, (int)(sizeof(V_ROMEO) / sizeof(V_ROMEO[0]))},
    {"zzzzzzzz", "zzzzzzzz", V_Z8, (int)(sizeof(V_Z8) / sizeof(V_Z8[0]))},
    {"the ", "the ", V_THE, (int)(sizeof(V_THE) / sizeof(V_THE[0]))},
    {"Hello world!", "Hello world!", V_HELLO, (int)(sizeof(V_HELLO) / sizeof(V_HELLO[0]))},
};

static void ids_to_str(const uint16_t *ids, int n, char *out, size_t cap)
{
    int i;
    size_t p = 0;
    out[0] = '\0';
    for (i = 0; i < n && p + 16 < cap; i++) {
        p += (size_t)snprintf(out + p, cap - p, "%s%u", i ? "," : "", (unsigned)ids[i]);
    }
}

static void test_vec(const vec_t *v)
{
    uint16_t got[256];
    int cnt, i, ok = 1;
    char name[96], detail[512], exp[256], gotstr[256];
    uint8_t dec[TESS_TOK_MAX_BYTES];
    char *round;

    snprintf(name, sizeof(name), "encode %s", v->name);
    cnt = tess_bpe_encode((const uint8_t *)v->text, (int)strlen(v->text), got);
    snprintf(exp, sizeof(exp), "expected [");
    for (i = 0; i < v->n && (size_t)(i * 8 + 8) < sizeof(exp); i++) {
        size_t p = strlen(exp);
        snprintf(exp + p, sizeof(exp) - p, "%s%u", i ? "," : "", (unsigned)v->ids[i]);
    }
    snprintf(exp + strlen(exp), sizeof(exp) - strlen(exp), "]");
    ids_to_str(got, cnt, gotstr, sizeof(gotstr));
    if (cnt != v->n) {
        ok = 0;
        snprintf(detail, sizeof(detail), "n=%d (%s) vs %s", cnt, gotstr, exp);
    } else {
        for (i = 0; i < cnt; i++) {
            if (got[i] != v->ids[i]) { ok = 0; break; }
        }
        if (!ok) snprintf(detail, sizeof(detail), "got [%s] vs %s", gotstr, exp);
        else detail[0] = '\0';
    }
    chk(name, ok, detail);

    /* 逐 token 解码：拼回原文（内置向量的字节都在词表内） */
    snprintf(name, sizeof(name), "decode %s", v->name);
    round = malloc(strlen(v->text) + 8);
    if (!round) { chk(name, 0, "oom"); return; }
    {
        size_t p = 0;
        for (i = 0; i < v->n; i++) {
            int len = tess_tok_decode(v->ids[i], dec);
            memcpy(round + p, dec, (size_t)len);
            p += (size_t)len;
        }
        round[p] = '\0';
    }
    ok = (strcmp(round, v->text) == 0);
    if (!ok) snprintf(detail, sizeof(detail), "decoded mismatch (len %u vs %u)",
                      (unsigned)strlen(round), (unsigned)strlen(v->text));
    else detail[0] = '\0';
    chk(name, ok, detail);
    free(round);
}

/* 往返：任意"全在词表内"的文本 encode 后逐 token decode 应还原原文 */
static void test_roundtrip(void)
{
    static const char *TXT[] = {
        "The quick brown fox jumps over the lazy dog.",
        "don't stop; 100% sure!",
        "  leading and trailing  ",
        "line one\nline two\n",
        "0123456789 -.,:;!?'\"()/",
    };
    size_t k;
    uint16_t ids[256];
    uint8_t dec[TESS_TOK_MAX_BYTES];
    char out[512];

    for (k = 0; k < sizeof(TXT) / sizeof(TXT[0]); k++) {
        int n = (int)strlen(TXT[k]);
        int cnt = tess_bpe_encode((const uint8_t *)TXT[k], n, ids);
        size_t p = 0;
        int i;
        char name[96];
        for (i = 0; i < cnt; i++) {
            int len = tess_tok_decode(ids[i], dec);
            memcpy(out + p, dec, (size_t)len);
            p += (size_t)len;
        }
        out[p] = '\0';
        snprintf(name, sizeof(name), "roundtrip #%u (%d B -> %d tok)", (unsigned)k, n, cnt);
        chk(name, cnt >= 1 && p == (size_t)n && strcmp(out, TXT[k]) == 0, "mismatch");
    }
}

/* 可打印 ASCII 单字符：词表内 → 解码回原字符；表外 → 降级空格 */
static void test_printable_coverage(void)
{
    int c, bad = 0;
    uint16_t ids[4];
    uint8_t dec[TESS_TOK_MAX_BYTES];
    char detail[256];
    detail[0] = '\0';
    for (c = 0x20; c < 0x7F; c++) {
        uint8_t in = (uint8_t)c;
        int cnt = tess_bpe_encode(&in, 1, ids);
        int len = (cnt == 1) ? tess_tok_decode(ids[0], dec) : -1;
        int in_alpha = (tess_tok_byte_to_id((uint8_t)c) != TESS_TOK_BAD);
        uint8_t want = in_alpha ? (uint8_t)c : (uint8_t)0x20;
        if (cnt != 1 || len != 1 || dec[0] != want) {
            bad++;
            if (strlen(detail) < sizeof(detail) - 24)
                snprintf(detail + strlen(detail), sizeof(detail) - strlen(detail),
                         "0x%02x ", (unsigned)c);
        }
    }
    chk("printable 0x20..0x7E single-char (in-alphabet verbatim, else -> space)",
        bad == 0, detail);
}

static void test_special(void)
{
    uint8_t dec[TESS_TOK_MAX_BYTES];
    uint16_t ids[8];
    int cnt, len;
    char detail[128];

    len = tess_tok_decode(0, dec);
    snprintf(detail, sizeof(detail), "len=%d", len);
    chk("EOS id 0 decodes to 0 bytes", len == 0, detail);

    len = tess_tok_decode((uint16_t)(TESS_TOK_VOCAB + 5), dec);
    snprintf(detail, sizeof(detail), "len=%d", len);
    chk("out-of-range id decodes to 0 bytes", len == 0, detail);

    /* 表外字节降级：'#'(0x23) 不在词表 → 空格；"a#b" 与 "a b" 编码相同 */
    {
        uint16_t a[8], b[8];
        int ca = tess_bpe_encode((const uint8_t *)"a#b", 3, a);
        int cb = tess_bpe_encode((const uint8_t *)"a b", 3, b);
        int ok = (ca == cb) && (memcmp(a, b, (size_t)ca * sizeof(uint16_t)) == 0);
        snprintf(detail, sizeof(detail), "'#' -> id 0x%02x, 'a#b' -> %d tok vs 'a b' -> %d tok",
                 (unsigned)tess_tok_byte_to_id('#'), ca, cb);
        chk("unknown byte '#' degrades to space before encoding", ok, detail);
    }

    /* 空输入 */
    cnt = tess_bpe_encode((const uint8_t *)"", 0, ids);
    snprintf(detail, sizeof(detail), "cnt=%d", cnt);
    chk("empty input -> 0 tokens", cnt == 0, detail);
}

/* ---------------- 批量协议（给 Python 对拍用） ---------------- */
static int run_batch(void)
{
    char line[4096];
    while (fgets(line, sizeof(line), stdin)) {
        size_t n = strlen(line);
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = '\0';
        if (n == 0) continue;
        if (line[0] == 'E' && line[1] == ' ') {
            uint8_t in[512];
            uint16_t ids[512];
            int nb = hex2bytes(line + 2, in, (int)sizeof(in));
            if (nb < 0) { printf("ERR bad hex\n"); continue; }
            {
                int cnt = tess_bpe_encode(in, nb, ids);
                int i;
                printf("E ");
                for (i = 0; i < cnt; i++) printf("%s%u", i ? "," : "", (unsigned)ids[i]);
                printf("\n");
            }
        } else if (line[0] == 'D' && line[1] == ' ') {
            char out[1024];
            size_t p = 0;
            const char *q = line + 2;
            int ok = 1;
            while (*q) {
                char *end = NULL;
                unsigned long id = strtoul(q, &end, 10);
                uint8_t dec[TESS_TOK_MAX_BYTES];
                int len, j;
                if (end == q || id >= TESS_TOK_VOCAB) { ok = 0; break; }
                len = tess_tok_decode((uint16_t)id, dec);
                for (j = 0; j < len; j++) {
                    if (p + 2 >= sizeof(out)) { ok = 0; break; }
                    {
                        static const char *H = "0123456789abcdef";
                        out[p++] = H[dec[j] >> 4];
                        out[p++] = H[dec[j] & 0x0F];
                    }
                }
                if (!ok) break;
                q = end;
                if (*q == ',') q++;
                else if (*q != '\0') { ok = 0; break; }
            }
            out[p] = '\0';
            if (ok) printf("D %s\n", out);
            else printf("ERR bad ids\n");
        } else {
            printf("ERR bad op\n");
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--batch") == 0) {
        return run_batch();
    }
    {
        size_t k;
        for (k = 0; k < sizeof(VECS) / sizeof(VECS[0]); k++) test_vec(&VECS[k]);
        test_roundtrip();
        test_printable_coverage();
        test_special();
    }
    printf("\n[selftest] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
