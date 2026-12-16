/******************************************************************************
 * tess_main.c —— Tessera-440K PS 侧裸机程序（Vitis / Zynq-7000 裸机）
 *
 * 做什么（v21：BPE 词表 + 9-bit token 协议）：
 *   1. 初始化 PS UART（默认 UART0，115200-8N1，MIO14/15）
 *   2. 从终端读入一行 prompt（最多 128 字节原文；回车结束，支持退格；空回车用默认
 *      散文 prompt；输入里的 "\n" 两个字符会被展开成换行字节 0x0A，方便敲
 *      "First:\n\n" 这种带换行的 prompt）
 *   3. UART 原文 → BPE 编码（贪心 rank 优先，与 tools/tessera/bpe/bpe.py 一致）成
 *      token id 序列（最多 32 个 token；表外字节降级为空格并提示）；写 NP = token
 *      数、写 PROMPT（9-bit token id，0x200 清指针）、写 CTRL.start（默认贪心）
 *   4. 边跑边从 TOKEN 弹出 token（9-bit：bit9=空，低 9 位=id；id 0=EOS），直到
 *      FIFO 空 + STATUS.done；遇到 EOS 提前停（PL 还在跑时等它 done）
 *   5. 用 sw/tess_tok.h 的 decode 表把 token 解回字节，终端输出：每个 token 一行
 *      [tok]（id + 可打印文本/转义）、一行 [perf]（纯 ASCII）、一行 [out] 汇总文本
 *   6. 回到第 2 步，可以连续输入多条 prompt
 *
 * 终端输出格式（纯 ASCII，便于脚本采集/演示；旧版逐字节回显已去掉）：
 *   [1] uart init ok                      串口就绪
 *   [2] axi probe ok, STATUS=0x..         AXI-Lite 读写通路正常
 *   [tick] N s alive                      空闲时每 10 s 一行；只在前 30 s（3 行）打印
 *   prompt (<= 32 BPE tokens, ...):       输入提示
 *   > <回显>                              用户输入（空回车时默认 prompt 自动回显）
 *   [warn] byte 0x.. not in ...           表外字节降级为空格（每个不同字节提示一次）
 *   [3] enter pressed, n=N token(s), prompt=M byte(s)   收到回车：N=token 数(NP)，M=原始字节数
 *   [enc] ids=[39,93,...]                 BPE 编码结果（与 NP 一一对应，便于核对）
 *   [4] start, CTRL=0x.. mode=..          启动一次推理（mode=greedy / sample T=1 / sample T=2）
 *   [tok] i id=NNN 'text' (L B)           第 i 个 token：id + 解码文本（换行/控制字节转义）
 *   [eos] id=0 at token i, generation stops   遇到 EOS（id 0）提前结束
 *   [5] done, cycles=...                  推理完成 + 周期数
 *   [perf] TTFT=..ms TPOT=..ms decode=..tok/s e2e=..tok/s (N tok, X ms)
 *   [out] <生成文本>                      可直接阅读的一行（换行写成 "\n" 两个字符）
 *   [tok] N token(s) popped, ...          本次共弹出多少 token（含 EOS 那个）
 *
 * 注意：
 *   * 输入只回显可打印 ASCII；退格用 "\b \b" 擦除；超长（> TESS_IN_MAX 字节）忽略。
 *   * LCD 全部由 PL 自己画：写 NP 时 PL 用 RTL detok 把 prompt 画到第 1 行（换行
 *     处理成换行/'.'），之后每出一个 token 追加到第 2 行起；PS 不写 LCDTXT。
 *   * BPE 表在 tess_tok.h（由 tools/tessera/bpe/emit_fw_tables.py 从 tokenizer.json
 *     生成）；主机端自测见 sw/tess_tok_selftest.c / sw/tess_tok_selftest.py。
 *
 * 寄存器映射（v21，与 rtl/tess_axil.sv 一致，32 位）：
 *   0x00 CTRL    bit0=start，bit1=soft_reset，bit2=采样使能，bit3=温度 T=2（否则 T=1）
 *   0x04 NP      prompt token 数 1..32
 *   0x08 PROMPT  写：w_data[9:0]==0x200 清指针；否则存 w_data[8:0] = 一个 9-bit token，
 *                指针自增（0..31 回卷）；读=指针
 *   0x0C STATUS  bit0=busy，bit1=done
 *   0x10 TOKEN   读：bit9=1 表示 FIFO 空（此时低 9 位无意义）；否则 bits[8:0] = token id
 *                （0=EOS；pop FIFO 头）
 *   0x14/0x18 CYCLES 最近一次推理周期数低/高 16 位
 *   0x40..0xC7F LCDTXT 兼容影子窗口（v21 起 PS 不再写；PL 自己画屏）
 *
 * 使用前提：
 *   本文件自己定义了 outbyte()，把 xil_printf 的输出直接写到
 *   TESS_CONSOLE_UART 指定的那一路 UART（默认 UART0 / MIO14-15），
 *   所以**不需要**改 BSP 的 stdin/stdout（Vitis 默认是 ps7_uart_0）。
 *   如果板上那根 USB 线其实接在 MIO48/49（UART1），把 TESS_CONSOLE_UART 改成 1。
 *
 * 编译：随平台工程一起编译即可（需要 xil_printf / xil_io / xuartps / xtime_l，以及
 *       同目录的 tess_tok.h）。无头构建（Vitis 2020.2 自带 gcc/make）：
 *   $env:PATH = "D:\Xilinx\Vitis\2020.2\gnu\aarch32\nt\gcc-arm-none-eabi\bin;" +
 *               "D:\Xilinx\Vitis\2020.2\gnuwin\bin;D:\Xilinx\Vitis\2020.2\bin;" + $env:PATH
 *   cd prj\vitis_gui\tess_app\Debug; make all
 *   （改 sw/ 后先把 sw/tess_main.c、sw/tess_tok.h 拷到 prj/vitis_gui/tess_app/src/）
 ******************************************************************************/

#include "xparameters.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_types.h"
#include "xstatus.h"
#include "xuartps.h"
#include "xtime_l.h"

#include "tess_tok.h"   /* BPE 表：字节↔token 映射、merge 表、encode/decode */

/* ============================ 可调项 ============================ */
/* 控制台串口：1 = UART1 (MIO48/49)，0 = UART0 (MIO14/15)
 * 必须与 Vitis BSP 的 stdin/stdout 设置一致。 */
#define TESS_CONSOLE_UART   0

/* 逐 token 的 [tok] 行开关：1 = 打印（调试/取证用），0 = 静默（默认）。
 * 每行 [tok] 约 26–32 字符，xil_printf 阻塞写 UART 约 2.3–2.6 ms/token；v26 起
 * decode 计算已降到 ~2.16 ms/token，打印会变成墙钟瓶颈（E1/E2 的 TPOT/e2e 会被
 * 它限制，见 docs/90 §18.4 的"打印瓶颈"）。[out] 汇总行仍在结尾打印完整文本。 */
#define TESS_TOK_LOG        0

#define NP_MAX              32     /* prompt 最多 32 个 BPE token（PL 的 NP 范围 1..32） */
#define TESS_NGEN           48     /* 单次推理生成 token 上限（硬件 NGEN=48，TMAX=128）。
                                    * 遇到 EOS（id 0）会提前停；这个上限只是兜底。 */
#define TESS_IN_MAX         128    /* 一行原文最多 128 字节；编码后 token 数 <= 字节数 */
/* [out] 摘要缓冲：每 token 最多 7 B，转义（"\n" 等）最多让长度翻倍，再留 NUL。 */
#define TESS_OUT_MAX        (TESS_NGEN * TESS_TOK_MAX_BYTES * 2)
#define POLL_TIMEOUT        20000000UL    /* done 轮询上限（≈ 数秒） */
#define POLL_IDLE_LOOPS     2000          /* 空转轮询的延时，压一下 CPU 占用 */

/* 空闲心跳：每 10 s 一行，只在前 30 s（3 行）打印，之后静默 —— 证明程序活着，
 * 又不至于演示时一直刷屏/打断输入行。 */
#define TESS_TICK_S         10u
#define TESS_TICK_N         3u

/* ============================ 寄存器 ============================ */
#if defined(XPAR_TESS_AXIL_0_S_AXI_BASEADDR)
#define TESS_BASE           XPAR_TESS_AXIL_0_S_AXI_BASEADDR
#elif defined(XPAR_TESS_AXIL_0_BASEADDR)
#define TESS_BASE           XPAR_TESS_AXIL_0_BASEADDR
#elif defined(XPAR_TESS_AXIL_0_S00_AXI_BASEADDR)
#define TESS_BASE           XPAR_TESS_AXIL_0_S00_AXI_BASEADDR
#else
#error "xparameters.h 里找不到 tess_axil 的基地址宏（BD 里实例名应为 tess_axil_0）"
#endif

#define TESS_CTRL           0x00u
#define TESS_NP             0x04u
#define TESS_PROMPT         0x08u
#define TESS_STATUS         0x0Cu
#define TESS_TOKEN          0x10u
#define TESS_CYC_LO         0x14u
#define TESS_CYC_HI         0x18u

#define CTRL_START          0x1u   /* bit0：写 1 触发一次 prefill */
#define CTRL_SOFT_RST       0x2u   /* bit1：写 1 软复位 */
#define CTRL_SAMPLE         0x4u   /* bit2：1=采样，0=贪心（v18 起支持） */
#define CTRL_TEMP2          0x8u   /* bit3：采样时 1=T≈2（更散），0=T=1 */
#define STATUS_BUSY         0x1u
#define STATUS_DONE         0x2u

/* v21 9-bit 协议：PROMPT 写 0x200 清指针；TOKEN 读 bit9=空、bits[8:0]=id。 */
#define PROMPT_CLR          0x200u
#define TOKEN_EMPTY         0x200u
#define TOKEN_ID_MASK       0x1FFu

/* 默认生成模式：v21（BPE 词表）默认**贪心**（CTRL=0x1）。
 * 理由：与板上 golden 口径一致（tools/tessera/gen_board_prompts.py 用贪心、确定性
 * 生成 zzzzzzzz / First:\n\n / ROMEO: 的 48 token；同一个 prompt 的 [enc] + [tok]
 * 可与 Python 参考实现/板上对拍脚本逐 token 对照）。默认 prompt 在 v21 权重下的
 * 贪心 golden 见 results/fw/v21_report.md。
 * 想换成采样（v18 起 PL 支持 bit2=采样、bit3=T=2）：把下面改成
 *   (CTRL_START | CTRL_SAMPLE)  或  (CTRL_START | CTRL_SAMPLE | CTRL_TEMP2)
 * 即可，其余代码不用动。（v16 字节词表贪心会塌缩，那时固件默认采样 T=1；v21 不同。） */
#define TESS_GEN_CTRL       CTRL_START
#if (TESS_GEN_CTRL & CTRL_SAMPLE)
#  if (TESS_GEN_CTRL & CTRL_TEMP2)
#    define TESS_GEN_MODE "sample T=2"
#  else
#    define TESS_GEN_MODE "sample T=1"
#  endif
#else
#  define TESS_GEN_MODE "greedy"
#endif

#if TESS_CONSOLE_UART
#define UART_DEV            XPAR_XUARTPS_1_DEVICE_ID
#else
#define UART_DEV            XPAR_XUARTPS_0_DEVICE_ID
#endif

/* ============================ 全局 ============================ */
static XUartPs UartPs;
static u32    UartBase;

/* 心跳用：Global Timer 的计数（1 秒 = COUNTS_PER_SECOND） */
static XTime  HbLast;
static u32    HbCount;

/* 覆盖 BSP 的 outbyte()（弱符号）：
 * xil_printf 的每个字符最终调 outbyte()，这里直接写到我们初始化好的那路 UART，
 * 于是输出不再依赖 BSP 里 stdin/stdout 的配置（Vitis 默认是 ps7_uart_0）。
 * 这样"终端输入/输出"永远在同一路串口上。 */
void outbyte(char8 c)
{
    XUartPs_SendByte(UartBase, (u8)c);
}

/* ============================ 小工具 ============================ */
static inline u32 tess_rd(u32 off)          { return Xil_In32(TESS_BASE + off); }
static inline void tess_wr(u32 off, u32 v)  { Xil_Out32(TESS_BASE + off, v); }

static void delay_loops(u32 n)
{
    volatile u32 i;
    for (i = 0; i < n; i++) {
        __asm__ __volatile__("nop");
    }
}

static int uart_start(void)
{
    XUartPs_Config *cfg = XUartPs_LookupConfig(UART_DEV);
    if (cfg == NULL) {
        return XST_FAILURE;
    }
    if (XUartPs_CfgInitialize(&UartPs, cfg, cfg->BaseAddress) != XST_SUCCESS) {
        return XST_FAILURE;
    }
    UartBase = cfg->BaseAddress;
    XUartPs_SetBaudRate(&UartPs, 115200);   /* 板上实际波特率以这里为准 */
    XUartPs_SetOperMode(&UartPs, XUARTPS_OPER_MODE_NORMAL);
    return XST_SUCCESS;
}

/* ************** 原来的 uart_getc 是阻塞读，现在改成超时轮询 **************
 * 先查 SR.RXEMPTY，FIFO 空就立刻返回 -1，绝不把自己卡死在等字节里。 */
static int uart_try_getc(void)
{
    if (XUartPs_ReadReg(UartBase, XUARTPS_SR_OFFSET) & XUARTPS_SR_RXEMPTY) {
        return -1;                          /* 没有新字节 */
    }
    return (int)(XUartPs_RecvByte(UartBase) & 0xFFu);
}

/* ============================ 心跳 ============================ */
/* XTime_SetTime(0) 会把 Global Timer 使能并清零，之后 XTime_GetTime 才是准的 */
static void hb_init(void)
{
    XTime_SetTime(0);
    HbLast  = 0;
    HbCount = 0;
}

/* 轮询循环里每转一圈调一次：空闲时每 10 s 打一行，只在前 30 s（3 行）；
 * 之后静默。有字符输入时主循环不会调它，所以不会打断正在输入的那一行。 */
static void hb_poll(void)
{
    XTime now;
    XTime_GetTime(&now);
    if ((now - HbLast) >= (XTime)TESS_TICK_S * (XTime)COUNTS_PER_SECOND) {
        HbLast = now;
        HbCount++;
        if (HbCount <= TESS_TICK_N) {
            xil_printf("\r\n[tick] %u s alive\r\n> ",
                       (unsigned)(HbCount * TESS_TICK_S));
        }
    }
}

/* ============================ 输入处理 ============================ */
/* 把输入行里的 "\n" 两字符转义展开成换行字节 0x0A（其余原样拷贝）。
 * 这样终端里可以直接敲 First:\n\n 得到 "First:" + 换行 + 换行，与
 * tools/tessera/bpe 里 prompt 文本的记法一致；BPE 的 base 词表本来就含 0x0A。 */
static u32 expand_escapes(const char *raw, u32 rn, u8 *out)
{
    u32 i = 0, o = 0;
    while (i < rn) {
        if (raw[i] == '\\' && i + 1u < rn && raw[i + 1u] == 'n') {
            out[o++] = (u8)'\n';
            i += 2u;
        } else {
            out[o++] = (u8)raw[i];
            i++;
        }
    }
    return o;
}

/* ============================ 收 token ============================ */
/* 排空当前 TOKEN FIFO：把能读到的 token 全部弹出、解码、打印、记时间。
 * 主循环在"FIFO 空"和"看到 done"之后再各调一次（见 main 里的注释）。
 * v21 协议：读 TESS_TOKEN，bit9=1 → FIFO 空；否则低 9 位是 token id（0=EOS）。 */
static void tok_drain(u32 *toks, u32 *eos, u32 *outn, char *outbuf,
                      XTime *t_first, XTime *t_last)
{
    u32 v, id;
    u8  dec[TESS_TOK_MAX_BYTES];
    int len, j;

    for (;;) {
        v = tess_rd(TESS_TOKEN);
        if (v & TOKEN_EMPTY) {
            break;
        }
        id = v & TOKEN_ID_MASK;
        (*toks)++;
        if (*toks == 1) {
            XTime_GetTime(t_first);       /* 首个 token = TTFT 终点 */
        }
        XTime_GetTime(t_last);            /* 持续刷新 = decode 段终点 */

        /* EOS：打印后停止，不再往终端/[out] 追加字符 */
        if (id == TESS_TOK_EOS_ID) {
            *eos = 1;
            xil_printf("[eos] id=0 at token %u, generation stops\r\n",
                       (unsigned)*toks);
            break;
        }

        /* 解码成字节串（BPE token 可能是 0 字节？只有 EOS 才是 0 字节，已处理） */
        len = tess_tok_decode((u16)id, dec);

#if TESS_TOK_LOG
        /* 终端：每个 token 一行（id + 可打印文本；换行/控制字节转义） */
        xil_printf("[tok] %u id=%u '", (unsigned)*toks, (unsigned)id);
        for (j = 0; j < len; j++) {
            u8 b = dec[j];
            if (b == '\n') {
                xil_printf("\\n");
            } else if (b == '\r') {
                xil_printf("\\r");
            } else if (b == '\t') {
                xil_printf("\\t");
            } else if (b >= 0x20 && b < 0x7F) {
                xil_printf("%c", (char)b);
            } else {
                xil_printf("\\x%02x", (unsigned)b);
            }
        }
        xil_printf("' (%d B)\r\n", len);
#endif /* TESS_TOK_LOG */

        /* [out] 汇总：换行/控制字节写成两字符转义（保持 [out] 单行、纯 ASCII）；
         * 其余可打印原样，不可打印兜底打 '?'（BPE 词表里正常不会出现）。 */
        for (j = 0; j < len; j++) {
            u8 b = dec[j];
            if (b == '\n') {
                if (*outn + 2u <= TESS_OUT_MAX) {
                    outbuf[(*outn)++] = '\\';
                    outbuf[(*outn)++] = 'n';
                }
            } else if (b == '\r' || b == '\t') {
                if (*outn + 2u <= TESS_OUT_MAX) {
                    outbuf[(*outn)++] = '\\';
                    outbuf[(*outn)++] = (b == '\r') ? 'r' : 't';
                }
            } else if (b >= 0x20 && b < 0x7F) {
                if (*outn < TESS_OUT_MAX) {
                    outbuf[(*outn)++] = (char)b;
                }
            } else {
                if (*outn < TESS_OUT_MAX) {
                    outbuf[(*outn)++] = '?';
                }
            }
        }
    }
}

/* ============================ 主流程 ============================ */
/* 默认 prompt：空回车时使用。BPE 编码后恰好 12 个 token：
 *   [39, 93, 162, 121, 62, 409, 149, 287, 355, 170, 83, 135]
 * （sw/tess_tok_selftest.c 的 "default prompt" 向量锁定了这个结果）。 */
static const char DEFAULT_PROMPT[] = "It was the best of times, it was";

int main(void)
{
    char  raw[TESS_IN_MAX];                  /* 一行原文：用户敲的字节（含 \n 转义两字符） */
    u8    bytes[TESS_IN_MAX];                /* 展开 \n、表外字节降级后的原始字节串 */
    u16   ids[TESS_IN_MAX];                  /* BPE 编码结果（token 数 <= 字节数） */
    char  outbuf[TESS_OUT_MAX + 1];          /* [out] 汇总：转义后的可打印文本 */
    char  c;
    int   rc;
    int   skip_lf = 0;                       /* 吃掉 CRLF 里的 LF，避免当成空回车 */
    u32   rn, nb, ntok, i, v, cyc_lo, cyc_hi, cycles;
    u32   toks, eos, outn;
    XTime t_start, t_first, t_last, t_end;   /* TTFT / TPOT 计时（Global Timer） */

    if (uart_start() != XST_SUCCESS) {
        /* 串口都起不来说明 PS 配置和这个 SDK 不匹配，直接死在这里 */
        while (1) { }
    }
    xil_printf("[1] uart init ok\r\n");
    hb_init();                              /* 打开 Global Timer，供心跳计时 */

    xil_printf("\r\n");
    xil_printf("========================================\r\n");
    xil_printf(" Tessera-440K  (PL: 2 layer INT4 transformer)\r\n");
    xil_printf(" AXI-Lite base 0x%08x  tokens: 9-bit BPE (0=EOS)\r\n", (unsigned)TESS_BASE);
    xil_printf("========================================\r\n");

    /* AXI 探针：读一次 STATUS（0x0C），确认 AXI-Lite 读写通路是通的 */
    v = tess_rd(TESS_STATUS);
    xil_printf("[2] axi probe ok, STATUS=0x%08x\r\n", (unsigned)v);

    /* 软复位一次，保证 NP / prompt 指针 / done 都是干净的 */
    tess_wr(TESS_CTRL, CTRL_SOFT_RST);
    delay_loops(50000);

    for (;;) {
        /* ---------------- 1. 读 prompt（一行原文，回车结束） ---------------- */
        xil_printf("\r\nprompt (<= %d BPE tokens, Enter to run; \\n = newline):\r\n> ",
                   NP_MAX);
        rn = 0;
        for (;;) {
            rc = uart_try_getc();
            if (rc < 0) {
                if (rn == 0) {
                    hb_poll();              /* 空闲时每 10 s 一行：没数据也看得出还活着 */
                }
                delay_loops(POLL_IDLE_LOOPS);
                continue;
            }
            c = (char)rc;

            /* 上一个回车是 '\r' 时，吞掉紧跟的 '\n'（CRLF 终端），
             * 否则下一轮循环会把它当成"空回车"自动再跑一次默认 prompt。 */
            if (skip_lf) {
                skip_lf = 0;
                if (c == '\n') {
                    continue;
                }
            }
            if (c == '\r' || c == '\n') {
                if (c == '\r') {
                    skip_lf = 1;
                }
                break;
            }

            /* 退格：擦掉上一个字符，并用 "\b \b" 把它从终端上抹掉 */
            if (c == 0x08 || c == 0x7F) {
                if (rn > 0) {
                    rn--;
                    xil_printf("\b \b");
                }
                continue;
            }

            /* 只接受可打印 ASCII；超过 TESS_IN_MAX 的输入直接忽略（不回显） */
            if (c >= 0x20 && c < 0x7F && rn < TESS_IN_MAX) {
                raw[rn++] = c;
                xil_printf("%c", c);        /* 回显用户输入 */
            }
        }

        /* 空回车 → 用默认散文 prompt；先回显到当前行，再报 token/字节数 */
        if (rn == 0) {
            for (i = 0; i < (u32)(sizeof(DEFAULT_PROMPT) - 1); i++) {
                raw[i] = DEFAULT_PROMPT[i];
            }
            rn = (u32)(sizeof(DEFAULT_PROMPT) - 1);
            xil_printf("%s", DEFAULT_PROMPT);
        }

        /* 展开 "\n" 转义 → 原始字节串 */
        nb = expand_escapes(raw, rn, bytes);

        /* 表外字节（base 词表之外的字节）降级为空格；每个不同字节只提示一次。
         * 可打印 ASCII 里不在词表的是：# < > @ \ ^ ~（其余字母数字常见标点都在）。 */
        {
            u32 seen[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (i = 0; i < nb; i++) {
                u8 b = bytes[i];
                if (tess_tok_byte_to_id(b) == TESS_TOK_BAD) {
                    u32 w = (u32)b >> 5;
                    u32 bit = 1u << ((u32)b & 31u);
                    if (!(seen[w] & bit)) {
                        seen[w] |= bit;
                        xil_printf("\r\n[warn] byte 0x%02x not in tokenizer alphabet,"
                                   " mapped to space\r\n", (unsigned)b);
                    }
                    bytes[i] = (u8)0x20;
                }
            }
        }

        /* BPE 编码：原始字节串 → token id 序列（rank 优先，与 bpe.py 一致） */
        ntok = (u32)tess_bpe_encode(bytes, (int)nb, ids);
        if (ntok == 0) {
            /* 正常不会走到（空回车走默认 prompt；表外字节变空格、空格在词表里）；
             * 万一出现就退化为单个空格 token，保证 NP >= 1。 */
            ntok = 1;
            ids[0] = (u16)tess_tok_byte_to_id((u8)0x20);
        }

        xil_printf("\r\n[3] enter pressed, n=%u token(s), prompt=%u byte(s)\r\n",
                   (unsigned)ntok, (unsigned)nb);
        if (ntok > NP_MAX) {
            xil_printf("[warn] prompt encodes to %u tokens (> %d), truncated to first %d\r\n",
                       (unsigned)ntok, (int)NP_MAX, (int)NP_MAX);
            ntok = NP_MAX;
        }
        xil_printf("[enc] ids=[");
        for (i = 0; i < ntok; i++) {
            xil_printf("%s%u", i ? "," : "", (unsigned)ids[i]);
        }
        xil_printf("]\r\n");

        /* ---------------- 2. 写 NP / PROMPT（v21：9-bit token id） ---------------- */
        tess_wr(TESS_NP, ntok);
        tess_wr(TESS_PROMPT, PROMPT_CLR);           /* 0x200：指针清零 */
        for (i = 0; i < ntok; i++) {
            tess_wr(TESS_PROMPT, (u32)ids[i]);      /* 低 9 位 = token id */
        }

        /* ---------------- 3. 启动（TTFT 从 START 写入前开始计时） ---------------- */
        /* start 前先排空 TOKEN FIFO（上一次运行残留会被误当成本次前几个 token）；
         * v21：bit9=1 表示空 */
        for (i = 0; i < 64u; i++) {
            if (tess_rd(TESS_TOKEN) & TOKEN_EMPTY) { break; }
        }
        /* 这行打印放在 t_start 之前：xil_printf 阻塞式写 UART（~2 ms），若放在
         * t_start 之后会被算进 TTFT（见 docs/90 §18.4 的“打印瓶颈”）。 */
        xil_printf("[4] start, CTRL=0x%08x mode=%s\r\n",
                   (unsigned)TESS_GEN_CTRL, TESS_GEN_MODE);
        XTime_GetTime(&t_start);
        tess_wr(TESS_CTRL, TESS_GEN_CTRL);

        /* ---------------- 4. 边跑边收 token ----------------
         * 硬件 FIFO 只有 16 深、sched 一轮产 48 个，等 done 的 ~260 ms 里后 32 个
         * 会被丢掉。所以并发轮询：FIFO 一有就取，同时记录每个 token 的时刻 →
         * TTFT / TPOT。 */
        toks = 0;
        eos = 0;
        outn = 0;
        t_first = t_start;
        t_last  = t_start;
        for (i = 0; i < POLL_TIMEOUT; i++) {
            /* 4a. 排空当前 FIFO（最多 16 个） */
            tok_drain(&toks, &eos, &outn, outbuf, &t_first, &t_last);
            if (eos) {
                break;
            }
            v = tess_rd(TESS_STATUS);
            if (v & STATUS_DONE) {
                /* 看到 done 后再排空一次：TOKEN 与 STATUS 是两次独立的 AXI 读，
                 * 可能一前一后落在"最后一个 token 入 FIFO"的两侧——若略过这次，
                 * 尾 token 会留在 FIFO 里，被下一轮开跑前的预排空丢掉。
                 * done_sticky 只在最后一个 token 入队之后才置位（rtl/sched.sv
                 * 的 S_FIN→S_DONE），所以这里一定能读全。 */
                tok_drain(&toks, &eos, &outn, outbuf, &t_first, &t_last);
                break;
            }
        }

        /* 4b. 遇到 EOS 提前停时 PL 还在跑：等它 done，保证下一轮 START 一定生效 */
        for (i = 0; i < POLL_TIMEOUT; i++) {
            v = tess_rd(TESS_STATUS);
            if (v & STATUS_DONE) {
                break;
            }
        }
        XTime_GetTime(&t_end);
        if (!(v & STATUS_DONE)) {
            xil_printf("[TIMEOUT] STATUS=0x%08x (busy=%d)\r\n",
                       (unsigned)v, (int)(v & STATUS_BUSY));
            continue;
        }

        cyc_lo = tess_rd(TESS_CYC_LO) & 0xFFFFu;
        cyc_hi = tess_rd(TESS_CYC_HI) & 0xFFFFu;
        cycles = (cyc_hi << 16) | cyc_lo;
        xil_printf("[5] done, cycles=%u (%u.%03u ms @50MHz)\r\n",
                   (unsigned)cycles,
                   (unsigned)(cycles / 50000u),
                   (unsigned)((cycles % 50000u) / 50u));

        /* ---------------- 5. TTFT / TPOT / token 吞吐 ----------------
         * 时间戳来自 Global Timer（COUNTS_PER_SECOND 由 BSP 给出）。
         * xil_printf 不支持浮点，ms / token·s^-1 都用"整数 + 小数位"拼字符串。
         * 输出保持纯 ASCII（中文会被 xil_printf 打成 '?'），一行给全。 */
        outbuf[outn] = '\0';
        if (toks == 0) {
            xil_printf("[perf] no tokens received (check PL bitstream)\r\n");
        } else {
            u64 dt_ttft = (u64)(t_first - t_start);
            u64 dt_dec  = (u64)(t_last  - t_first);
            u64 dt_all  = (u64)(t_end   - t_start);
            u32 us_ttft = (u32)((dt_ttft * 1000000ULL) / (u64)COUNTS_PER_SECOND);
            u32 us_dec  = (u32)((dt_dec  * 1000000ULL) / (u64)COUNTS_PER_SECOND);
            u32 us_all  = (u32)((dt_all  * 1000000ULL) / (u64)COUNTS_PER_SECOND);
            u32 us_tpot = (toks >= 2) ? (us_dec / (u32)(toks - 1)) : 0u;

            if (toks >= 2) {
                u32 r10 = (u32)(((u64)(toks - 1) * 10ULL * (u64)COUNTS_PER_SECOND)
                                / dt_dec);
                u32 e10 = (u32)(((u64)toks * 10ULL * (u64)COUNTS_PER_SECOND)
                                / dt_all);
                xil_printf("[perf] TTFT=%u.%03ums TPOT=%u.%03ums decode=%u.%u tok/s"
                           " e2e=%u.%u tok/s (%u tok, %u.%03ums)\r\n",
                           (unsigned)(us_ttft / 1000u), (unsigned)(us_ttft % 1000u),
                           (unsigned)(us_tpot / 1000u), (unsigned)(us_tpot % 1000u),
                           (unsigned)(r10 / 10u), (unsigned)(r10 % 10u),
                           (unsigned)(e10 / 10u), (unsigned)(e10 % 10u),
                           (unsigned)toks,
                           (unsigned)(us_all / 1000u), (unsigned)(us_all % 1000u));
            } else {
                xil_printf("[perf] TTFT=%u.%03ums, only 1 token (TPOT n/a)\r\n",
                           (unsigned)(us_ttft / 1000u), (unsigned)(us_ttft % 1000u));
            }
        }
        if (outn > 0) {
            xil_printf("[out] %s\r\n", outbuf);
        }

        xil_printf("[tok] %u token(s) popped%s, FIFO now empty\r\n",
                   (unsigned)toks, eos ? " (EOS seen)" : "");
    }
}
