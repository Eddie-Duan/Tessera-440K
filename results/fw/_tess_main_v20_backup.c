/******************************************************************************
 * tess_main.c —— Tessera-440K PS 侧裸机程序（Vitis / Zynq-7000 裸机）
 *
 * 做什么：
 *   1. 初始化 PS UART（默认 UART0，115200-8N1，MIO14/15）
 *   2. 从终端读入一行 prompt（最多 32 字节，回车结束，支持退格；空回车用默认 prompt）
 *   3. 把 prompt 长度写 NP、prompt 字节写 PROMPT、写 CTRL.start（默认采样 T=1）
 *   4. 边跑边从 TOKEN 弹出 token，直到 FIFO 空 + STATUS.done（FIFO 只有 16 深）
 *   5. 终端输出：每 token 一行 [tok]；跑完一行 [perf]（纯 ASCII）+ 一行 [out] 汇总文本
 *   6. 回到第 2 步，可以连续输入多条 prompt
 *
 * 终端输出格式（纯 ASCII，便于脚本采集/演示；旧版逐字节回显已去掉）：
 *   [1] uart init ok                 串口就绪
 *   [2] axi probe ok, STATUS=0x..    AXI-Lite 读写通路正常
 *   [tick] N s alive                 空闲时每 10 s 一行；只在前 30 s（3 行）打印
 *   [3] enter pressed, n=N           收到回车；空回车时默认 prompt 已回显在上一行
 *   [4] start, CTRL=0x.. mode=..     启动一次推理（mode=greedy / sample T=1 / sample T=2）
 *   [tok] i 'c' (d)                  第 i 个 token 的字符与十进制值（非可打印打十六进制）
 *   [eos] 0x02 at token i            遇到 EOS 提前结束（某些 token 低 8 位恰为 0x02）
 *   [5] done, cycles=...             推理完成 + 周期数
 *   [perf] TTFT=..ms TPOT=..ms decode=..tok/s e2e=..tok/s (N tok, X ms)
 *   [out] <生成文本>                 可直接阅读的一行（只含可打印字符）
 *   [tok] N token(s) popped, ...     本次共弹出多少 token
 *
 * 注意：
 *   * 逐字符回显已去掉：只有用户输入的可打印字符会回显，退格用 "\b \b" 擦除；
 *     超长（> NP_MAX）的输入直接忽略，不回显。
 *   * LCD 由 PL 自己画：写 NP 时 PL 把 "> prompt" 画到第 1 行，之后每出一个
 *     token 追加到第 2 行起；PS 侧不再需要（也不应该）整屏刷 LCD。
 *     下面的 lcd_put()/lcd_clear_body() 只写 LCDTXT 兼容影子寄存器，保留不动。
 *
 * 寄存器映射（与 rtl/tess_axil.sv 一致，32 位）：
 *   0x00 CTRL    bit0=start，bit1=soft_reset，bit2=采样使能，bit3=温度 T=2（否则 T=1）
 *   0x04 NP      prompt 长度 1..32
 *   0x08 PROMPT  写低 8 位 = 一个字节，指针自增；写 0x100 清指针；读=指针
 *   0x0C STATUS  bit0=busy，bit1=done
 *   0x10 TOKEN   读：弹出 FIFO 头（低 8 位）；bit8=1 表示 FIFO 空
 *   0x14/0x18 CYCLES 最近一次推理周期数低/高 16 位
 *   0x40..0xC7F LCDTXT 兼容窗口（只写影子寄存器，读回 0）
 *
 * 使用前提：
 *   本文件自己定义了 outbyte()，把 xil_printf 的输出直接写到
 *   TESS_CONSOLE_UART 指定的那一路 UART（默认 UART0 / MIO14-15），
 *   所以**不需要**改 BSP 的 stdin/stdout（Vitis 默认是 ps7_uart_0）。
 *   如果板上那根 USB 线其实接在 MIO48/49（UART1），把 TESS_CONSOLE_UART 改成 1。
 *
 * 编译：随平台工程一起编译即可（只需要 xil_printf / xil_io / xuartps / xtime_l）
 ******************************************************************************/

#include "xparameters.h"
#include "xil_printf.h"
#include "xil_io.h"
#include "xil_types.h"
#include "xstatus.h"
#include "xuartps.h"
#include "xtime_l.h"

/* ============================ 可调项 ============================ */
/* 控制台串口：1 = UART1 (MIO48/49)，0 = UART0 (MIO14/15)
 * 必须与 Vitis BSP 的 stdin/stdout 设置一致。 */
#define TESS_CONSOLE_UART   0

#define NP_MAX              32
#define TESS_NGEN           48   /* 单次推理生成 token 上限（硬件 NGEN=48，TMAX=128）。
                                  * 语料训练时每篇文档末尾有 EOS=0x02，正常情况下远到不了
                                  * 这个上限；它只是"没遇到 EOS"时的兜底，防止死循环。 */
#define TESS_EOS            0x02 /* 文档结束符：读到就停（bytes 级词表内，不是英文字符） */
#define LCD_EN              0   /* 0 = 暂不写 LCD，先用串口验证模型链路 */
#define LCD_COLS            100
#define LCD_ROWS            30
/* LCDTXT 窗口 = 0x40..0xC7F 共 3072 B，覆盖 100×30 = 3000 个字符；
 * 偏移按 3000 取模（写 +3000..+3071 回卷到 0..71），所以 30 行可以整屏清。 */
#define LCD_ROWS_AXI        1    /* 暂时禁用 PS 侧 LCD 写（该 AXI 写路径会挂死，待 RTL 修复） */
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
#define TESS_LCDTXT         0x40u

#define CTRL_START          0x1u   /* bit0：写 1 触发一次 prefill */
#define CTRL_SOFT_RST       0x2u   /* bit1：写 1 软复位 */
#define CTRL_SAMPLE         0x4u   /* bit2：1=采样，0=贪心（v18 起支持） */
#define CTRL_TEMP2          0x8u   /* bit3：采样时 1=T≈2（更散），0=T=1 */
#define STATUS_BUSY         0x1u
#define STATUS_DONE         0x2u
#define TOKEN_EMPTY         0x100u

/* 默认生成模式：v16 权重在贪心（CTRL=0x1）下会塌缩成 "the seemether the say ..."，
 * 采样 T=1（CTRL=0x5）才读得像英文，且 LFSR 固定种子 → 同一 prompt 逐位可复现。
 * 想回到贪心：把 TESS_GEN_CTRL 改成 CTRL_START 即可（其余代码不用动）。 */
#define TESS_GEN_CTRL       (CTRL_START | CTRL_SAMPLE)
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

/* LCD 写字符（带节流）：每写一次插一次寄存器读，拉开 AXI 事务间隔。
 * 注意：v18 起 LCDTXT 只写影子寄存器（PL 自己画屏），这些调用只是兼容保留。
 * 原因（历史）：PS 背靠背连写 3000 字节会让 AXI-Lite 从机的写响应排队溢出，
 *       表现为 CPU 卡死在写指令上（实测 [2] 之后就没有输出了）。*/
static void lcd_wr(u32 idx, char ch)
{
    static u32 n = 0;
    tess_wr(TESS_LCDTXT + idx, (u32)(u8)ch);
    ++n;
    (void)tess_rd(TESS_STATUS);
}

static void lcd_put(u32 row, u32 col, char ch)
{
    if (row < LCD_ROWS_AXI && col < LCD_COLS) {
        lcd_wr(row * LCD_COLS + col, ch);
    }
}

static void lcd_clear_body(void)
{
    u32 r, c;
    for (r = 1; r < LCD_ROWS_AXI; r++) {
        for (c = 0; c < LCD_COLS; c++) {
            lcd_wr(r * LCD_COLS + c, ' ');
        }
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

/* ************** 改动：原来的 uart_getc 是阻塞读，现在改成超时轮询 **************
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

/* ============================ 收 token ============================ */
/* 排空当前 TOKEN FIFO：把能读到的 token 全部弹出、打印、记时间。
 * 主循环在"FIFO 空"和"看到 done"之后再各调一次（见 main 里的注释）。 */
static void tok_drain(u32 *toks, u32 *eos, u32 *outn, char *outbuf,
                      u32 *row, u32 *col, XTime *t_first, XTime *t_last)
{
    u32 v, c;
    for (;;) {
        v = tess_rd(TESS_TOKEN);
        if (v & TOKEN_EMPTY) {
            break;
        }
        c = v & 0xFFu;
        (*toks)++;
        if (*toks == 1) {
            XTime_GetTime(t_first);       /* 首个 token = TTFT 终点 */
        }
        XTime_GetTime(t_last);            /* 持续刷新 = decode 段终点 */

        /* EOS：打印后停止，不再往终端/LCD 追加字符，也不写进 [out] */
        if (c == TESS_EOS) {
            *eos = 1;
            xil_printf("[eos] 0x02 at token %u, generation stops\r\n",
                       (unsigned)*toks);
            break;
        }

        /* 终端：每个 token 一行（字符 + 十进制）；非可打印只打十六进制 */
        if (c >= 0x20 && c < 0x7F) {
            xil_printf("[tok] %u '%c' (%u)\r\n", (unsigned)*toks, (char)c,
                       (unsigned)c);
            if (*outn < TESS_NGEN) {
                outbuf[(*outn)++] = (char)c;
            }
        } else {
            xil_printf("[tok] %u 0x%02x (non-printable)\r\n",
                       (unsigned)*toks, (unsigned)c);
        }

        /* LCD：第 2 行起，满行换行（PL 自己画屏；这里仅兼容保留） */
        lcd_put(*row, *col, (c >= 0x20 && c < 0x7F) ? (char)c : '.');
        (*col)++;
        if (*col >= LCD_COLS) {
            *col = 0;
            (*row)++;
            if (*row >= LCD_ROWS_AXI) {
                *row = 2;                   /* 屏写满就回到第 2 行覆盖 */
            }
        }
    }
}

/* ============================ 主流程 ============================ */
/* 默认 prompt：32 字节正好占满 NP_MAX；v16 权重 + 采样 T=1 下实测可读
 * （48 个 token：" and the state of the sear the light and the see"），
 * 空回车即可一键复现。贪心模式下默认 prompt 也会塌缩，属权重行为。 */
static const char DEFAULT_PROMPT[] = "It was the best of times, it was";

int main(void)
{
    char  buf[NP_MAX];
    char  outbuf[TESS_NGEN + 1];             /* [out] 汇总：只收可打印字符 */
    char  c;
    int   rc;
    int   skip_lf = 0;                       /* 吃掉 CRLF 里的 LF，避免当成空回车 */
    u32   np, i, v, cyc_lo, cyc_hi, cycles;
    u32   row, col, toks, eos, outn;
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
    xil_printf(" AXI-Lite base 0x%08x\r\n", (unsigned)TESS_BASE);
    xil_printf("========================================\r\n");

    /* AXI 探针：读一次 STATUS（0x0C），确认 AXI-Lite 读写通路是通的 */
    v = tess_rd(TESS_STATUS);
    xil_printf("[2] axi probe ok, STATUS=0x%08x\r\n", (unsigned)v);

    /* 软复位一次，保证 NP / prompt 指针 / done 都是干净的 */
    tess_wr(TESS_CTRL, CTRL_SOFT_RST);
    delay_loops(50000);
    lcd_clear_body();
    lcd_put(1, 0, '>');

    for (;;) {
        /* ---------------- 1. 读 prompt ---------------- */
        xil_printf("\r\nprompt (<= %d chars, Enter to run):\r\n> ", NP_MAX);
        np = 0;
        for (;;) {
            rc = uart_try_getc();
            if (rc < 0) {
                if (np == 0) {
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
                if (np > 0) {
                    np--;
                    xil_printf("\b \b");
                }
                continue;
            }

            /* 只接受可打印 ASCII；超过 NP_MAX 的输入直接忽略（不回显） */
            if (c >= 0x20 && c < 0x7F && np < NP_MAX) {
                buf[np++] = c;
                xil_printf("%c", c);        /* 回显用户输入 */
            }
        }

        /* 空回车 → 用默认散文 prompt；先回显到当前行，再报 n */
        if (np == 0) {
            for (i = 0; i < (u32)(sizeof(DEFAULT_PROMPT) - 1); i++) {
                buf[i] = DEFAULT_PROMPT[i];
            }
            np = (u32)(sizeof(DEFAULT_PROMPT) - 1);
            xil_printf("%s", DEFAULT_PROMPT);
        }
        xil_printf("\r\n[3] enter pressed, n=%u\r\n", (unsigned)np);

        /* ---------------- 2. 写 NP / PROMPT ---------------- */
        tess_wr(TESS_NP, np);
        tess_wr(TESS_PROMPT, 0x100u);               /* 指针清零 */
        for (i = 0; i < np; i++) {
            tess_wr(TESS_PROMPT, (u32)(u8)buf[i]);
        }

        /* prompt 上屏：第 1 行 = "> " + prompt。
         * v18 起 PL 在写 NP 时会自己把 prompt 画到第 1 行；这里只是兼容保留
         * （LCD_ROWS_AXI=1 时 lcd_put 实际不写 AXI，不会挂总线）。 */
        lcd_put(1, 0, '>');
        lcd_put(1, 1, ' ');
        for (i = 0; i < np && (i + 2) < LCD_COLS; i++) {
            lcd_put(1, i + 2, buf[i]);
        }

        /* ---------------- 3. 启动（TTFT 从 START 写入前开始计时） ---------------- */
        XTime_GetTime(&t_start);
        /* start 前先排空 TOKEN FIFO（上一次运行残留会被误当成本次前几个 token） */
        for (i = 0; i < 64u; i++) {
            if (tess_rd(TESS_TOKEN) & 0x100u) { break; }
        }
        tess_wr(TESS_CTRL, TESS_GEN_CTRL);          /* 采样位随 START 一起锁进 ctrl_shadow */
        xil_printf("[4] start, CTRL=0x%08x mode=%s\r\n",
                   (unsigned)tess_rd(TESS_CTRL), TESS_GEN_MODE);

        /* ---------------- 4. 边跑边收 token ----------------
         * 旧版是"等 done 再读 FIFO"：硬件 FIFO 只有 16 深、sched 一轮产 48 个，
         * 等 done 的 ~260 ms 里后 32 个会被丢掉（板上实测只能看到前 16 个 token）。
         * 改成并发轮询：FIFO 一有就取，同时记录每个 token 的时刻 → TTFT / TPOT。 */
        row = 2;
        col = 0;
        toks = 0;
        eos = 0;
        outn = 0;
        t_first = t_start;
        t_last  = t_start;
        for (i = 0; i < POLL_TIMEOUT; i++) {
            /* 4a. 排空当前 FIFO（最多 16 个） */
            tok_drain(&toks, &eos, &outn, outbuf, &row, &col,
                      &t_first, &t_last);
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
                tok_drain(&toks, &eos, &outn, outbuf, &row, &col,
                          &t_first, &t_last);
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
         * 输出保持纯 ASCII（旧版中文会被 xil_printf 打成 '?'），一行给全。 */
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
