/******************************************************************************
 * tess_main.c —— Tessera-440K PS 侧裸机程序（Vitis / Zynq-7000 裸机）
 *
 * 做什么：
 *   1. 初始化 PS UART（默认 UART1，115200-8N1，MIO48/49）
 *   2. 从终端逐字符读入 prompt（最多 32 字节，回车结束，支持退格）
 *   3. 把 prompt 长度写 NP、prompt 字节写 PROMPT、写 CTRL.start
 *   4. 轮询 STATUS.done，等这一次 prefill+生成跑完
 *   5. 从 TOKEN 反复弹出 token，直到 FIFO 空（bit8=1）
 *         - 终端打印：字符形式 + 十进制
 *         - 同时写进 LCDTXT，把 prompt 和输出打到 4.3" 屏上
 *   6. 回到第 2 步，可以连续输入多条 prompt
 *
 * 调试用分步心跳（卡在哪一眼就能看出来）：
 *   [1] uart init ok      [2] axi probe ok     [3] prompt printed
 *   [4] waiting input...  [5] got byte 0xNN    [6] enter pressed, n=N
 *   [7] start written     [8] done, cycles=...
 *   输入轮询里每满 1 秒打一行 [tick]，收不到字节也能证明程序活着。
 *
 * 寄存器映射（与 rtl/tess_axil.sv 一致，32 位）：
 *   0x00 CTRL    bit0=start，bit1=soft_reset
 *   0x04 NP      prompt 长度 1..32
 *   0x08 PROMPT  写低 8 位 = 一个字节，指针自增；写 0x100 清指针；读=指针
 *   0x0C STATUS  bit0=busy，bit1=done
 *   0x10 TOKEN   读：弹出 FIFO 头（低 8 位）；bit8=1 表示 FIFO 空
 *   0x14/0x18 CYCLES 最近一次推理周期数低/高 16 位
 *   0x40..0xC7F LCDTXT 写字符到 LCD 线性字符缓冲（行*100+列，按 3000 取模）
 *
 * 使用前提：
 *   本文件自己定义了 outbyte()，把 xil_printf 的输出直接写到
 *   TESS_CONSOLE_UART 指定的那一路 UART（默认 UART1 / MIO48-49），
 *   所以**不需要**改 BSP 的 stdin/stdout（Vitis 默认是 ps7_uart_0）。
 *   如果板上那根 USB 线其实接在 MIO14/15（UART0），把 TESS_CONSOLE_UART 改成 0。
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
#define LCD_EN              0   /* 0 = 暂不写 LCD，先用串口验证模型链路 */
#define LCD_COLS            100
#define LCD_ROWS            30
/* LCDTXT 窗口 = 0x40..0xC7F 共 3072 B，覆盖 100×30 = 3000 个字符；
 * 偏移按 3000 取模（写 +3000..+3071 回卷到 0..71），所以 30 行可以整屏清。 */
#define LCD_ROWS_AXI        1    /* 只写第 0 行标题，先避免 3000 字节背靠背 AXI 写 */
#define POLL_TIMEOUT        20000000UL    /* done 轮询上限（≈ 数秒） */
#define POLL_IDLE_LOOPS     2000          /* 空转轮询的延时，压一下 CPU 占用 */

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

#define CTRL_START          0x1u
#define CTRL_SOFT_RST       0x2u
#define STATUS_BUSY         0x1u
#define STATUS_DONE         0x2u
#define TOKEN_EMPTY         0x100u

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

/* 往 LCD 线性缓冲写一个字符：idx = 行*100 + 列 */
static void lcd_put(u32 row, u32 col, char ch)
{
    if (row < LCD_ROWS_AXI && col < LCD_COLS) {
        tess_wr(TESS_LCDTXT + (row * LCD_COLS + col), (u32)(u8)ch);
    }
}

/* 清屏（第 1..29 行，第 0 行留给 PL 自己的标题） */
static void lcd_clear_body(void)
{
    u32 r, c;
    for (r = 1; r < LCD_ROWS_AXI; r++) {
        for (c = 0; c < LCD_COLS; c++) {
            tess_wr(TESS_LCDTXT + (r * LCD_COLS + c), (u32)' ');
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

/* 轮询循环里每转一圈调一次：满 1 秒就打一行，证明程序还活着 */
static void hb_poll(void)
{
    XTime now;
    XTime_GetTime(&now);
    if ((now - HbLast) >= (XTime)COUNTS_PER_SECOND) {
        HbLast = now;
        HbCount++;
        xil_printf("[tick] %u s alive, SR=0x%08x\r\n",
                   (unsigned)HbCount,
                   (unsigned)XUartPs_ReadReg(UartBase, XUARTPS_SR_OFFSET));
    }
}

/* ============================ 主流程 ============================ */
static const char DEFAULT_PROMPT[] = "tessera!";

int main(void)
{
    char  buf[NP_MAX];
    u32   np, i, v, cyc_lo, cyc_hi, cycles;
    u32   row, col, toks;
    char  c;
    int   rc;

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
        xil_printf("[3] prompt printed\r\n");
        xil_printf("[4] waiting input...\r\n");
        np = 0;
        for (;;) {
            rc = uart_try_getc();
            if (rc < 0) {
                hb_poll();                  /* 每秒一次心跳：没数据也看得出还活着 */
                delay_loops(POLL_IDLE_LOOPS);
                continue;
            }
            c = (char)rc;

            /* [5] 每收到一个字节就回显：十六进制 + 可打印字符 */
            if (c >= 0x20 && c < 0x7F) {
                xil_printf("[5] got byte 0x%02x '%c'\r\n", (unsigned)(u8)c, c);
            } else {
                xil_printf("[5] got byte 0x%02x '.'\r\n", (unsigned)(u8)c);
            }

            if (c == '\r' || c == '\n') {
                break;
            }
            if (c == 0x08 || c == 0x7F) {           /* 退格 */
                if (np > 0) {
                    np--;
                    xil_printf("[5] backspace, n=%u\r\n", (unsigned)np);
                }
                continue;
            }
            if (np < NP_MAX) {
                buf[np++] = c;              /* 回显已在上面 [5] 里做过 */
            }
        }
        xil_printf("[6] enter pressed, n=%u\r\n", (unsigned)np);

        /* 空回车 → 用标定用的默认 prompt，方便一键复现 */
        if (np == 0) {
            for (i = 0; i < (u32)(sizeof(DEFAULT_PROMPT) - 1); i++) {
                buf[i] = DEFAULT_PROMPT[i];
            }
            np = (u32)(sizeof(DEFAULT_PROMPT) - 1);
            xil_printf("%s", DEFAULT_PROMPT);
        }
        xil_printf("\r\n");

        /* ---------------- 2. 写 NP / PROMPT ---------------- */
        tess_wr(TESS_NP, np);
        tess_wr(TESS_PROMPT, 0x100u);               /* 指针清零 */
        for (i = 0; i < np; i++) {
            tess_wr(TESS_PROMPT, (u32)(u8)buf[i]);
        }

        /* prompt 上屏：第 1 行 = "> " + prompt */
        lcd_put(1, 0, '>');
        lcd_put(1, 1, ' ');
        for (i = 0; i < np && (i + 2) < LCD_COLS; i++) {
            lcd_put(1, i + 2, buf[i]);
        }

        /* ---------------- 3. 启动 ---------------- */
        /* start 前先排空 TOKEN FIFO：上一次运行残留的 token 会被当成本次的前几个 token
         * （板上"首 token 恒为 32"的伪象来源），读一次并丢弃直到 bit8=1 */
        for (i = 0; i < 64u; i++) {
            if (tess_rd(TESS_TOKEN) & 0x100u) { break; }
        }
        tess_wr(TESS_CTRL, CTRL_START);
        xil_printf("[7] start written, CTRL=0x%08x\r\n",
                   (unsigned)tess_rd(TESS_CTRL));

        /* ---------------- 4. 等 done ---------------- */
        v = tess_rd(TESS_STATUS);
        for (i = 0; i < POLL_TIMEOUT; i++) {
            v = tess_rd(TESS_STATUS);
            if (v & STATUS_DONE) {
                break;
            }
        }
        if (!(v & STATUS_DONE)) {
            xil_printf("[TIMEOUT] STATUS=0x%08x (busy=%d)\r\n",
                       (unsigned)v, (int)(v & STATUS_BUSY));
            continue;
        }

        cyc_lo = tess_rd(TESS_CYC_LO) & 0xFFFFu;
        cyc_hi = tess_rd(TESS_CYC_HI) & 0xFFFFu;
        cycles = (cyc_hi << 16) | cyc_lo;
        xil_printf("[8] done, cycles=%u (%u.%03u ms @50MHz)\r\n",
                   (unsigned)cycles,
                   (unsigned)(cycles / 50000u),
                   (unsigned)((cycles % 50000u) / 50u));

        /* ---------------- 5. 收 token ---------------- */
        row = 2;
        col = 0;
        toks = 0;
        for (;;) {
            v = tess_rd(TESS_TOKEN);
            if (v & TOKEN_EMPTY) {
                break;
            }
            c = (char)(v & 0xFFu);
            toks++;

            /* 终端：字符形式 + 十进制 */
            if (c >= 0x20 && c < 0x7F) {
                xil_printf("[tok] %u '%c' (%u)\r\n", (unsigned)toks, c, (unsigned)(u8)c);
            } else {
                xil_printf("[tok] %u '.'  (%u)  (不可打印)\r\n",
                           (unsigned)toks, (unsigned)(u8)c);
            }

            /* LCD：第 2 行起，满行换行 */
            lcd_put(row, col, (c >= 0x20 && c < 0x7F) ? c : '.');
            col++;
            if (col >= LCD_COLS) {
                col = 0;
                row++;
                if (row >= LCD_ROWS_AXI) {
                    row = 2;                       /* 屏写满就回到第 2 行覆盖 */
                }
            }
        }

        xil_printf("[tok] %u token(s) popped, FIFO now empty\r\n", (unsigned)toks);
    }
}


