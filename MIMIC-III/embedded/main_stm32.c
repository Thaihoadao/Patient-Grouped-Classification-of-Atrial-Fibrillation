/* Firmware for an STM32F405 (Cortex-M4F, 1 MB flash, 128 KB SRAM).
 * Epochs are read and results written through semihosting (debugger or QEMU).
 * TIM2 is read around every stage. In QEMU with -icount shift=0 one tick is one instruction. */
#include "af.h"
#include <string.h>
#define TICKS (*(volatile uint32_t *)0x40000024)
#define TIM2_CR1 (*(volatile uint32_t *)0x40000000)
#define RCC_APB1ENR (*(volatile uint32_t *)0x40023840)
extern uint32_t _stack_low, _estack;

static int semi(int op, const void *arg)
{
    register int r0 __asm__("r0") = op;
    register const void *r1 __asm__("r1") = arg;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory", "cc");
    return r0;
}
static int file(const char *name, int mode) { const uint32_t a[] = {(uint32_t)name, mode, strlen(name)}; return semi(1, a); }
static int transfer(int op, int fd, void *p, uint32_t n) { const uint32_t a[] = {fd, (uint32_t)p, n}; return semi(op, a); }

static float x[AF_N], f[AF_CNN_IN];
static uint32_t t[9];

int main(void)
{
    RCC_APB1ENR |= 1;
    TIM2_CR1 = 1;
    for (uint32_t *p = &_stack_low; p < (uint32_t *)__builtin_frame_address(0) - 32; p++) *p = 0xA5A5A5A5;
    const int in = file("epochs.bin", 1), out = file("result.bin", 5);
    while (transfer(6, in, x, sizeof x) == 0) {
        t[0] = TICKS;
        af_filter(x);              t[1] = TICKS;
#ifdef MODEL_CNN
        af_cnn_input(x, f);        t[2] = t[3] = t[4] = t[5] = t[6] = t[7] = TICKS;
#else
        af_time_features(x, f);    t[2] = TICKS;
        af_peak_features(x, f);    t[3] = TICKS;
        af_sample_entropy(x, f);   t[4] = TICKS;
        af_ar_features(x, f);      t[5] = TICKS;
        af_hilbert_features(x, f); t[6] = TICKS;
        af_welch_features(x, f);   t[7] = TICKS;
#endif
        float p = af_model(f);     t[8] = TICKS;
        uint32_t *q = &_stack_low, used;
        while (*q == 0xA5A5A5A5) q++;
        used = 4 * (&_estack - q);
        transfer(5, out, f, 4 * AF_FEATURES);
        transfer(5, out, &p, 4);
        transfer(5, out, t, sizeof t);
        transfer(5, out, &used, 4);
    }
    const uint32_t a[] = {(uint32_t)out};
    semi(2, a);
    semi(0x18, (void *)0x20026);
    for (;;) {}
}

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss;
void Reset_Handler(void)
{
    *(volatile uint32_t *)0xE000ED88 |= 0xF << 20;          /* switch the FPU on */
    __asm__ volatile("dsb\n isb");
    for (uint32_t *s = &_sidata, *d = &_sdata; d < &_edata;) *d++ = *s++;
    for (uint32_t *d = &_sbss; d < &_ebss;) *d++ = 0;
    main();
}
static void stop(void) { semi(0x18, (void *)0x20023); for (;;) {} }
__attribute__((section(".vectors"), used)) void *const vectors[16] = {
    &_estack, (void *)Reset_Handler, (void *)stop, (void *)stop, (void *)stop, (void *)stop, (void *)stop};
