/* Host driver test with a synchronous fake virtio control queue.
 * cc -O2 -Iriscv -Iriscv/softgles2/src this-file.c -o gpu-test */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#define DHEWM3_RV_VIRTIO_MMIO_H
#define DHEWM3_RV_BM_PAUSE_H
static uint32_t virtio_mmio_rd(uintptr_t base, uint32_t off);
static void virtio_mmio_wr(uintptr_t base, uint32_t off, uint32_t value);
static void virtio_wmb(void) {}
static uint64_t clock_ticks;
static void bm_pause(void) { clock_ticks += 1000; }
#include "dos/drivers/gpu/dos_virtio_gpu.c"

uint64_t timer_ticks(void) { return clock_ticks; }
uint64_t timer_ticks_from_us(uint64_t us) { return us; }
uint64_t sgl_prof_now(void) { return 0; }
uint64_t sgl_prof_present_copy, sgl_prof_present_xfer, sgl_prof_present_flush;
static uint32_t status, queue_ready;
static int drop_next, bad_next, resets, scanouts, transfers;
static uint32_t virtio_mmio_rd(uintptr_t base, uint32_t off)
{
    if (base != VIRT_MMIO_BASE) return 0;
    switch (off) {
    case VIRTIO_MMIO_MAGIC_VALUE: return 0x74726976;
    case VIRTIO_MMIO_VERSION: return 2;
    case VIRTIO_MMIO_DEVICE_ID: return VIRTIO_ID_GPU;
    case VIRTIO_MMIO_STATUS: return status;
    case VIRTIO_MMIO_QUEUE_READY: return queue_ready;
    case VIRTIO_MMIO_QUEUE_NUM_MAX: return VGPU_QSZ;
    default: return 0;
    }
}
static void virtio_mmio_wr(uintptr_t base, uint32_t off, uint32_t value)
{
    assert(base == VIRT_MMIO_BASE);
    if (off == VIRTIO_MMIO_STATUS) {
        status = value;
        if (!value) { queue_ready = 0; ++resets; }
    }
    if (off == VIRTIO_MMIO_QUEUE_READY) queue_ready = value;
    if (off != VIRTIO_MMIO_QUEUE_NOTIFY) return;
    if (drop_next) { --drop_next; return; }
    struct virtio_gpu_ctrl_hdr *req = (void *)g_dma_req, *resp = (void *)g_dma_resp;
    resp->type = VIRTIO_GPU_RESP_OK_NODATA;
    uint32_t length = sizeof(*resp);
    if (req->type == VIRTIO_GPU_CMD_GET_DISPLAY_INFO) {
        struct virtio_gpu_resp_display_info *info = (void *)resp;
        resp->type = VIRTIO_GPU_RESP_OK_DISPLAY_INFO;
        info->pmodes[0].enabled = 1;
        info->pmodes[0].r.width = 640; info->pmodes[0].r.height = 480;
        length = sizeof(*info);
    }
    if (req->type == VIRTIO_GPU_CMD_SET_SCANOUT) ++scanouts;
    if (req->type == VIRTIO_GPU_CMD_TRANSFER_TO_HOST_2D) ++transfers;
    unsigned used = g_q.used->idx % g_q.qsz;
    g_q.used->ring[used].id = g_q.avail->ring[(uint16_t)(g_q.avail->idx - 1) % g_q.qsz];
    g_q.used->ring[used].len = bad_next ? 0 : length;
    bad_next = 0;
    ++g_q.used->idx;
}
int main(void)
{
    uint32_t pixels[16];
    for (int i=0;i<16;++i) pixels[i]=0xff000000u+(uint32_t)i;
    assert(dvgpu_present_rgba(pixels,4,4)==0);
    assert(scanouts==1 && memcmp(pixels,g_scanout,sizeof(pixels))==0);
    uint32_t *backing=g_scanout;
    drop_next=1;
    uint64_t start=clock_ticks;
    assert(dvgpu_present_rgba(pixels,4,4)==-3);
    assert(clock_ticks-start>=VGPU_SUBMIT_TIMEOUT_US && g_disabled && !g_ready);
    int reset_count=resets;
    assert(dvgpu_present_rgba(pixels,4,4)==-2 && resets==reset_count);
    clock_ticks+=VGPU_RETRY_US;
    assert(dvgpu_present_rgba(pixels,4,4)==0 && scanouts==2 && !g_disabled);
    assert(g_scanout==backing && g_q.num_free==VGPU_QSZ);
    bad_next=1;
    assert(dvgpu_present_rgba(pixels,4,4)==-3);
    clock_ticks+=VGPU_RETRY_US;
    assert(dvgpu_present_rgba(pixels,4,4)==0 && scanouts==3);
    /* Queue indices wrap without losing/freeing the wrong descriptor. */
    for(int i=0;i<33000;++i) assert(dvgpu_present_rgba(pixels,4,4)==0);
    assert(g_q.last_used==g_q.used->idx && g_q.num_free==VGPU_QSZ);
    printf("[gpu-recovery] PASS timeout, cooldown, reinit, bad completion, ring wrap (%d transfers)\n", transfers);
    free(g_scanout_alloc);
    return 0;
}
