#ifndef _KFETCH_MOD_H_
#define _KFETCH_MOD_H_

#include <linux/mutex.h>

/* Information mask constants */
#define KFETCH_NUM_INFO 6

#define KFETCH_RELEASE   (1 << 0)
#define KFETCH_NUM_CPUS  (1 << 1)
#define KFETCH_CPU_MODEL (1 << 2)
#define KFETCH_MEM       (1 << 3)
#define KFETCH_UPTIME    (1 << 4)
#define KFETCH_NUM_PROCS (1 << 5)

#define KFETCH_FULL_INFO ((1 << KFETCH_NUM_INFO) - 1)

#define DEV_NAME "kfetch"

#define KFETCH_LOGO_WIDTH 19
#define KFETCH_BUF_SIZE 1024

extern int kfetch_mask;
extern struct mutex kfetch_lock;

/* Build output buffer */
void kfetch_build_output_locked(void);

/* Shared buffer and length */
extern char *kfetch_buf;
extern size_t kfetch_len;

#endif
