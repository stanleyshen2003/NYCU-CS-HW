#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <linux/fs.h>
#include <linux/cdev.h>
#include <linux/device.h>
#include <linux/uaccess.h>
#include <linux/slab.h>
#include <linux/utsname.h>
#include <linux/mm.h>
#include <linux/sched/signal.h>
#include <linux/rcupdate.h>
#include <linux/timekeeping.h>
#include <linux/cpumask.h>
#include <linux/of.h>
#include <linux/sysinfo.h>

#include "kfetch_mod_314551054.h"

/* -------- global variables -------- */

static dev_t kfetch_dev;
static struct cdev kfetch_cdev;
static struct class *kfetch_class;

DEFINE_MUTEX(kfetch_lock);
int kfetch_mask = KFETCH_FULL_INFO;

char *kfetch_buf;
size_t kfetch_len;

/* -------- logo -------- */
static const char *logo_lines[] = {
        "                   ",
        "        .-.        ",
        "       (.. |       ",
        "       \033[33m<>\033[0m  |       ",
        "      / --- \\      ",
        "     ( |   | )     ",
        "   \033[33m|\033[0m\\\\_)__(_/\033[33m/|\033[0m    ",
        "  \033[33m<__)\033[0m------\033[33m(__>\033[0m   ",
};
#define KFETCH_LOGO_LINES (sizeof(logo_lines) / sizeof(logo_lines[0]))

/* -------- build output -------- */

void kfetch_build_output_locked(void)
{
    char hostname[65], separator[65];
    size_t pos = 0, hlen;
    char info[8][128];
    int info_count = 0;
    int i;
    int mask = kfetch_mask;

    const struct uts_namespace *uts = &init_uts_ns;
    const char *release = uts->name.release;

    struct sysinfo si;
    unsigned long total_mb, free_mb;
    unsigned long uptime_mins;
    unsigned long procs = 0;
    int nr_online, nr_total;

    char cpu_model[128] = "Unknown";

    /* Hostname */
    hlen = strscpy(hostname, uts->name.nodename, sizeof(hostname));
    memset(separator, '-', min(hlen, sizeof(separator) - 1));
    separator[hlen] = '\0';

    /* Mandatory hostname + separator */
    scnprintf(info[info_count++], sizeof(info[0]), "%s", hostname);
    scnprintf(info[info_count++], sizeof(info[0]), "%s", separator);

    /* CPU model name */
    struct device_node *root;
    const char *model;
    root = of_find_node_by_path("/");
    if (root) {
        if (!of_property_read_string(root, "model", &model))
            strscpy(cpu_model, model, sizeof(cpu_model));
        of_node_put(root);
    }


    /* Memory */
    si_meminfo(&si);
    total_mb = (si.totalram * si.mem_unit) >> 20;
    free_mb  = (si.freeram  * si.mem_unit) >> 20;

    /* CPUs */
    nr_online = num_online_cpus();
    nr_total  = num_present_cpus();

    /* Uptime */
    uptime_mins = ktime_get_boottime_seconds() / 60;

    /* Process count */
    rcu_read_lock();
    {
        struct task_struct *p;
        for_each_process(p)
            if (thread_group_leader(p))
                procs++;
    }
    rcu_read_unlock();

    /* Info lines according to mask */
    if (mask & KFETCH_RELEASE)
        scnprintf(info[info_count++], sizeof(info[0]),
                  "\033[33mKernel:\033[0m  %s", release);

    if (mask & KFETCH_CPU_MODEL)
        scnprintf(info[info_count++], sizeof(info[0]),
                  "\033[33mCPU:\033[0m     %s", cpu_model);

    if (mask & KFETCH_NUM_CPUS)
        scnprintf(info[info_count++], sizeof(info[0]),
                  "\033[33mCPUs:\033[0m    %d / %d", nr_online, nr_total);

    if (mask & KFETCH_MEM)
        scnprintf(info[info_count++], sizeof(info[0]),
                  "\033[33mMem:\033[0m     %lu MB / %lu MB", free_mb, total_mb);

    if (mask & KFETCH_NUM_PROCS)
        scnprintf(info[info_count++], sizeof(info[0]),
                  "\033[33mProcs:\033[0m   %lu", procs);

    if (mask & KFETCH_UPTIME)
        scnprintf(info[info_count++], sizeof(info[0]),
                  "\033[33mUptime:\033[0m  %lu mins", uptime_mins);

    /* Build final buffer */
    memset(kfetch_buf, 0, KFETCH_BUF_SIZE);
    pos = 0;

    {
        int lines = max((int)KFETCH_LOGO_LINES, info_count);

        for (i = 0; i < lines && pos < KFETCH_BUF_SIZE - 1; i++) {
            const char *lg = logo_lines[i];

            pos += scnprintf(kfetch_buf + pos, KFETCH_BUF_SIZE - pos, "%s", lg);

            if (i < info_count)
                pos += scnprintf(kfetch_buf + pos, KFETCH_BUF_SIZE - pos,
                                 " %s\n", info[i]);
            else
                pos += scnprintf(kfetch_buf + pos, KFETCH_BUF_SIZE - pos, "\n");
        }
    }

    kfetch_len = pos;
}

/* -------- file operations -------- */

static ssize_t kfetch_read(struct file *filp,
                           char __user *buffer,
                           size_t length, 
                           loff_t *offset)
{
    ssize_t ret;

    mutex_lock(&kfetch_lock);

    if (*offset == 0)
        kfetch_build_output_locked();


    if (copy_to_user(buffer, kfetch_buf + *offset, length)) {
        mutex_unlock(&kfetch_lock);
        return -EFAULT;
    }

    *offset += length;
    ret = length;

    mutex_unlock(&kfetch_lock);
    return ret;
}

static ssize_t kfetch_write(struct file *filp,
                            const char __user *buffer,
                            size_t length,
                            loff_t *offset)
{
    int mask_info;

    if (copy_from_user(&mask_info, buffer, sizeof(int))) {
        pr_alert("Failed to copy data from user");
        return 0;
    }

    mutex_lock(&kfetch_lock);
    kfetch_mask = mask_info & KFETCH_FULL_INFO;
    mutex_unlock(&kfetch_lock);

    return sizeof(int);
}

static int kfetch_open(struct inode *inode, struct file *file)
{
    return 0;
}

static int kfetch_release(struct inode *inode, struct file *file)
{
    return 0;
}

static const struct file_operations kfetch_fops = {
    .owner   = THIS_MODULE,
    .read    = kfetch_read,
    .write   = kfetch_write,
    .open    = kfetch_open,
    .release = kfetch_release,
};

/* -------- module init/exit -------- */

static int __init kfetch_init(void)
{
    int ret;

    ret = alloc_chrdev_region(&kfetch_dev, 0, 1, DEV_NAME);
    if (ret)
        return ret;

    cdev_init(&kfetch_cdev, &kfetch_fops);
    cdev_add(&kfetch_cdev, kfetch_dev, 1);

    kfetch_class = class_create(DEV_NAME);
    device_create(kfetch_class, NULL, kfetch_dev, NULL, DEV_NAME);

    kfetch_buf = kmalloc(KFETCH_BUF_SIZE, GFP_KERNEL);

    return 0;
}

static void __exit kfetch_exit(void)
{
    kfree(kfetch_buf);
    device_destroy(kfetch_class, kfetch_dev);
    class_destroy(kfetch_class);
    cdev_del(&kfetch_cdev);
    unregister_chrdev_region(kfetch_dev, 1);
}

module_init(kfetch_init);
module_exit(kfetch_exit);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("kfetch module");
MODULE_AUTHOR("314551054");
