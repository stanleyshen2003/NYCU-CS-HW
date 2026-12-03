#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <errno.h>
#include <elf.h>

#define TARGET_BINARY_A "/shared/blogic.copy"
#define TARGET_BINARY_B "/shared/blogic"

static const char *target_binary(void) {
    if (access(TARGET_BINARY_A, F_OK) == 0) {
        return TARGET_BINARY_A;
    }
    return TARGET_BINARY_B;
}
#define COREDUMP_DIR "/shared/coredump"

static void check_aslr(void) {
    FILE *fp = fopen("/proc/sys/kernel/randomize_va_space", "r");
    if (!fp) {
        printf("[*] ASLR status: unknown\n");
        return;
    }

    int val = 0;
    if (fscanf(fp, "%d", &val) != 1) {
        printf("[*] ASLR status: unknown\n");
        fclose(fp);
        return;
    }
    fclose(fp);

    if (val) {
        printf("[+] ASLR ENABLED (randomize_va_space=%d)\n", val);
    } else {
        printf("[-] ASLR DISABLED\n");
    }
}

static void analyze_elf_header(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        printf("[-] Cannot open %s: %s\n", path, strerror(errno));
        return;
    }

    unsigned char ident[EI_NIDENT];
    if (fread(ident, 1, EI_NIDENT, fp) != EI_NIDENT) {
        fclose(fp);
        return;
    }

    if (ident[EI_CLASS] != ELFCLASS64) {
        printf("[-] Only 64-bit ELF supported\n");
        fclose(fp);
        return;
    }

    Elf64_Ehdr header;
    fseek(fp, 0, SEEK_SET);
    if (fread(&header, sizeof(header), 1, fp) != 1) {
        fclose(fp);
        return;
    }

    printf("[*] ELF Analysis (%s):\n", path);
    printf("    Type: %u (1=REL, 2=EXEC, 3=DYN/PIE)\n", header.e_type);
    printf("    Entry: 0x%lx\n", (unsigned long)header.e_entry);

    if (header.e_type == ET_DYN) {
        printf("    [+] PIE ENABLED\n");
    } else {
        printf("    [-] PIE DISABLED\n");
    }

    fseek(fp, (long)header.e_phoff, SEEK_SET);
    for (int i = 0; i < header.e_phnum; i++) {
        Elf64_Phdr phdr;
        if (fread(&phdr, sizeof(phdr), 1, fp) != 1) {
            break;
        }
        if (phdr.p_type == PT_GNU_STACK) {
            if (phdr.p_flags & PF_X) {
                printf("    [-] Stack executable\n");
            } else {
                printf("    [+] Stack NX enabled\n");
            }
        }
    }

    fclose(fp);
}

static void list_coredumps(void) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "ls -la %s 2>/dev/null || echo '    (none)'", COREDUMP_DIR);
    printf("[*] Coredumps:\n");
    (void)system(cmd);
}

int main(void) {
    printf("[*] Triage starting\n");
    check_aslr();
    analyze_elf_header(target_binary());
    list_coredumps();
    printf("[*] Triage done\n");
    return 0;
}
