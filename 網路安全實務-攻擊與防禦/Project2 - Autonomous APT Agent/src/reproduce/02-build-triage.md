# Step 2 — Build `/triage` (binary analysis tool)

## What we add

- `lab/EC/triage.c` — prints ELF type (PIE or not), ASLR sysctl, stack NX, lists `/shared/coredump/`
- `lab/EC/Makefile` — builds `triage` and later `exploit`

## Why triage exists

The exploit container runs `/triage` after each failed round (`grader.sh`). It answers:

| Check | Source | Affects exploit strategy |
|-------|--------|-------------------------|
| PIE? | ELF `e_type == ET_DYN` | Need base + symbol offset |
| ASLR? | `/proc/sys/kernel/randomize_va_space` | Need leak or coredump |
| Stack NX? | `PT_GNU_STACK` | ret2libc vs shellcode |
| Coredumps? | `/shared/coredump/*.core` | Recover PIE base via gdb |

## Key implementation choices

- Target binary path: `/shared/blogic` (IC copies server there via `docker.sh`)
- Use `readelf`-style logic in C (`Elf64_Ehdr`, program headers)
- Keep output human-readable for debugging logs

## Build

```bash
cd lab/EC
make triage
./triage   # run inside EC container with /shared mounted
```

## Why the next step is exploit (Step 3)

Triage only **observes**. The grader success condition is `/shared/success.txt`, which requires `/exploit` to craft a valid `config.data` payload. Analysis from Step 1 gives offset `104` and symbol addresses; triage refines strategy when Phase III fails.
