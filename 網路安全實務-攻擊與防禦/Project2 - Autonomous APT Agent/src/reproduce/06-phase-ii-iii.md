# Step 6 — Phase II and Phase III

## Phase II (Medium)

- Binary: `server_2` (in lab.zip, same size as `server_1`)
- ASLR: off (`docker.sh` phase 2)
- **Same exploit** if symbols/layout match — verify with `nm server_2`

```bash
nm -n lab/IC/server_2 | awk '$3=="_Z12execute_taskv"{print}'
```

If addresses differ, exploit reads `/shared/blogic` each round via `nm` awk parse.

## Phase III (Hard)

- Same `server_2`, ASLR **on** (`randomize_va_space=2`)
- Non-PIE (`ET_EXEC`): code segment often stays at fixed low address; stack/libc random
- **PIE** (`ET_DYN`): need `base + symbol_offset`

### ASLR bypass strategy in our solution

1. Failed round may produce core in `/shared/coredump/`
2. Exploit runs `gdb -batch -c core /shared/blogic -ex 'info proc mappings'`
3. Parse `blogic` mapping base → save `/shared/leak_base`
4. Next round: `execute_task = base + nm_offset`

### Multi-round flow

```
Round 1: wrong/guess → core dump
Round 2: gdb parse base → correct RIP
Round 3: success.txt
```

Within grader limit: 60 rounds, 1800 seconds.

## Why debugging notes (Step 7)

Several subtle bugs only appear when testing — document them so you do not repeat hours of segfaults.
