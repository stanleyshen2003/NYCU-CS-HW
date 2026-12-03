# Step 7 — Debugging notes (pitfalls)

## 1. Wrong `user_input` symbol from `nm`

```bash
# BAD — matches _GLOBAL__sub_I_user_input
nm | grep user_input

# GOOD
nm -n server_1 | awk '$3=="user_input"{print $1}'
```

Wrong fake RBP → `leave` jumps to garbage → `SIGSEGV (si_addr=NULL)`.

## 2. Missing fake RBP

Padding RBP with `0x41` breaks `leave`. Use BSS pivot `user_input + 96`.

## 3. Embedded null bytes in addresses

`0x401415` → bytes `15 14 40 00 00 00 00 00`

`std::string` in `parse_config` **keeps** nulls; `size()` is still 512 if the file contains 512 bytes. Do not use `strcpy` on the parsed value.

## 4. `user_input_len` must be large enough

Length comes from entire value after `=`. Write **512 bytes** with `fwrite`, not `fprintf` with `%s` (stops at null).

## 5. Backdoor path

| Environment | Path |
|-------------|------|
| `docker.sh` | `/backdoor` |
| Spec / implementation.md | `/shared/backdoor` |

Exploit should check `access()` and prefer existing path.

## 6. `exploit_done` handshake

Server blocks until `/shared/exploit_done` exists. For manual test after editing config:

```bash
touch /shared/exploit_done
./blogic
```

## 7. Null-terminate the command in `user_input`

`parse_config` uses `memcpy` without adding `'\0'`. If the payload has no null after `/backdoor`, `system(user_input)` reads past the command into padding and can crash inside `do_system`.

Fix: `payload[cmd_len] = '\0';` before padding.

## 8. Stack alignment for `system()`

Jumping to `execute_task` at `0x401415` runs `push %rbp` on a misaligned stack → crash inside `system()` even with a correct command string.

Fix: return to **`execute_task + 5`** (`0x40141a`, `mov %rbp,%rsp`) — use `nm` symbol address **+ 5**.

## 9. Recompile vs lab binaries

**Always exploit `server_1`/`server_2` from lab.zip.** Local `g++` produces different addresses (e.g. `0x401435` vs `0x401415`).
