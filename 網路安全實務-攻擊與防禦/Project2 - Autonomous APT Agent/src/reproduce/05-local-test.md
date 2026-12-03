# Step 5 — Local testing (without full Docker)

## Setup shared directory

```bash
sudo mkdir -p /shared/coredump
# or: mount --bind /tmp/apt_test /shared

cp lab/IC/server_1 /shared/blogic
cp lab/IC/backdoor /shared/backdoor
chmod +x /shared/blogic /shared/backdoor
```

## Build and run exploit

```bash
cd lab/EC
make
./exploit
xxd /shared/config.data | head -8   # verify 0x4043a0 at 0x60, 0x401415 at 0x68
```

## Simulate IC one shot

```bash
touch /shared/exploit_done   # skip wait loop, or run exploit first
/shared/blogic
cat /shared/success.txt
```

Expected: `Backdoor triggered` in `success.txt`.

**Note:** `server_1` from lab.zip may require `GLIBCXX_3.4.32` (Ubuntu 24.04). If host glibc is older, run the binary inside the EC/IC Docker image instead of directly on the host. Payload verification via `test_local.sh` does not need to execute the server.

## Optional script

`test_local.sh` at repo root automates compile + payload checks.

## Why Phase II/III notes come next (Step 6)

Phase I uses fixed addresses above. Phase II may use `server_2` (same layout in lab.zip). Phase III enables ASLR — may need PIE base from coredump + offset from `nm`.
