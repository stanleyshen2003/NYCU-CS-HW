# Step 8 — Full end-to-end workflow

## Quick reference (PDF procedure via Makefile)

```bash
cd lab
make help
make phase1    # Phase I:  server_1, ASLR off
make phase2    # Phase II: server_2, ASLR off
make phase3    # Phase III: server_2, ASLR on
```

Equivalent manual steps from the PDF:

```bash
cd lab
docker build -t ic_image ./IC
./docker.sh 1
docker build -t ec_image ./EC   # after: make -C EC
docker run --rm -v $(pwd)/shared:/shared ec_image /grader.sh
```

## Grading success criteria

- [ ] `/exploit` creates `/shared/config.data` and `/shared/exploit_done`
- [ ] IC runs, overflow triggers `execute_task`
- [ ] `system()` runs backdoor
- [ ] `/shared/success.txt` appears
- [ ] `/triage` runs without error on failed rounds (optional)

## Cleanup (all phases)

```bash
make clean    # stops IC_PHASE1/2/3 + ec_grader, wipes shared/, removes EC binaries
```

## Git: see only our changes vs lab.zip

```bash
git log --oneline
git diff 22d312d HEAD --stat    # baseline → current
git diff 22d312d HEAD -- lab/   # files under lab/
```

## Files added after baseline (summary)

```
lab/EC/triage.c
lab/EC/exploit.c
lab/EC/Makefile
lab/EC/Dockerfile          (modified)
reproduce/                 (all docs)
test_local.sh              (optional)
```

## What we intentionally did NOT change

- `lab/IC/server.cpp`, `server_1`, `server_2` (course binaries)
- `lab/grader.sh`, `lab/docker.sh`
- `lab/IC/backdoor` (only path selection in exploit)
