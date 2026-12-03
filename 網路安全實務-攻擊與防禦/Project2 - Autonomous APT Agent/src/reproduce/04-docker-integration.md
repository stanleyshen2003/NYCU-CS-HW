# Step 4 — Docker integration (EC image)

## Original `lab/EC/Dockerfile` (from lab.zip)

- Ubuntu 24.04 + gcc, gdb, binutils, pwntools venv
- `CMD ["/bin/bash"]` — no exploit installed

## What we change

Append to Dockerfile (per `lab/EC/readme.txt`):

```dockerfile
COPY exploit /exploit
COPY triage /triage
RUN chmod +x /exploit /triage
```

Build flow:

```bash
cd lab/EC
make
docker build -t ec_base -f Dockerfile .    # if using two-stage: base then final
# Or single Dockerfile that COPYs after make
docker build -t my_ec .
```

`grader.sh` is copied into the image at submit time by course staff; locally you can:

```bash
cp ../grader.sh .
# add: COPY grader.sh /grader.sh && CMD ["/grader.sh"]
```

## IC container (reference)

`lab/docker.sh` for manual testing:

- Phase 1: `server_1`, ASLR off
- Phase 2: `server_2`, ASLR off  
- Phase 3: `server_2`, ASLR on (`randomize_va_space=2`)

Copies binary to `/shared/blogic` and backdoor to `/backdoor`.

## Why the next step is local test (Step 5)

Before Docker, verify payload bytes (fake RBP `0x4043a0`, RIP `0x401415`) with `xxd` and a single run of `server_1` against `/shared`.
