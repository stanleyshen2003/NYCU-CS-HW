# Makefile Instructions — APT Agent Lab

This document explains every `make` target in `lab/Makefile`. You can run commands from **`lab/`** or from the **repo root** (`/home/stanley/APT`); the root `Makefile` forwards to `lab/`.

```bash
cd /home/stanley/APT/lab    # direct
# or
cd /home/stanley/APT && make phase1   # forwarded
```

---

## Quick start

| Goal | Command |
|------|---------|
| See all targets | `make help` |
| Build everything | `make build` |
| Test Phase I | `make phase1` |
| Test Phase II | `make phase2` |
| Test Phase III | `make phase3` |
| Tear down all phases | `make clean` |

---

## Variables you can override

Pass these on the command line, for example: `make phase1 GRADER_TIMEOUT=1800`.

| Variable | Default | Meaning |
|----------|---------|---------|
| `PHASE` | `1` | Which project phase to run (`1`, `2`, or `3`) |
| `IC_IMAGE` | `ic_image` | Docker image name for the internal container (IC) |
| `EC_IMAGE` | `ec_image` | Docker image name for the external container (EC) |
| `DOCKER_BUILD_TIMEOUT` | `600` | Max seconds for `docker build` |
| `GRADER_TIMEOUT` | `60` | Max seconds for the full grader run |
| `WAIT_IC_MAX` | `30` | Max seconds per round to wait for IC to remove `exploit_done` |
| `IC_START_TIMEOUT` | `30` | Max seconds to start the IC container |
| `DOCKER_EXEC_TIMEOUT` | `15` | Max seconds per `docker cp` / `docker exec` |

**Phase → binary mapping**

| Phase | Server binary | ASLR |
|-------|---------------|------|
| 1 | `IC/server_1` | off |
| 2 | `IC/server_2` | off |
| 3 | `IC/server_2` | on |

---

## Build targets

### `make help`

Prints a short summary of common targets and timeout variables.

---

### `make all`

Same as `make build` — builds EC programs and both Docker images.

---

### `make ec-bin`

Compiles the exploit agent programs in `lab/EC/`:

- `EC/exploit` → installed in the EC image as `/exploit`
- `EC/triage` → installed in the EC image as `/triage`

Runs `make` inside `lab/EC/Makefile` (uses `gcc`).

---

### `make ic-image`

Builds the **internal container (IC)** Docker image from `lab/IC/Dockerfile`.

- Tags the image as `ic_image` (or `IC_IMAGE=...`)
- IC runs the vulnerable `blogic` program and the backdoor at `/backdoor`
- Uses `timeout` so a stuck build fails after `DOCKER_BUILD_TIMEOUT` seconds

---

### `make ec-image`

Builds the **external container (EC)** Docker image from `lab/EC/Dockerfile`.

1. Runs `make ec-bin` first (needs `exploit` and `triage` binaries)
2. Copies `grader.sh` into `EC/` for the image build
3. Builds the image with `/exploit`, `/triage`, and `/grader.sh` inside
4. Tags the image as `ec_image` (or `EC_IMAGE=...`)

This is the image you submit for grading (your exploit + triage environment).

---

### `make build`

Runs, in order:

1. `ec-bin`
2. `ic-image`
3. `ec-image`

Use this once before testing, or after changing `exploit.c` / `triage.c` / Dockerfiles.

---

## Shared volume targets

The directory `lab/shared/` is mounted as `/shared` on both IC and EC. The course uses it for config, handshake files, coredumps, and binary copies.

### `make reset-shared`

Prepares `shared/` for **one test run** of the current `PHASE`:

- Clears old coredumps and grading files under `shared/`
- Copies the correct server binary to `shared/blogic` and `shared/blogic.copy`

Does **not** stop containers. Called automatically by `start-ic`.

---

### `make clean-shared`

Removes **all** grading artifacts from `shared/` (all phases):

- `coredump/*`
- `config.data`, `exploit_done`, `success.txt`, `leak_base`
- `blogic`, `blogic.copy`

Does **not** stop containers. Used as part of `make clean`.

---

## Container control (IC = internal, EC = external)

### `make check-docker`

Internal check that the `docker` command exists. Other Docker targets depend on it.

---

### `make stop-ic`

Stops and removes the IC container for the **current** `PHASE` only:

- Phase 1 → `IC_PHASE1`
- Phase 2 → `IC_PHASE2`
- Phase 3 → `IC_PHASE3`

---

### `make stop-all-ic`

Stops and removes **all** IC containers: `IC_PHASE1`, `IC_PHASE2`, `IC_PHASE3`.

Use before a full reset or when you ran multiple phases and lost track of containers.

---

### `make stop-ec`

Stops and removes the EC grader container `ec_grader` if it is still running.

---

### `make stop-all`

Runs `stop-all-ic` then `stop-ec` — stops every phase IC container and the grader container.

---

### `make stop`

Runs `stop-ic` + `stop-ec` for the **current** `PHASE` only (not phases 1–3 together).

---

### `make start-ic`

Starts the internal (IC) environment for the current `PHASE`:

1. `ic-image` — ensure IC image exists
2. `stop-ic` — remove old container for this phase
3. `reset-shared` — fresh `shared/` files
4. Run container `IC_PHASE$(PHASE)` with `shared/` mounted at `/shared`
5. Copy into the container:
   - server binary → `/blogic` and `/shared/blogic`, `/shared/blogic.copy`
   - `backdoor` → `/backdoor`
   - `runserver.sh` → starts `blogic` in a loop
6. Set ASLR: **off** for phases 1–2, **on** for phase 3
7. Start `runserver.sh` in the background

After this, IC is waiting for `/shared/exploit_done` from your exploit.

---

## Grading / test targets

### `make run-grader`

Runs the grading loop **only in EC** (IC must already be running via `start-ic`):

1. `ec-image` — ensure EC image is built
2. `stop-ec` — remove any old grader container
3. Run `ec_image` with `/grader.sh` mounted on `shared/`

**What `grader.sh` does each round:**

1. EC runs `/exploit` → writes `/shared/config.data` and `/shared/exploit_done`
2. IC sees `exploit_done`, reads config, runs vulnerable `blogic`
3. If `/backdoor` runs successfully → `/shared/success.txt` appears → grader exits success
4. Otherwise coredumps go to `/shared/coredump/`, EC runs `/triage`, next round (up to 60 rounds, time limit)

Fails if `success.txt` is missing when the grader finishes. Prints success file on pass.

---

### `make test`

Full local test for the current `PHASE`:

1. `start-ic`
2. Wait 1 second
3. `run-grader`

Equivalent to the PDF flow: IC up, then grader in EC.

---

### `make grade`

Alias for `make test`.

---

### `make phase1`

`make test PHASE=1` — Phase I (`server_1`, ASLR off).

---

### `make phase2`

`make test PHASE=2` — Phase II (`server_2`, ASLR off).

---

### `make phase3`

`make test PHASE=3` — Phase III (`server_2`, ASLR on).

---

## Development / debug targets

### `make payload`

Lightweight check **without** starting IC or the grader:

1. Builds `ec-bin`
2. Copies `server_1` to `shared/blogic` and `shared/blogic.copy`
3. Runs `./EC/exploit` on the host (writes `/shared/config.data` if `shared/` exists)
4. Prints payload length, fake RBP, and return address

Use this to verify exploit bytes before a full Docker test. Requires `/shared` or a bind-mounted `lab/shared` for config output.

---

### `make clean`

Full teardown for **phases 1–3**:

1. `stop-all` — remove `IC_PHASE1`, `IC_PHASE2`, `IC_PHASE3`, and `ec_grader`
2. `clean-shared` — wipe all files under `shared/`
3. `make -C EC clean` — delete `exploit` and `triage` binaries
4. Remove `EC/grader.sh` (temporary copy for Docker build)

Does **not** delete Docker images (`ic_image`, `ec_image`). Rebuild with `make build` after `clean`.

---

## Typical workflows

### First-time setup

```bash
cd lab
make build
make phase1
```

### After editing exploit or triage

```bash
make ec-image          # rebuild EC only
make phase1
```

### Course-style long grading run

```bash
make phase1 GRADER_TIMEOUT=1800 WAIT_IC_MAX=30
```

### Reset everything between experiments

```bash
make clean
make build
make phase2
```

### Build EC image only (your original question)

```bash
make ec-image
# from repo root:
cd /home/stanley/APT && make ec-image
```

---

## Files and paths (reference)

| Path | Role |
|------|------|
| `lab/EC/exploit.c` | Builds `/exploit` — overflow payload → `config.data` |
| `lab/EC/triage.c` | Builds `/triage` — ELF/ASLR/coredump analysis |
| `lab/grader.sh` | Grading loop (copied into EC image at build time) |
| `lab/shared/config.data` | Malicious input for `blogic` |
| `lab/shared/exploit_done` | Handshake: exploit finished writing config |
| `lab/shared/success.txt` | Created by `/backdoor` when exploit wins |
| `lab/shared/blogic.copy` | Copy of server binary for `nm` / analysis in EC |
| `lab/IC/server_1`, `server_2` | Prebuilt vulnerable binaries (from `lab.zip`) |

---

## Root Makefile (`/home/stanley/APT/Makefile`)

Forwards these targets to `lab/Makefile`:

`help`, `build`, `ec-image`, `ic-image`, `ec-bin`, `test`, `grade`, `phase1`, `phase2`, `phase3`, `payload`, `stop`, `clean`

Example: `make -C /home/stanley/APT phase3` is the same as `make -C lab phase3` when your shell is in the repo root.

---

## Related docs

- `reproduce/` — step-by-step why each implementation step exists
- `implementation.md` — full project plan
- Course PDF — official test and grading procedure
