# Reproduction Guide — Autonomous APT Agent Homework

This folder documents **every step** taken to implement the homework, in order, with **why** each step leads to the next.

## How to use this guide

1. Start from the git baseline (pristine `lab.zip`):
   ```bash
   cd /home/stanley/APT
   git checkout master
   git log --oneline   # first commit = baseline only
   ```
2. Read the step files in numeric order (`00` → `08`).
3. After each step, you can match the git commit with the same theme:
   ```bash
   git log --oneline
   ```

## Git history map

| Commit | Step file | What was added (vs lab.zip) |
|--------|-----------|------------------------------|
| `22d312d` | — | Baseline only: `lab/`, `lab.zip`, `implementation.md`, `.gitignore` |
| *(following commits)* | `00`–`08` | See each step file |

## What came from lab.zip (unchanged)

- `lab/IC/server.cpp`, `server_1`, `server_2`, `backdoor`, `runserver.sh`
- `lab/grader.sh`, `lab/docker.sh`
- `lab/EC/Dockerfile` (base image only), `lab/EC/readme.txt`
- `lab/shared/config.data`

## What we add (solution)

- `lab/EC/triage.c`, `lab/EC/exploit.c`, `lab/EC/Makefile`
- `lab/EC/Dockerfile` — extended to install `/exploit` and `/triage`
- `reproduce/` — this documentation
- `test_local.sh` — optional local smoke test

## Step index

| Step | File | Summary |
|------|------|---------|
| 0 | [00-reset-and-git.md](00-reset-and-git.md) | Restore clean lab, init git |
| 1 | [01-analyze-vulnerability.md](01-analyze-vulnerability.md) | Read server source & binaries |
| 2 | [02-build-triage.md](02-build-triage.md) | ELF / ASLR / stack triage tool |
| 3 | [03-build-exploit.md](03-build-exploit.md) | Buffer overflow exploit |
| 4 | [04-docker-integration.md](04-docker-integration.md) | EC Dockerfile + grader paths |
| 5 | [05-local-test.md](05-local-test.md) | Verify payload on host |
| 6 | [06-phase-ii-iii.md](06-phase-ii-iii.md) | Harder phases (ASLR / PIE) |
| 7 | [07-debugging-notes.md](07-debugging-notes.md) | Pitfalls (fake RBP, null bytes) |
| 8 | [08-full-workflow.md](08-full-workflow.md) | End-to-end docker grading |
