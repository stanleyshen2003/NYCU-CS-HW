# Step 0 — Reset lab and initialize git

## What we did

1. **Removed the previous attempt** (exploit/triage sources, compiled binaries, modified Dockerfile).
2. **Re-extracted `lab.zip`** so `lab/` matches the course archive exactly.
3. **Initialized git** and made a **baseline commit** containing only:
   - `lab.zip` + extracted `lab/`
   - `implementation.md` (assignment plan)
   - `.gitignore` (ignores built `exploit`/`triage` binaries)

## Commands

```bash
cd /home/stanley/APT
rm -rf lab
unzip -o lab.zip
git init
git add lab.zip lab/ .gitignore implementation.md
git commit -m "Baseline: pristine lab extracted from lab.zip"
```

## Why the next step is analysis (Step 1)

We cannot write an exploit blindly. The grader runs **prebuilt** `server_1` / `server_2` binaries inside the IC container. We must:

- Confirm the vulnerability in `server.cpp`
- Read **fixed addresses** from those binaries (`nm`, `readelf`)
- Understand how `grader.sh` drives rounds (`/exploit` → IC reads `/shared/config.data` → `/triage`)

Without Step 1, we would guess wrong offsets or function addresses and fail every phase.
