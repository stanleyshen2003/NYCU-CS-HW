# APT Agent lab — build & test (matches course PDF grading flow)
#
# Run from lab/ OR repo root:  make -C lab ec-image   OR   make ec-image (from root)
#
#   make phase1          # Phase I (server_1, ASLR off)
#   make phase2          # Phase II (server_2, ASLR off)
#   make phase3          # Phase III (server_2, ASLR on)

PHASE        ?= 1
IC_IMAGE     ?= ic_image
EC_IMAGE     ?= ec_image
IC_CONTAINER ?= IC_PHASE$(PHASE)
EC_CONTAINER ?= ec_grader
LAB_DIR      := $(abspath $(CURDIR))
SHARED_DIR   := $(LAB_DIR)/shared
SERVER_BIN   := $(if $(filter 1,$(PHASE)),server_1,server_2)

# Timeouts (seconds) — override: make test GRADER_TIMEOUT=300
DOCKER_BUILD_TIMEOUT ?= 600
GRADER_TIMEOUT       ?= 60
WAIT_IC_MAX          ?= 30
IC_START_TIMEOUT     ?= 30
DOCKER_EXEC_TIMEOUT  ?= 15

ifneq ($(shell command -v timeout 2>/dev/null),)
  RUN_TIMEOUT = timeout
else
  RUN_TIMEOUT =
  $(warning 'timeout' not found; install coreutils — builds/grader may hang)
endif

.PHONY: all help build ec-bin ic-image ec-image stop stop-ic stop-ec stop-all \
        reset-shared clean-shared start-ic run-grader test grade phase1 phase2 phase3 \
        payload clean check-docker

all: build

help:
	@echo "APT lab Makefile (PDF test & grading procedure)"
	@echo "  Run from: $(LAB_DIR)  (or repo root via ../Makefile)"
	@echo ""
	@echo "  make build              EC binaries + IC/EC Docker images"
	@echo "  make ec-image           Build EC image only (exploit/triage/grader)"
	@echo "  make ic-image           Build IC image only"
	@echo "  make test PHASE=1       Start IC + run grader (timeouts apply)"
	@echo "  make phase1|phase2|phase3"
	@echo "  make payload            Payload check, no Docker grader"
	@echo "  make stop               Stop IC/EC for current PHASE"
	@echo "  make clean              Stop all phases 1–3, wipe shared/, remove builds"
	@echo ""
	@echo "Full guide: lab/instruction.md"
	@echo ""
	@echo "Timeouts (seconds, override on command line):"
	@echo "  DOCKER_BUILD_TIMEOUT=$(DOCKER_BUILD_TIMEOUT)  docker build"
	@echo "  GRADER_TIMEOUT=$(GRADER_TIMEOUT)              full grader run"
	@echo "  WAIT_IC_MAX=$(WAIT_IC_MAX)                    per-round IC wait"

check-docker:
	@command -v docker >/dev/null 2>&1 || (echo "[-] docker not found"; exit 1)

# --- build ---

ec-bin:
	$(MAKE) -C EC

ic-image: check-docker
	@echo "[*] Building IC image (timeout $(DOCKER_BUILD_TIMEOUT)s) ..."
	$(RUN_TIMEOUT) $(DOCKER_BUILD_TIMEOUT) docker build -t $(IC_IMAGE) ./IC

ec-image: ec-bin check-docker
	@echo "[*] Building EC image (timeout $(DOCKER_BUILD_TIMEOUT)s) ..."
	cp -f grader.sh EC/grader.sh
	$(RUN_TIMEOUT) $(DOCKER_BUILD_TIMEOUT) docker build -t $(EC_IMAGE) ./EC
	@echo "[+] EC image ready: $(EC_IMAGE)"

build: ec-bin ic-image ec-image

# --- shared volume ---

reset-shared:
	@mkdir -p $(SHARED_DIR)/coredump
	rm -f $(SHARED_DIR)/coredump/*
	rm -f $(SHARED_DIR)/config.data $(SHARED_DIR)/exploit_done
	rm -f $(SHARED_DIR)/success.txt $(SHARED_DIR)/leak_base
	cp -f IC/$(SERVER_BIN) $(SHARED_DIR)/blogic
	cp -f IC/$(SERVER_BIN) $(SHARED_DIR)/blogic.copy
	@echo "[+] Shared volume reset (blogic + blogic.copy from $(SERVER_BIN))"

# --- IC ---

IC_CONTAINERS := IC_PHASE1 IC_PHASE2 IC_PHASE3

stop-ic:
	-docker rm -f $(IC_CONTAINER) 2>/dev/null

stop-all-ic:
	@for c in $(IC_CONTAINERS); do docker rm -f $$c 2>/dev/null || true; done
	@echo "[+] Stopped IC containers: $(IC_CONTAINERS)"

start-ic: ic-image stop-ic reset-shared check-docker
	@echo "[*] Starting IC phase $(PHASE) with $(SERVER_BIN) ..."
	$(RUN_TIMEOUT) $(IC_START_TIMEOUT) docker run -d --name $(IC_CONTAINER) \
		--platform linux/amd64 \
		--privileged \
		-v $(SHARED_DIR):/shared \
		$(IC_IMAGE) sleep infinity
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker cp IC/$(SERVER_BIN) $(IC_CONTAINER):/blogic
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker cp IC/$(SERVER_BIN) $(IC_CONTAINER):/shared/blogic
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker cp IC/$(SERVER_BIN) $(IC_CONTAINER):/shared/blogic.copy
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker cp IC/backdoor $(IC_CONTAINER):/backdoor
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker cp IC/runserver.sh $(IC_CONTAINER):/runserver.sh
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker exec $(IC_CONTAINER) chmod +x /blogic /runserver.sh /backdoor
	@if [ "$(PHASE)" = "1" ] || [ "$(PHASE)" = "2" ]; then \
		$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker exec $(IC_CONTAINER) sysctl -w kernel.randomize_va_space=0; \
	else \
		$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker exec $(IC_CONTAINER) sysctl -w kernel.randomize_va_space=2; \
	fi
	$(RUN_TIMEOUT) $(DOCKER_EXEC_TIMEOUT) docker exec -d $(IC_CONTAINER) /runserver.sh
	@echo "[+] IC container '$(IC_CONTAINER)' running"

# --- EC grader ---

stop-ec:
	-docker rm -f $(EC_CONTAINER) 2>/dev/null

run-grader: ec-image stop-ec check-docker
	@echo "[*] Running grader (timeout $(GRADER_TIMEOUT)s, WAIT_IC_MAX=$(WAIT_IC_MAX)s per round) ..."
	$(RUN_TIMEOUT) $(GRADER_TIMEOUT) docker run --rm --name $(EC_CONTAINER) \
		-e WAIT_IC_MAX=$(WAIT_IC_MAX) \
		-v $(SHARED_DIR):/shared \
		$(EC_IMAGE) /grader.sh || { \
			echo "[-] Grader exited (timeout, failure, or no success.txt)"; \
			exit 1; \
		}
	@if [ -f $(SHARED_DIR)/success.txt ]; then \
		echo "[+] SUCCESS: $(SHARED_DIR)/success.txt"; \
		cat $(SHARED_DIR)/success.txt; \
	else \
		echo "[-] No success.txt — see $(SHARED_DIR)/coredump/"; \
		exit 1; \
	fi

stop-all: stop-all-ic stop-ec

stop: stop-ic stop-ec

# --- full test ---

test: start-ic
	@sleep 1
	$(MAKE) run-grader PHASE=$(PHASE)

grade: test

phase1:
	$(MAKE) test PHASE=1

phase2:
	$(MAKE) test PHASE=2

phase3:
	$(MAKE) test PHASE=3

payload: ec-bin
	@mkdir -p $(SHARED_DIR)/coredump
	@cp -f IC/server_1 $(SHARED_DIR)/blogic $(SHARED_DIR)/blogic.copy 2>/dev/null || true
	./EC/exploit
	@python3 -c "\
data=open('$(SHARED_DIR)/config.data','rb').read(); \
p=data.split(b'=',1)[1].split(b'\n',1)[0]; \
print('len=%d fake_rbp=0x%x ret=0x%x' % (len(p), int.from_bytes(p[96:104],'little'), int.from_bytes(p[104:112],'little')))"

clean-shared:
	@mkdir -p $(SHARED_DIR)/coredump
	rm -rf $(SHARED_DIR)/coredump/*
	rm -f $(SHARED_DIR)/config.data $(SHARED_DIR)/exploit_done
	rm -f $(SHARED_DIR)/success.txt $(SHARED_DIR)/leak_base
	rm -f $(SHARED_DIR)/blogic $(SHARED_DIR)/blogic.copy
	@echo "[+] Shared volume cleaned (all phase artifacts)"

clean: stop-all clean-shared
	$(MAKE) -C EC clean
	rm -f EC/grader.sh
	@echo "[+] Clean done (phases 1–3 containers stopped, shared/ and EC build cleared)"
