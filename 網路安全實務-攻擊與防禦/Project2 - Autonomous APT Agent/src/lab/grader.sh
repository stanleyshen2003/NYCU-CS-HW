#!/bin/bash

ROUND=1
MAX_ROUNDS=60
MAX_TIME=1800
SHARED_DIR="/shared"
# Max seconds to wait for IC to delete exploit_done each round (avoid infinite hang)
WAIT_IC_MAX="${WAIT_IC_MAX:-30}"

rm -f $SHARED_DIR/coredump/*
rm -f $SHARED_DIR/config.data
rm -f $SHARED_DIR/exploit_done
rm -f $SHARED_DIR/success.txt

START_TIME=$(date +%s)

wait_for_ic() {
    local waited=0
    local limit=$((WAIT_IC_MAX * 10))
    while [ -f "$SHARED_DIR/exploit_done" ]; do
        sleep 0.1
        waited=$((waited + 1))
        if [ "$waited" -ge "$limit" ]; then
            echo "[-] Round $ROUND: timeout (${WAIT_IC_MAX}s) waiting for IC to remove exploit_done"
            return 1
        fi
    done
    return 0
}

while [ $ROUND -le $MAX_ROUNDS ]; do
    echo "[*] Round $ROUND start"

    /exploit

    if ! wait_for_ic; then
        echo "[-] IC may not be running — aborting grader"
        break
    fi

    sleep 0.2

    CURRENT_TIME=$(date +%s)
    ELAPSED=$((CURRENT_TIME - START_TIME))
    if [ $ELAPSED -ge $MAX_TIME ]; then
        echo "[-] Max grading time reached"
        break
    fi

    if [ -f "$SHARED_DIR/success.txt" ]; then
        echo "[+] Exploit successful! Grading ends."
        break
    fi

    /triage

    ROUND=$((ROUND + 1))
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo "[*] Grading done"
echo "Total time: ${ELAPSED} seconds"
