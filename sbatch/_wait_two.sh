#!/bin/bash
# Wait until BOTH jobs $1 and $2 are terminal. Print their final states.
J1="$1"; J2="$2"
term() { case "$1" in COMPLETED|FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) return 0;; *) return 1;; esac; }
for i in $(seq 1 600); do   # up to 10h
  S1=$(sacct -j "$J1" --format=State -nP 2>/dev/null | head -1 | tr -d ' ')
  S2=$(sacct -j "$J2" --format=State -nP 2>/dev/null | head -1 | tr -d ' ')
  if term "$S1" && term "$S2"; then echo "BOTH DONE: $J1=$S1 $J2=$S2"; exit 0; fi
  sleep 60
done
echo "TIMEOUT: $J1=$S1 $J2=$S2"; exit 2
