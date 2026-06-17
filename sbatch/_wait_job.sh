#!/bin/bash
# Wait until SLURM job $1 reaches a terminal state; print final state.
JOB="$1"
for i in $(seq 1 240); do   # up to 4h
  ST=$(sacct -j "$JOB" --format=State -nP 2>/dev/null | head -1 | tr -d ' ')
  case "$ST" in
    COMPLETED) echo "JOB ${JOB} COMPLETED"; exit 0 ;;
    FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) echo "JOB ${JOB} ${ST}"; exit 1 ;;
  esac
  sleep 60
done
echo "JOB ${JOB} still running after timeout"; exit 2
