#!/bin/bash
# Wait until none of the given job IDs have any task in the queue.
for i in $(seq 1 600); do
  N=0
  for j in "$@"; do N=$((N + $(squeue -j "$j" -h -t PD,R,CG 2>/dev/null | wc -l))); done
  if [ "$N" -eq 0 ]; then echo "ALL DONE: $*"; exit 0; fi
  sleep 60
done
echo "timeout"; exit 2
