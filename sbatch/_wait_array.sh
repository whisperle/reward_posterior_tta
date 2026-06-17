#!/bin/bash
# Wait until all tasks of array job $1 leave the queue.
JOB="$1"
for i in $(seq 1 480); do   # up to 8h
  N=$(squeue -j "$JOB" -h -t PD,R,CG 2>/dev/null | wc -l)
  if [ "$N" -eq 0 ]; then echo "ARRAY ${JOB} DONE (no tasks in queue)"; exit 0; fi
  sleep 60
done
echo "ARRAY ${JOB} timeout, $N tasks still queued"; exit 2
