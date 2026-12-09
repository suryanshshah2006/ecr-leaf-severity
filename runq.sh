#!/bin/bash
# Runs queued trainings until DEADLINE (epoch seconds); resumable.
cd /home/claude/proj
export DEADLINE=$(( $(date +%s) + ${1:-540} ))
while read name args; do
  if python3 -c "import json,sys;d=json.load(open('out/run_$name.json'));sys.exit(0 if len(d['epochs'])==d['args']['epochs'] else 1)" 2>/dev/null && [ ! -f out/ckpt_$name.pt ]; then continue; fi
  case "$name" in R50*) export EPSEC=420;; *) export EPSEC=130;; esac
  python3 train.py $name $args >> out/train.log 2>&1
  rc=$?; [ $rc -eq 3 ] && { echo PAUSED; exit 0; }
done < queue.txt
echo QUEUE_DONE | tee -a out/train.log
