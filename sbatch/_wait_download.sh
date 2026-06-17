#!/bin/bash
DATA=/scratch/cl6707/datasets/emg2qwerty
FINAL="$DATA/emg2qwerty-data-2021-08.tar.gz"
EXPECT=308382645571
for i in $(seq 1 720); do   # up to 12h, 60s steps
  # success: final file exists at full size and no aws cp still running
  if [ -f "$FINAL" ] && [ "$(stat -c%s "$FINAL" 2>/dev/null)" = "$EXPECT" ] && ! pgrep -f 'aws s3 cp.*emg2qwerty-data' >/dev/null; then
    echo "DOWNLOAD_COMPLETE size=$(stat -c%s "$FINAL")"; exit 0
  fi
  if ! pgrep -f 'aws s3 cp.*emg2qwerty-data' >/dev/null && [ ! -f "$FINAL" ]; then
    echo "DOWNLOAD_FAILED: aws process gone, final file missing"; exit 1
  fi
  sleep 60
done
echo "TIMEOUT waiting for download"; exit 2
