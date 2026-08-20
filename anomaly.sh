#!/bin/bash
for i in $(seq 1 50); do
  d=$(mktemp -d /tmp/testdir.XXXXXX)
  echo "created $d"
  echo "x" > "$d/file.txt"
  cat /proc/cpuinfo > /dev/null
done
EOF
