#!/bin/bash
# File times as the session user, in folder $1: what a program reads through each stat path (coreutils' stat, ls and
# find, which call statx; Python's stat, lstat, fstat, scandir and pathlib, which call fstatat and fstat; Node's, which
# calls statx through syscall(); Java's), and times set with touch -d @$2, cp -p and os.utime(@$2). Prints
# "label epoch_seconds" ($3 and $4: the universe's now less and plus a minute, for find -newermt).
set -e
cd "$1"
echo "date $(date +%s)"
touch new
echo "stat $(stat -c %Y new)"
echo "ls $(ls -l --time-style=+%s new | awk '{print $6}')"
echo "find_newer_than_a_minute_ago $(find . -maxdepth 1 -name new -newermt "@$3" | wc -l)"
echo "find_newer_than_in_a_minute $(find . -maxdepth 1 -name new -newermt "@$4" | wc -l)"
touch -d "@$2" set
echo "touch_d $(stat -c %Y set)"
cp -p set copied
echo "cp_p $(stat -c %Y copied)"
python3 - "$2" <<'PY'
import os, pathlib, sys
print("py_stat", int(os.stat("new").st_mtime))
print("py_lstat", int(os.lstat("new").st_mtime))
fd = os.open("new", os.O_RDONLY)
print("py_fstat", int(os.fstat(fd).st_mtime))
os.close(fd)
print("py_scandir", int(next(e for e in os.scandir(".") if e.name == "new").stat().st_mtime))
print("py_pathlib", int(pathlib.Path("new").stat().st_mtime))
open("utimed", "w").close()
os.utime("utimed", (int(sys.argv[1]), int(sys.argv[1])))
print("py_utime", int(os.stat("utimed").st_mtime))
PY
node -e 'const fs = require("fs"); console.log("node_stat", Math.floor(fs.statSync("new").mtimeMs / 1000)); console.log("node_lstat", Math.floor(fs.lstatSync("new").mtimeMs / 1000))'
java -cp /opt/clock/java FileTimes new
