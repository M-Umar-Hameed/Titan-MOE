#!/bin/bash
# mkbench.sh <variant file> <tag> <types...>: compiles the speed program for a variant of the kernel file
f=$1; tag=$2; shift 2
python - "$f" <<'PY'
import sys
s=open(sys.argv[1]).read()
a='// rows per block with the least idle time of the multiprocessors;'
if '#ifndef Q2M_BENCH' not in s:
    i=s.index(a); s=s[:i]+'#ifndef Q2M_BENCH\n'+s[i:].rstrip('\n')+'\n#endif\n'
import os
open("mmvq-q2m.work.cu","w").write(os.environ.get("DEF","").replace(";","\n")+"\n"+s)
PY
for t in "$@"; do OUT=qb-$t-$tag.exe cmd //c "F:\\ai-models\\titan-moe\\audit\\mv2\\qb.cmd $t $EXTRA" 2>&1 | grep -E 'error|registers' | cut -c1-110 | sed "s/^ptxas info *: /$t $tag /"; done
