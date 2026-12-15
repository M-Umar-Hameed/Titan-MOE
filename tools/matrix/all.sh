#!/bin/bash
# usage: all.sh [name filter regex]   runs model.sh for each line of models.txt (short path class mtp [extra server args]) not yet done
root=/f/ai-models/titan-moe
while read -r short path cls mtp extra; do
  [ -z "$short" ] && continue
  [[ -n "$1" && ! "$short" =~ $1 ]] && continue
  out=$root/results/model-matrix/$short
  [ -f "$out/done" ] && continue
  EXTRA="$extra" bash $root/tools/matrix/model.sh "$short" "$path" "$cls" "$mtp" < /dev/null
  node $root/tools/matrix/compare.mjs "$out/p32768.json" "$out/s32768.json" > "$out/compare.txt" 2>&1
  tail -1 "$out/compare.txt"
  touch "$out/done"
done < $root/tools/matrix/models.txt
