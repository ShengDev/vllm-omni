#!/usr/bin/env bash
set -euo pipefail
cards=${ASCEND_RT_VISIBLE_DEVICES:?Expected four allocated devices}
[[ $cards =~ ^[0-9]+(,[0-9]+){3}$ ]]
trap 'exit 0' TERM INT
echo "relative_second,rank0,rank1,rank2,rank3"
start=$(date +%s)
while true; do
  elapsed=$(($(date +%s) - start))
  timeout 5 npu-smi info | awk -v ids="$cards" -v t="$elapsed" '
    BEGIN { n=split(ids,a,","); for(i=1;i<=n;i++) rank[a[i]]=i }
    /^\|[[:space:]]*[0-9]+[[:space:]]+910B1[[:space:]]*\|/ { id=$2; next }
    id in rank && match($0, /[0-9]+[[:space:]]*\/[[:space:]]*65536[[:space:]]*\|[[:space:]]*$/) {
      split(substr($0,RSTART,RLENGTH),pair,"/"); mem[rank[id]]=int(pair[1]); id=""
    }
    END { for(i=1;i<=n;i++) if(!(i in mem)) exit; print t "," mem[1] "," mem[2] "," mem[3] "," mem[4] }
  ' || true
  sleep 0.6
done
