#!/bin/bash
for p in $(ps -eo pid,args | awk '$3 == "/data/code/k2/cable_k2.sh" || $4 == "/data/code/k2/cable_k2.sh" {print $1}'); do kill $p; done; sleep .5
for p in $(ps -eo pid,args | awk '/mel_new.py \/data\/newsites\/splits \/data\/out\/newsites\/mel_k2/ || /cablea.py ZS:nb>odd \/data\/out\/newsites\/cable_k2a/ {if ($0 !~ /awk/) print $1}'); do kill $p; done; sleep 3
ps -eo pid,args | grep -c "[m]el_new.py /data\|[c]ablea.py ZS"; rm -rf /data/out/newsites/mel_k2 /data/out/newsites/cable_k2a
setsid nohup bash /data/code/k2/cable_k2.sh > /data/logs/k2_hub.log 2>&1 < /dev/null &
sleep 20; tail -n 2 /data/logs/k2_mel.log | cut -c1-200; tail -n 1 /data/logs/k2_cablea.log | cut -c1-100; cat /data/logs/k2_hub.log; free -g | sed -n 2p
