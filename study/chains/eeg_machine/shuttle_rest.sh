#!/bin/bash
set -u; T=/data/out/keep/late/shuttle_rest; mkdir -p $T; cd /shuttle
sed "s#^/shuttle/##" /data/logs/shuttle_lost.txt > /tmp/lost.txt; echo >> /tmp/lost.txt; grep -v "^$" /tmp/lost.txt > /tmp/lost2.txt; wc -l < /tmp/lost2.txt
rsync -a --files-from=/tmp/lost2.txt /shuttle/ $T/ && echo COPIED
xargs -d "\n" md5sum < /tmp/lost2.txt | sort > /tmp/a.md5; (cd $T && xargs -d "\n" md5sum < /tmp/lost2.txt | sort > /tmp/b.md5); cmp /tmp/a.md5 /tmp/b.md5 && echo SAME; wc -l /tmp/a.md5; df -h /data | tail -n 1; echo REST_DONE
