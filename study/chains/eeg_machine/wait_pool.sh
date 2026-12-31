while ps -eo args | grep -v grep | grep -q "heart_test.sh"; do sleep 3; done
bash /data/code/release/pool_hub.sh
