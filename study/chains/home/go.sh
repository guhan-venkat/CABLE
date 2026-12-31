#!/bin/bash
setsid nohup ~/next2.sh > ~/logs/next2.log 2>&1 < /dev/null &
setsid nohup ~/s4.sh > ~/logs/s4.log 2>&1 < /dev/null &
