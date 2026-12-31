#!/bin/bash
# heldout.sh RUNNER OUT PROCS : Part C on NeuroBOLT data, one after another. RUNNER = bgvN.sh (LOG THREADS script args...)
# the five untouched people (tv: fitted on the 17 development people; to: on the 18 training scans of the split released with UnEBOLT, like the networks), then C1a and C1b with training people only and with training plus validation people,
# then the released split with 64 regions and the global signal
B=$1; O=$2; P=$3
$B c_held_to 1 cablea.py nb_held $O/held_to $P all all to
$B c_held_tv 1 cablea.py nb_held $O/held_tv $P all all tv
$B c_c1a_to 1 cablea.py C1a $O/C1a_to $P all all to
$B c_c1a_tv 1 cablea.py C1a $O/C1a_tv $P all all tv
$B c_c1b_to 1 cablea.py C1b $O/C1b_to $P all all to
$B c_c1b_tv 1 cablea.py C1b $O/C1b_tv $P all all tv
TARGETS=65 $B c_held65_to 1 cablea.py nb_held $O/held65_to 6 all all to
TARGETS=65 $B c_held65_tv 1 cablea.py nb_held $O/held65_tv 6 all all tv
