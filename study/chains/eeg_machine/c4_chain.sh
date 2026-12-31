#!/bin/bash
# ds000116 (Part K), same steps as ds003768; every step waits for the memory it needs (GB available)
need() { until [ $(free -g | awk 'NR==2 {print $7}') -ge $1 ]; do sleep 5; done; }
export EVIDENCE=/data/ev116 FOLDS=/data/folds2 EEG2=/data/eeg116/final FMRI2=/data/fmri2; B=/data/code/bgv24.sh; O=/data/out/c4; mkdir -p $O
need 44; $B k_to 1 cablea.py C4 $O/to 13 all all to; echo TO_DONE
need 44; $B k_tv 1 cablea.py C4 $O/tv 13 all all tv; echo TV_DONE
need 44; HEART=$O/tv $B k_htv 1 cablea.py C4 $O/htv 13 all all tv; echo HTV_DONE
export EVID="[[0, 0.0001, 0.0002, 0.0004, 0.0008, 0.0016, 0.0032, 0.0064]]" SHAMGAPS="[20]" KS="[1, 3, 5]"
need 40; OFFLINE=1 TASKS=gap,motion $B k_gap 1 fill.py C4 $O/htv $O/gap 11 all all tv; echo GAP_DONE
need 40; OFFLINE=1 TASKS=gap,motion $B k_gap0 1 fill.py C4 $O/tv $O/gap0 11 all all tv; echo GAP0_DONE
need 40; TASKS=first,other $B k_known 1 fill.py C4 $O/htv $O/known 11 all all tv; echo KNOWN_DONE
need 40; TASKS=first,other $B k_known0 1 fill.py C4 $O/tv $O/known0 11 all all tv; echo KNOWN0_DONE
need 30; HEART=$O/to $B k_hto 1 cablea.py C4 $O/hto 13 all all to; echo HTO_DONE
need 24; $B k_fmri_only 1 fmri_only.py C4 $O/fmri_only 13; echo FMRI_ONLY_DONE
need 24; $B k_base 1 baselines.py C4 $O/base 3 all tv; $B k_beyond 2 beyond.py C4 $O/tv $O/base; echo BODY_DONE
echo C4_CHAIN_DONE
