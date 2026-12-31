# Command lines of the study

These files hold the command lines with which the programs of the other folders were started: the data set, the folds, the environment variables and the order. They are a record. The paths are those of the machines on which they ran (`/data` held the NeuroBOLT data, ds000116 and NATVIEW, `/sleep` held ds003768 and the UCL data), so they do not run elsewhere without changes.

| Folder | Content |
|---|---|
| `eeg_machine/` | models of the NeuroBOLT data and ds000116, exchange and size of the networks, UnEBOLT, pooled weights |
| `fmri_machine/` | cleaning of the fMRI and EEG of ds003768, models of its resting and sleep runs, missing volumes, heart rate |
| `home/` | later runs: networks at new sites, alignment, runs kept apart |
| `local/` | scorers and short chains that were sent to a machine for one run |

What a program does and which arguments it takes is in the first lines of that program. `../PROTOCOL.md` says which test each run belongs to.
