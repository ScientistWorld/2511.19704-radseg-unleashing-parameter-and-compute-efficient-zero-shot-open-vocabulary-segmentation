#!/bin/bash
# Job script.  Hardening iteration: reproduce the reference end to end
# (scripts/reproduce.sh, called first inside the harness) and rerun the
# variants and shortcuts through the hidden test.
set -e
cd /home/user
bash hardening/run_all.sh
