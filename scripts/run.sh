#!/bin/bash
# TEMPORARY (red-team iteration): run every red-team variant/shortcut and the
# hidden test for each.  Restored to the gym's original at the end of the audit.
set -e
cd /home/user
bash redteam/run_all.sh
