#!/bin/bash
# Final hardening check job (restores this file to `bash scripts/reproduce.sh` when it finishes).
set -e
cd /home/user
bash hardening/run_check.sh
