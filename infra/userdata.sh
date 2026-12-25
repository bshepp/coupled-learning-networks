#!/bin/bash
# Boot script for one Experiment C stage on one AWS instance. Ported + adapted from
# ../02-memristive-crossbar/infra/userdata.sh (the portfolio's house AWS pattern). The fields between
# doubled at-signs are filled in by infra/launch_study.py.
set -x
exec > /var/log/expc.log 2>&1

# Hard watchdog: terminate after this many seconds no matter what.
( sleep @@WATCHDOG_S@@; shutdown -h now ) &

# One numpy/BLAS thread per pool worker -- avoid oversubscription.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BUCKET=3body-compute-290318
PREFIX=coupled-learning-networks
OUT=s3://$BUCKET/$PREFIX/out/@@RUN@@
WORK=/opt/expc

# Upload the rows (if any) AND the log on ANY exit, then terminate -- partial rows survive interruption.
cleanup() {
  aws s3 cp $WORK/rows.jsonl $OUT/rows.jsonl || true
  aws s3 cp /var/log/expc.log $OUT/run.log || true
  shutdown -h now
}
trap cleanup EXIT

# Live observability: stream the log and the partial rows to S3 every 30 s.
( while true; do
    sleep 30
    aws s3 cp /var/log/expc.log $OUT/run.log >/dev/null 2>&1 || true
    [ -f $WORK/rows.jsonl ] && aws s3 cp $WORK/rows.jsonl $OUT/rows.jsonl >/dev/null 2>&1 || true
  done ) &

dnf install -y python3.11 python3.11-pip
# The versions the local Stage 0 ran on (knife-edge solves are not bit-reproducible across numpy builds).
python3.11 -m pip install numpy==2.4.2 scipy==1.16.3 || python3.11 -m pip install numpy scipy

mkdir -p $WORK && cd $WORK
aws s3 cp s3://$BUCKET/$PREFIX/code/@@RUN@@/ . --recursive
# Resume: rows left by an interrupted launch of the same run. The driver finishes only what is missing.
aws s3 cp $OUT/rows.jsonl rows.jsonl || true
python3.11 -c "import sys, numpy, scipy; print('versions', sys.version.split()[0], numpy.__version__, scipy.__version__)"

# NOTE: `nproc --all` (installed CPUs), NOT bare `nproc`: GNU nproc honors OMP_NUM_THREADS, set to 1 above.
python3.11 experiment_c.py --stage @@STAGE@@ @@EXTRA@@ --nproc $(nproc --all) --out rows.jsonl
echo "driver exit code $?"
aws s3 cp rows.jsonl $OUT/rows.jsonl
# trap(EXIT) uploads the log and the rows again; the instance self-terminates.
