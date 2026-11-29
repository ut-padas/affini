#!/bin/bash
# ART with other ARTSettings, ours and the reference's, on one GPU node: the cases of README.md, each
# in its own process under a time cap, inside the job's time. Run from the repository root:
#     REFERENCE=<reference ART checkout> PY=<python> bash studies/manuscript/art_settings/run.sh ours|reference
# Results go to studies/manuscript/output/art_settings/{ours,reference,logs}.
set -u
PHASE=$1
PY=${PY:-python}
OUT=studies/manuscript/output/art_settings
mkdir -p $OUT/ours $OUT/reference $OUT/logs
export PYTHONPATH=$PWD SURROGATE_MPI=off
END=$(date -d "$(scontrol show job $SLURM_JOB_ID | grep -o 'EndTime=[^ ]*' | cut -d= -f2)" +%s)
DEADLINE=$((END - 120))
cap() { local left=$(( DEADLINE - $(date +%s) )); echo $(( left < $1 ? left : $1 )); }

# ours FUNCTION D TOL METHOD SEED M ITERS CAP
ours() {
  local key="$1_d$2_tol$3_$4_s$5_m$6_it$7" c; c=$(cap $8)
  [ -f $OUT/ours/$key.json ] && return
  [ $c -lt 45 ] && { echo "skip $key: $c s left"; return; }
  SURROGATE_DEVICE=gpu timeout -s TERM $c $PY studies/manuscript/art_settings/ours.py $1 $2 $3 $4 $5 $6 $7 $OUT/ours/$key.json > $OUT/logs/$key.log 2>&1
  [ $? -eq 124 ] && echo "{\"case\": {\"function\": \"$1\", \"d\": $2, \"tol\": $3, \"method\": \"$4\", \"seed\": $5}, \"status\": \"failed\", \"failure\": {\"class\": \"timeout\"}, \"wall_s\": $c}" > $OUT/ours/$key.json
  tail -1 $OUT/logs/$key.log
}

# reference FUNCTION D TOL DEGREE M ITERS CAP
reference() {
  local key="ref_$1_d$2_tol$3_deg$4_m$5_it$6" c; c=$(cap $7)
  [ -f $OUT/reference/$key.json ] && return
  [ $c -lt 60 ] && { echo "skip $key: $c s left"; return; }
  SURROGATE_DEVICE=cpu timeout -s TERM $c $PY studies/manuscript/art_settings/reference.py $REFERENCE $1 $2 $3 $4 $5 $6 $OUT/reference/$key.json --gpu > $OUT/logs/$key.log 2>&1
  if grep -q CompileException $OUT/logs/$key.log; then  # the GPU sampler needs headers some CuPy builds lack
    c=$(cap $7)
    SURROGATE_DEVICE=cpu timeout -s TERM $c $PY studies/manuscript/art_settings/reference.py $REFERENCE $1 $2 $3 $4 $5 $6 $OUT/reference/$key.json --gpu --cpu-sampling > $OUT/logs/$key.log 2>&1
  fi
  grep "^REF" $OUT/logs/$key.log | tail -1
}

N=10; I=20  # the reference ART's defaults
if [ "$PHASE" = ours ]; then
  for fd in "wave 2" "gaussian 2" "rosenbrock 2" "wave 5" "gaussian 5" "lorenz96 5"; do
    set -- $fd; for m in art_affine art_quadratic; do ours $1 $2 0.01 $m 0 $N $I 300; done
  done
  ours quadratic 10 0.01 art_affine 0 $N $I 300
  for m in art_affine art_quadratic; do ours wave 10 0.05 $m 0 $N $I 300; done
  for d in 20 80; do for m in art_affine art_quadratic; do ours lorenz96 $d 0.1 $m 0 $N $I 300; done; done
  ours wave 10 0.05 art_affine 0 50 200 300            # controls at the study's settings
  ours rosenbrock 5 0.02 art_quadratic 0 50 200 300
  ours wave 10 0.01 art_quadratic 0 $N $I 900
  for m in art_quadratic; do ours rosenbrock 5 0.02 $m 0 $N $I 900; ours rosenbrock 5 0.01 $m 0 $N $I 900; done
  ours rosenbrock 10 0.1 art_affine 0 $N $I 900         # out of memory at the study's settings
  ours wave 10 0.05 art_affine 2 $N $I 900
  ours rosenbrock 10 0.05 art_quadratic 0 $N $I 3600    # 3.6 h at the study's settings
else
  reference lorenz96 80 0.1 2 $N $I 900
  reference rosenbrock 10 0.1 1 $N $I 900
  reference wave 10 0.05 1 $N $I 900
  reference rosenbrock 10 0.1 1 50 200 900
  reference wave 10 0.05 1 50 200 900
fi
