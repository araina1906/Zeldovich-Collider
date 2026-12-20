#!/bin/bash
# Build the \hat I_+ cache for several values of nu in parallel (generate-qsf-kernel.py build: the
# slow mpmath step, once per nu), then print the command that turns it into J tables (compute: fast).
#
#   NUS="1.2 2.2j" bash build-qsf-cache.sh                      run from anywhere
#   PYTHON=python3 N_JOBS=32 NB=60 NUS="..." bash build-qsf-cache.sh
#
# Settings, each overridable from the environment:
#   PYTHON  python with numpy, scipy, mpmath          (default: python on the PATH)
#   NB      bins of the ratio grid                     (default 60: covers Nb = 10, 12, 15, 20, 30, 60)
#   N_JOBS  builds at a time                           (default: the number of cores)
#   NUS     the nu values, real (1.2) or imaginary (2.2j), space separated
# The cache goes to $COLLIDER_QSF_IHAT if set, else collider/data/qsf-Ihat; logs to its logs/ folder.
# On a cluster, a job array with one `generate-qsf-kernel.py build --nu <nu> --Nb 60` per task does the same.

# ---- settings -------------------------------------------------------------------------

PYTHON=${PYTHON:-python}
NB=${NB:-60}
N_JOBS=${N_JOBS:-$( (nproc || sysctl -n hw.ncpu) 2>/dev/null || echo 4)}
NUS=${NUS:-"1.00001 0.8 0.6 0.4 0.2"}

# ---- run ------------------------------------------------------------------------------

CODE_DIR="$(cd "$(dirname "$0")" && pwd)"                       # collider/python-dep
IHAT_DIR=${COLLIDER_QSF_IHAT:-"$CODE_DIR/../data/qsf-Ihat"}
LOG_DIR="$IHAT_DIR/logs"                                       # one log per nu
mkdir -p "$LOG_DIR"
cd "$CODE_DIR" || exit 1

echo "building nu = $(echo $NUS | wc -w | tr -d ' ') values at Nb = $NB, $N_JOBS at a time; logs in $LOG_DIR"

# macOS: caffeinate -i keeps the machine awake, and BSD xargs needs -S 1024 or it refuses a command
# longer than 255 bytes after replacing {} (and then stops launching). GNU xargs has neither problem.
KEEP_AWAKE=""
command -v caffeinate > /dev/null && KEEP_AWAKE="caffeinate -i"
XARGS_S=""
[ "$(uname)" = "Darwin" ] && XARGS_S="-S 1024"

printf '%s\n' $NUS | $KEEP_AWAKE xargs -P "$N_JOBS" $XARGS_S -I{} \
    sh -c "'$PYTHON' generate-qsf-kernel.py build --nu {} --Nb $NB --ihat-folder '$IHAT_DIR' > '$LOG_DIR/build_nu_{}.log' 2>&1 && echo 'done: nu = {}' || echo 'FAILED: nu = {} (see its log)'"

echo "finished. cache files in $IHAT_DIR: $(ls "$IHAT_DIR"/*.npz 2>/dev/null | wc -l | tr -d ' ')"
echo "J tables from them (fast):  $PYTHON $CODE_DIR/generate-qsf-kernel.py compute --nu $NUS --Nb $NB --ihat-folder '$IHAT_DIR'"
