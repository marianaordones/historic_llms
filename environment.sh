#!/usr/bin/env bash
# Source this file inside a Slurm job. It prepares a persistent Python 3.12
# --target environment without Lmod, venv, /dev/shm, or system pip.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "This script must be sourced, not executed." >&2
    exit 2
fi

PROJECT_ROOT="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
REQS="${HIST_REQS:-${PROJECT_ROOT}/requirements.txt}"
RUNTIME_JOB_ID="${SLURM_JOB_ID:?}-$$"

cd "$PROJECT_ROOT"
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
PY=""
for candidate in python3.12 python3 /opt/anaconda3/bin/python3 python3.11; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] not in [(3,11),(3,12)])'; then
        PY="$(command -v "$candidate")"
        break
    fi
done
if [[ -z "$PY" ]]; then
    echo "Python 3.11/3.12 unavailable on $(hostname)" >&2
    return 20
fi
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/data/huggingface}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$HF_HOME"
echo "host=$(hostname) job=$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
"$PY" --version

FREE_TMP_GB="$(df -Pk /tmp 2>/dev/null | awk 'NR == 2 { print int($4 / 1048576) }')"
if [[ "${FREE_TMP_GB:-0}" -ge 25 ]]; then
    HIST_JOB_TMP="/tmp/${USER}-historic-${RUNTIME_JOB_ID}"
else
    HIST_JOB_TMP="${HOME}/pylibs/.tmp/${USER}-historic-${RUNTIME_JOB_ID}"
fi
mkdir -p "$HIST_JOB_TMP"
trap 'rm -rf -- "$HIST_JOB_TMP"' EXIT
trap 'exit 143' TERM INT
export TMPDIR="$HIST_JOB_TMP"

unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_TARGET PIP_PREFIX PIP_USER PYTHONHOME
export PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg

PYTHON_TAG="$($PY -c 'import platform, sys; print("py%d%d-%s" % (sys.version_info[0], sys.version_info[1], "".join(platform.libc_ver())))')"
PIP_COMMAND=("$PY" -m pip)
if ! "$PY" -m pip --version >/dev/null 2>&1; then
    PIP_LIBS="${HOME}/pylibs/.pip-${PYTHON_TAG}"
    if [[ ! -f "${PIP_LIBS}/.complete" ]]; then
        PIP_STAGE="${PIP_LIBS}.partial.${RUNTIME_JOB_ID}"
        mkdir -p "$(dirname "$PIP_LIBS")"
        rm -rf -- "$PIP_STAGE"
        "$PY" -c \
            'import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' \
            https://bootstrap.pypa.io/get-pip.py "$HIST_JOB_TMP/get-pip.py"
        "$PY" "$HIST_JOB_TMP/get-pip.py" \
            --quiet --no-cache-dir --target "$PIP_STAGE"
        touch "${PIP_STAGE}/.complete"
        if ! mv -T "$PIP_STAGE" "$PIP_LIBS" 2>/dev/null; then
            rm -rf -- "$PIP_STAGE"
            [[ -f "${PIP_LIBS}/.complete" ]] || return 21
        fi
    fi
    PIP_COMMAND=(env "PYTHONPATH=$PIP_LIBS" "$PY" -m pip)
fi

if [[ ! -f "$REQS" ]]; then
    echo "Missing standalone requirements: $REQS" >&2
    return 22
fi
REQ_HASH="$(sha256sum "$REQS" | awk '{print substr($1, 1, 12)}')"
HIST_STANDALONE_LIBS="${HOME}/pylibs/historic-${PYTHON_TAG}-${REQ_HASH}"
if [[ ! -f "${HIST_STANDALONE_LIBS}/.complete" ]]; then
    LIBS_STAGE="${HIST_STANDALONE_LIBS}.partial.${RUNTIME_JOB_ID}"
    mkdir -p "$(dirname "$HIST_STANDALONE_LIBS")"
    rm -rf -- "$LIBS_STAGE"
    echo "Installing standalone packages into $LIBS_STAGE"
    if ! "${PIP_COMMAND[@]}" install \
        --no-cache-dir --target "$LIBS_STAGE" -r "$REQS"; then
        rm -rf -- "$LIBS_STAGE"
        return 23
    fi
    touch "${LIBS_STAGE}/.complete"
    if ! mv -T "$LIBS_STAGE" "$HIST_STANDALONE_LIBS" 2>/dev/null; then
        rm -rf -- "$LIBS_STAGE"
        [[ -f "${HIST_STANDALONE_LIBS}/.complete" ]] || return 24
    fi
else
    echo "Reusing package cache: $HIST_STANDALONE_LIBS"
fi

export PYTHONPATH="$HIST_STANDALONE_LIBS"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "python=$PY"
echo "package_cache=$HIST_STANDALONE_LIBS"
echo "tmpdir=$HIST_JOB_TMP"

