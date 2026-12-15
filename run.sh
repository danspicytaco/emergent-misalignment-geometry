#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() { printf 'Usage: ./run.sh {2|4|9|27}\nSet HF_TOKEN and fill configs/scaling/study.json (see study.example.json).\n'; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if [[ $# -ne 1 ]]; then usage >&2; exit 2; fi
case "$1" in 2|4|9|27) size=$1 ;; *) usage >&2; exit 2 ;; esac

cd "$(dirname "${BASH_SOURCE[0]}")"
plan=${SCALING_PLAN:-configs/scaling/study.json}
if [[ ! -r "$plan" ]]; then
    printf 'Missing frozen plan: %s. Start with configs/scaling/study.example.json.\n' "$plan" >&2
    exit 2
fi
: "${HF_TOKEN:?Set HF_TOKEN with write access to the specified private results dataset and read access to any private input snapshots.}"

setup=${SCALING_BOOTSTRAP_DIR:-"$PWD/artifacts/scaling/.bootstrap"}
mkdir -p "$setup"
uv="$setup/bin/uv"
if [[ ! -x "$uv" ]]; then
    if ! command -v curl >/dev/null && ! command -v wget >/dev/null; then
        if [[ $(id -u) == 0 ]] && command -v apt-get >/dev/null; then
            apt-get update
            apt-get install -y --no-install-recommends ca-certificates curl
        else
            printf 'Bootstrapping needs curl or wget (or root access on an apt-based image).\n' >&2
            exit 2
        fi
    fi
    installer=$(mktemp "$setup/uv-install.XXXXXX")
    trap 'rm -f -- "$installer"' EXIT
    url=https://astral.sh/uv/0.11.29/install.sh
    if command -v curl >/dev/null; then
        curl --fail --silent --show-error --location --retry 2 --proto '=https' "$url" -o "$installer"
    else
        wget -qO "$installer" "$url"
    fi
    UV_UNMANAGED_INSTALL="$setup/bin" sh "$installer"
    rm -f -- "$installer"
    trap - EXIT
fi

export UV_PYTHON_INSTALL_DIR="$setup/python"
if [[ ! -x "$setup/venv/bin/python" ]]; then
    "$uv" venv --no-project --managed-python --python 3.13 "$setup/venv"
fi
"$uv" pip sync --python "$setup/venv/bin/python" requirements-scaling.txt
export PYTHONPATH="$PWD/src"
export HF_HUB_DISABLE_TELEMETRY=1
exec "$setup/venv/bin/python" -m em_geometry.scaling.pipeline --plan "$plan" --size "$size" \
    --output-root "${SCALING_OUTPUT_DIR:-artifacts/scaling}"
