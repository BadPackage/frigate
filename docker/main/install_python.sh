#!/bin/bash

set -euxo pipefail

PYTHON_VERSION="3.14.10"
PYTHON_HOME="/usr/local/python"

# Ask for the baseline build by name: on x86_64 uv may otherwise choose a
# variant tuned for the build host's CPU (x86-64-v3 needs AVX2)
PYTHON_BUILD="cpython-${PYTHON_VERSION}-linux-$(uname -m)-gnu"
/deps/uv python install --no-cache --no-bin --install-dir "${PYTHON_HOME}" "${PYTHON_BUILD}"

ln -sfn "${PYTHON_HOME}/${PYTHON_BUILD}" "${PYTHON_HOME}/current"

rm -f "${PYTHON_HOME}"/current/lib/python3.*/EXTERNALLY-MANAGED

for name in python3 "python${PYTHON_VERSION%.*}" pip3; do
    ln -sf "${PYTHON_HOME}/current/bin/${name}" "/usr/local/bin/${name}"
done

python3 --version
