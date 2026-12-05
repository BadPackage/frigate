#!/bin/bash

set -euxo pipefail

# Frigate runs on a python-build-standalone CPython, installed with the uv
# binary the Dockerfile mounts at /deps/uv, instead of the distribution's
# python3 (Debian 12 ships 3.11). uv rewrites the build's sysconfig to use the
# system compiler, so native packages in the wheels stage still build with gcc.
PYTHON_VERSION="3.14.10"
PYTHON_HOME="/usr/local/python"

# Ask for the baseline build by name: on x86_64 uv may otherwise choose a
# variant tuned for the build host's CPU (x86-64-v3 needs AVX2)
PYTHON_BUILD="cpython-${PYTHON_VERSION}-linux-$(uname -m)-gnu"
/deps/uv python install --no-cache --no-bin --install-dir "${PYTHON_HOME}" "${PYTHON_BUILD}"

# The install directory is named for the version and architecture; PATH,
# ld.so.conf.d entries and scripts use this stable link instead
ln -sfn "${PYTHON_HOME}/${PYTHON_BUILD}" "${PYTHON_HOME}/current"

# This interpreter belongs to the image, so pip installs into it directly
rm -f "${PYTHON_HOME}"/current/lib/python3.*/EXTERNALLY-MANAGED

for name in python3 "python${PYTHON_VERSION%.*}" pip3; do
    ln -sf "${PYTHON_HOME}/current/bin/${name}" "/usr/local/bin/${name}"
done

python3 --version
