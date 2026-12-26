#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
gcc -O3 -march=native -fopenmp -fno-math-errno -funroll-loops \
    -Wall -Wextra -Werror -shared -fPIC \
    -o "${SCRIPT_DIR}/_fastnoise.so" "${SCRIPT_DIR}/_fastnoise.c" -lm
echo "Built ${SCRIPT_DIR}/_fastnoise.so"
