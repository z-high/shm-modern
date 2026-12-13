#!/usr/bin/env bash
set -euo pipefail

# Build and install NonLinLoc (Vel2Grid, Grid2Time, NLLoc) from source into .venv/bin
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_BIN="${1:-${REPO_ROOT}/.venv/bin}"
BUILD_DIR="${TMPDIR:-/tmp}/nonlinloc_build"

mkdir -p "${TARGET_BIN}"
rm -rf "${BUILD_DIR}"
git clone --depth 1 https://github.com/alomax/NonLinLoc.git "${BUILD_DIR}"

cd "${BUILD_DIR}/src"
CFLAGS="-O3 -w -std=gnu99 -I. -Iinclude -Iio -Iio/jReadWrite"

make -R -f Makefile-NLLoc VPATH=.:include:io:io/jReadWrite CCFLAGS="${CFLAGS}" MYBIN="${TARGET_BIN}" Vel2Grid_ -j"$(nproc)"
gcc ${CFLAGS} -c io/json_io.c -o json_io.o
gcc ${CFLAGS} -c io/jReadWrite/source/jRead.c -o jRead.o
gcc ${CFLAGS} -c io/jReadWrite/source/jWrite.c -o jWrite.o
make -R -f Makefile-NLLoc VPATH=.:include:io:io/jReadWrite CCFLAGS="${CFLAGS}" MYBIN="${TARGET_BIN}" NLLoc_main.o NLLoc1.o NLLocLib.o GridMemLib.o phaselist.o loclist.o otime_limit.o calc_crust_corr.o -j"$(nproc)"
gcc NLLoc_main.o NLLoc1.o NLLocLib.o GridLib.o util.o geo.o octtree/octtree.o \
    alomax_matrix/alomax_matrix.o alomax_matrix/eigv.o alomax_matrix/alomax_matrix_svd.o \
    matrix_statistics/matrix_statistics.o vector/vector.o ran1/ran1.o map_project.o \
    calc_crust_corr.o velmod.o GridMemLib.o phaselist.o loclist.o otime_limit.o \
    json_io.o jRead.o jWrite.o ${CFLAGS} -o "${TARGET_BIN}/NLLoc" -lm

gcc ${CFLAGS} -DNO_IEEE_PROTOCOL -c Grid2Time1.c -o Grid2Time1.o
gcc ${CFLAGS} -DNO_IEEE_PROTOCOL -c Time_3d_NLL_multiSource.c -o Time_3d_NLL_multiSource.o
gcc Grid2Time1.o GridLib.o util.o geo.o octtree/octtree.o \
    alomax_matrix/alomax_matrix.o alomax_matrix/eigv.o alomax_matrix/alomax_matrix_svd.o \
    matrix_statistics/matrix_statistics.o vector/vector.o ran1/ran1.o map_project.o \
    Time_3d_NLL_multiSource.o ${CFLAGS} -o "${TARGET_BIN}/Grid2Time" -lm

echo "Installed Vel2Grid, Grid2Time, NLLoc into ${TARGET_BIN}"
