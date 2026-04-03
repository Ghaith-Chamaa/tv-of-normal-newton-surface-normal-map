#!/bin/bash
# Convenience wrapper to run the FEniCS inpainting inside Docker.
#
# Usage:
#   ./docker/run_fenics.sh <work_dir> [extra args for tv_inpaint_fenics.py]
#
# Example:
#   ./docker/run_fenics.sh ./work --beta 0.02 --outer-iter 200

set -e

if [ -z "$1" ]; then
    echo "Usage: $0 <work_dir> [--beta B] [--tau T] [--rho R] [--outer-iter N] [--inner-iter N]"
    exit 1
fi

WORK_DIR=$(realpath "$1")
shift

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(dirname "$SCRIPT_DIR")
IMAGE_NAME="${TV_NORMAL_DOCKER_IMAGE:-tv-normal-fenics}"

docker run --rm \
    -v "$REPO_ROOT":/home/fenics/shared:ro \
    -v "$WORK_DIR":/home/fenics/work \
    "$IMAGE_NAME" \
    python3 /home/fenics/shared/docker/tv_inpaint_fenics.py \
    --work-dir /home/fenics/work \
    --repo-dir /home/fenics/shared/tv-of-normal-newton-code \
    --output /home/fenics/work/result.npy \
    "$@"
