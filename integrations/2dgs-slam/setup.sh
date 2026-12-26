#!/usr/bin/env bash
# Install the optional mapping baseline outside the tracked source tree.
set -euo pipefail
cd "$(dirname "$0")/../.."
revision=4b9c0ceba460a5a8029c330471d34b9f1f570175
checksum=89b5201cd5b0cce7f28a692e5bdc7e52fef98ac6a8901994a4877857d61c007b
mkdir -p build
work=$(mktemp -d "$PWD/build/prbonn.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
dest="$PWD/build/2dgs-slam"
if [[ -e "$dest" ]]; then
    echo "Move $dest aside before reinstalling." >&2
    exit 1
fi
archive=${PRBONN_ARCHIVE:-"$work/source.tar.gz"}
if [[ -z ${PRBONN_ARCHIVE:-} ]]; then
    curl -fLsS --retry 2 "https://codeload.github.com/PRBonn/2DGS-SLAM/tar.gz/$revision" -o "$archive"
fi
printf '%s  %s\n' "$checksum" "$archive" | sha256sum -c -
mkdir "$work/upstream"
tar -xzf "$archive" --strip-components=1 -C "$work/upstream"
export MAX_JOBS=${MAX_JOBS:-3}
for module in diff-surfel-rasterization simple-knn fused-ssim; do
    (cd "$work/upstream/submodules/$module" && python setup.py build_ext --inplace)
done
mv "$work/upstream" "$dest"
