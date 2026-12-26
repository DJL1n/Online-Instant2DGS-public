#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
work=$(mktemp -d "$PWD/build/activegs.XXXXXXXX")
cp -R instantgs Makefile online.py "$work/"
patch -d "$work" -p1 -F0 < integrations/activegs/native.patch
make -C "$work" -j3
ln -s "$(basename "$work")" "$work/current"
mv -Tf "$work/current" build/activegs
