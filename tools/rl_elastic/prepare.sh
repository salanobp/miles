#!/bin/bash
# Materialize the reviewed launcher from the bound original launch files and one Miles commit.
set -euo pipefail
tools_dir=$(cd "$(dirname "$0")" && pwd)
base_launch=$(realpath "$1")
main_checkout=$(realpath "$2")
commit=$(git -C "$main_checkout" rev-parse --verify "$3^{commit}")
target=$4
[[ ! -e $target && $target == /ictstr01/scratch/users/salan.isaqzoi/distillation-rollouts/* ]]
(cd "$base_launch" && sha256sum --strict -c "$tools_dir/launch-base.sha256")
mkdir -p "$target/launch" "$target/source"
while read -r _ filename; do cp -p "$base_launch/$filename" "$target/launch/$filename"; done < "$tools_dir/launch-base.sha256"
patch --batch --forward -p1 -d "$target/launch" < "$tools_dir/launch.patch"
cp -p "$tools_dir"/{elastic-control.sh,elastic-lease.sh,pool_quota.py,publish-layout.py,trainer-step.sh} "$target/launch/"
git -C "$main_checkout" archive "$commit" | tar -xf - -C "$target/source"
printf '%s\n%s\n' "$commit" "$target/source" > "$target/launch/miles-source"
printf 'commit=%s\ncheckout=%s\nlaunch_base=%s\n' "$commit" "$main_checkout" "$base_launch" > "$target/PROVENANCE"
bash "$target/launch/make-start-inputs.sh"
