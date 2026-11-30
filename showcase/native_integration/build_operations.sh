#!/bin/sh
set -eu

if test "$#" -ne 1 || test -e "$1"; then
    printf '%s\n' 'Pass the path to a new local build directory.' >&2
    exit 2
fi

repo=$(CDPATH= cd "$(dirname "$0")/../.." && pwd)
node_bin=${ALPHA_FACTORY_NODE:-node}
base_path=${ALPHA_FACTORY_OPERATIONS_BASE_PATH:-${ADMISSIONS_OPERATIONS_BASE_PATH:-}}
source_ref=${ADMISSIONS_SOURCE_REF:-HEAD}
operations=showcase/native_operations
source_deps=${ADMISSIONS_NODE_MODULES:-"$repo/$operations/node_modules"}
research_url=${ALPHA_FACTORY_RESEARCH_URL:-${NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL:-}}
if ! test -f "$source_deps/next/dist/bin/next"; then
    printf '%s\n' 'Install the pinned Operations dependencies before exporting.' >&2
    exit 1
fi
source_deps=$(CDPATH= cd "$source_deps" && pwd)

mkdir -p "$1"
build_root=$(CDPATH= cd "$1" && pwd)
git -C "$repo" archive -o "$build_root/source.tar" "$source_ref" "$operations"
tar -xf "$build_root/source.tar" -C "$build_root"
rm "$build_root/source.tar"
cd "$build_root/$operations"
ln -s "$source_deps" node_modules
ALPHA_FACTORY_OPERATIONS_BASE_PATH="$base_path" "$node_bin" --input-type=module - <<'JS'
import {writeFileSync} from "node:fs";
const basePath = process.env.ALPHA_FACTORY_OPERATIONS_BASE_PATH || "";
if (basePath && !/^(\/[A-Za-z0-9._-]+)+$/.test(basePath)) {
  throw new Error("Use an empty base path or slash-separated URL path segments.");
}
writeFileSync("next.config.mjs", "export default " + JSON.stringify({
  output: "export", trailingSlash: true, basePath,
}) + ";\n");
JS

NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_ADMISSIONS_RESEARCH_URL="$research_url" \
    "$node_bin" node_modules/next/dist/bin/next build --webpack
printf 'Static export • %s/out\n' "$build_root/$operations"
