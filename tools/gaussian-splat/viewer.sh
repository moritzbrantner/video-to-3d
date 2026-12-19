#!/bin/sh
# Package the local Brush export with the reference camera from prepare.py.
set -eu
if [ "$#" != 4 ]; then
  echo 'Usage: viewer.sh SPLAT_TRANSFORM_PREFIX PREPARATION_JSON EXPORT_PLY OUTPUT_HTML' >&2
  exit 2
fi
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
preparation=$(realpath "$2")
(cd "$1" && node --input-type=module - "$preparation" "$scratch/settings.json" <<'JS'
import { readFileSync, writeFileSync } from "node:fs";
import { defaultSettings } from "@playcanvas/splat-transform/viewer-settings";

const [preparation, output] = process.argv.slice(2);
const settings = defaultSettings();
const { initial, purpose } = JSON.parse(readFileSync(preparation, "utf8"));
if (purpose !== "appearance_only" || !initial) throw new Error("Missing prepared reference camera");
settings.cameras[0].initial = initial;
writeFileSync(output, JSON.stringify(settings));
JS
)
"$1/node_modules/.bin/splat-transform" --gpu cpu --viewer-settings "$scratch/settings.json" \
  --sh-palette-size 128 --sh-iterations 2 "$3" "$4"
