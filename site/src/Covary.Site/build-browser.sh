#!/bin/sh
# Writes the code of every lesson as WebAssembly, with .NET beside it: build-browser.sh <output folder>
# A page loads it when a slider comes near the screen.
set -eu

output=${1:?usage: build-browser.sh <output folder>}
project=$(dirname "$0")/../Covary.Site.Browser
published=$project/obj/published

# the names of the files change with their contents, so the old ones would stay
rm -rf "$published" "$output/_framework"
dotnet publish "$project" --configuration Release --output "$published" --verbosity quiet
cp -R "$published/wwwroot/_framework" "$output"
