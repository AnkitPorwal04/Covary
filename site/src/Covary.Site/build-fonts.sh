#!/bin/sh
# Makes the files in assets/fonts smaller than the fonts they come from: build-fonts.sh <folder of full fonts>
# Run it only to change the characters or the weights. It needs fonttools and brotli, from pip.
# The folder holds the static .otf files from Inter-4.0.zip, at github.com/rsms/inter/releases, and
# JetBrainsMono[wght].ttf 2.211 and Newsreader[opsz,wght].ttf 1.003, from github.com/google/fonts.
set -eu

full=${1:?usage: build-fonts.sh <folder of full fonts>}
fonts=$(dirname "$0")/assets/fonts
work=$(mktemp -d)
trap 'rm -r "$work"' EXIT

latin='U+20-7E,U+A0-17F,U+2013,U+2014,U+2018,U+2019,U+201C,U+201D,U+2026'
maths='U+391-3A9,U+3B1-3C9,U+2190-2194,U+2212,U+221A,U+221E,U+2248,U+2260,U+2264,U+2265'

# make <name> <full font> <characters>
make() {
    pyftsubset "$2" --unicodes="$3" --layout-features=kern,mark,ccmp,locl --no-hinting \
        --flavor=woff2 --output-file="$fonts/$1.woff2"
}

make inter-regular "$full/Inter-Regular.otf" "$latin,$maths"
make inter-semibold "$full/Inter-SemiBold.otf" "$latin,$maths"
make inter-italic "$full/Inter-Italic.otf" "$latin,$maths"

# one file for every weight of code, and one weight for the word Covary
fonttools varLib.instancer "$full/JetBrainsMono[wght].ttf" wght=400:700 -o "$work/mono.ttf"
fonttools varLib.instancer "$full/Newsreader[opsz,wght].ttf" wght=500 opsz=36 -o "$work/word.ttf"
make jetbrains-mono "$work/mono.ttf" "U+20-7E,U+A0-FF"
make newsreader "$work/word.ttf" 'U+43,U+61,U+6F,U+72,U+76,U+79'
