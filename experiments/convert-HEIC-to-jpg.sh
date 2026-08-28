#!/usr/bin/env zsh

for f in *.[hH][eE][iI][cC]; do
    [ -e "$f" ] || continue
    magick "$f" -quality 95 "${f%.*}.jpg" && rm "$f"
done