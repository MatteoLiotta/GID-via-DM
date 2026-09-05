#!/bin/bash
set -e

tmp=$(mktemp -d)
src="$(pwd)"

pdflatex -shell-escape -output-directory="$tmp" main.tex

(
    cd "$tmp"
    BIBINPUTS="$src:" bibtex main
)

pdflatex -shell-escape -output-directory="$tmp" main.tex
pdflatex -shell-escape -output-directory="$tmp" main.tex

cp "$tmp/main.pdf" REPORT_Liotta_Martinelli.pdf
rm -rf "$tmp"