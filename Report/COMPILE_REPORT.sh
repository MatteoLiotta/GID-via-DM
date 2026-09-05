tmp=$(mktemp -d)
pdflatex -shell-escape -output-directory="$tmp" Report/main.tex
cp "$tmp/main.pdf" Report/main.pdf
rm -rf "$tmp"