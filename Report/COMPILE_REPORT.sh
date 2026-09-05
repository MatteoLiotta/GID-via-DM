tmp=$(mktemp -d)
pdflatex -shell-escape -output-directory="$tmp" main.tex
cp "$tmp/main.pdf" REPORT_Liotta_Martinelli.pdf
rm -rf "$tmp"