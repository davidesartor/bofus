$pdf_mode = 1;            # pdflatex for main.tex; build.sh builds poster.tex with -xelatex
$out_dir = "build";
@default_files = ("main.tex");
$xelatex = 'xelatex -interaction=nonstopmode -file-line-error %O %S';
