MAIN    = report
LATEX   = pdflatex
LATEXMK = latexmk
FLAGS   = -pdf -interaction=nonstopmode

.PHONY: all clean watch

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex sections/*.tex figures/*.tex
	$(LATEXMK) $(FLAGS) $(MAIN).tex

watch:
	$(LATEXMK) $(FLAGS) -pvc $(MAIN).tex

clean:
	$(LATEXMK) -C $(MAIN).tex
	rm -f $(MAIN).fls $(MAIN).fdb_latexmk
