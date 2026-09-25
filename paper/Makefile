# Dual-version paper build.
#   make anon    -> build/invisible-text-anon.pdf  (double-blind submission)
#   make deanon  -> build/invisible-text.pdf       (authored: Russinovich, Salem)
#   make both / make clean
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build

.PHONY: anon deanon both clean

anon:
	$(LATEXMK) -jobname=invisible-text-anon -usepretex='\def\ANON{1}' main.tex

deanon:
	$(LATEXMK) -jobname=invisible-text main.tex

both: anon deanon

clean:
	latexmk -C -outdir=build -jobname=invisible-text-anon main.tex || true
	latexmk -C -outdir=build -jobname=invisible-text main.tex || true
