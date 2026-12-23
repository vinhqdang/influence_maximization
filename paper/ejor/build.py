"""Builds the EJOR version. Edit src_main.tex and src_supplement.tex, not the outputs.

References from one document to a label of the other are replaced by the printed number, so that each output
compiles alone. Run: python3 build.py"""
import pathlib, re, subprocess
here = pathlib.Path(__file__).parent
DOCS = {"src_main.tex": "exact_two_round_ejor", "src_supplement.tex": "supplement_ejor"}
labels = {s: set(re.findall(r"\\label\{([^}]+)\}", (here / s).read_text())) for s in DOCS}
assert not set.intersection(*labels.values())


def compile_(name, bib=False):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", name], cwd=here, stdout=subprocess.DEVNULL)
    if bib:
        subprocess.run(["bibtex", name], cwd=here, stdout=subprocess.DEVNULL)


numbers = {}
for final in (False, True):
    for src, out in DOCS.items():
        t = (here / src).read_text()
        for lab in set(re.findall(r"\\ref\{([^}]+)\}", t)) - labels[src]:
            if final:
                t = t.replace("\\ref{%s}" % lab, numbers[lab])   # KeyError = undefined everywhere
            else:
                t = t.replace("\\ref{%s}" % lab, "9.9")
        (here / f"{out}.tex").write_text(t)
        compile_(out, bib=True); compile_(out); compile_(out); compile_(out)
        aux = (here / f"{out}.aux").read_text()
        numbers.update(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", aux))
for out in DOCS.values():
    log = (here / f"{out}.log").read_text(errors="replace")
    print(re.search(r"Output written.*?\)", log, re.S).group(0).replace("\n", ""))
    print("\n".join(sorted(set(l for l in log.splitlines() if re.match(r"^!|.*undefined|.*multiply|Overfull", l)))))
