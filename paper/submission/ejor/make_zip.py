"""Packs the LaTeX source for submission: one .tex file (bibliography inlined) and the figures as PNG, nothing else.
Run paper/ejor/build.py first."""
import pathlib, re, shutil, subprocess, tempfile, zipfile
here = pathlib.Path(__file__).resolve().parent
src = here.parents[1] / "ejor"
NAME, DPI = "exact_two_round_ejor", "600"
tex = (src / f"{NAME}.tex").read_text()
nums = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", (src / f"{NAME}.aux").read_text()))
work = pathlib.Path(tempfile.mkdtemp())
out = work / "out"; out.mkdir()
run = lambda *c, cwd=work: subprocess.run(c, cwd=cwd, check=True, stdout=subprocess.DEVNULL)

def png(pdf, name):
    run("pdftoppm", "-r", DPI, "-png", "-singlefile", str(pdf), str(out / name))

def tikz_png(body, name):
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: nums[m.group(1)], body)
    (work / f"{name}.tex").write_text(
        r"\documentclass[11pt,border=2pt]{standalone}\usepackage{amsmath,amssymb,tikz}"
        r"\usetikzlibrary{arrows.meta,positioning,shapes.geometric,calc}\begin{document}" + body + r"\end{document}")
    run("pdflatex", "-interaction=nonstopmode", name)
    png(work / f"{name}.pdf", name)

example = (src / "figures/fig_e2_example.tex").read_text()
tikz_png(example, "fig2_algorithm")
tex = tex.replace(r"\resizebox{\linewidth}{!}{\input{figures/fig_e2_example.tex}}", r"\includegraphics[width=\linewidth]{fig2_algorithm.png}")
state = re.search(r"\\resizebox\{([\d.]+)\\linewidth\}\{!\}\{\s*(\\begin\{tikzpicture\}.*?\\end\{tikzpicture\})\s*\}", tex, re.S)
tikz_png(state.group(2), "fig1_transition")
tex = tex.replace(state.group(0), r"\includegraphics[width=%s\linewidth]{fig1_transition.png}" % state.group(1))
png(src / "figures/fig_e2_structure.pdf", "fig3_structure")
tex = tex.replace("figures/fig_e2_structure.pdf", "fig3_structure.png")
tex = re.sub(r"\\usepackage(\[[^]]*\])?\{tikz\}\n?|\\usetikzlibrary\{[^}]*\}\n?", "", tex)
bbl = (src / f"{NAME}.bbl").read_text()
tex = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", lambda m: bbl, tex)
assert not re.search(r"\\input\{|tikz|\\bibliography\{|figures/", tex)
(out / f"{NAME}.tex").write_text(tex)
with zipfile.ZipFile(here / f"{NAME}_latex.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(out.iterdir()):
        z.write(f, f.name)
shutil.rmtree(work)
