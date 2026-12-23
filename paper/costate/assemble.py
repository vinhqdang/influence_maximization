"""Assemble costate_index_control.tex from the new parts and reused blocks of the
earlier manuscript (paper/eswa/backfire_influence_control.tex)."""
import pathlib, re
here = pathlib.Path(__file__).parent
old = (here.parent / "eswa" / "backfire_influence_control.tex").read_text().split("\n")
def blk(a, b):  # 1-based inclusive
    return "\n".join(old[a - 1:b]) + "\n"
def sub(text, pairs):
    for a, b in pairs:
        assert a in text, f"pattern not found: {a[:60]!r}"
        text = text.replace(a, b)
    return text

front = (here / "sections/01_front.tex").read_text()
related_new = (here / "sections/02_related_new.tex").read_text()
costate = (here / "sections/04_twostep.tex").read_text() + "\n" + (here / "sections/04b_policy.tex").read_text()
rest = ((here / "sections/05a_setup.tex").read_text() + (here / "sections/05b_results.tex").read_text()
        + (here / "sections/06_discussion.tex").read_text())
stationary = (here / "sections/03_stationary.tex").read_text()

related = sub(blk(219, 305), [
    ("for non-submodular objectives, which we apply.", "for non-submodular objectives."),
    ("which we adopt as an\nobjective. Our controller is an index policy for a restless multi-armed\nbandit; it specialises the Lagrangian template of Killian et\nal.~\\cite{killian2021beyond} to a two-state, three-action arm.",
     "which we adopt as an\nobjective. Our baseline index policy specialises the Lagrangian template\nof Killian et al.~\\cite{killian2021beyond} to a two-state, three-action\narm, and the per-node problem behind it supplies the terminal value of\nour policy."),
    ("which is what the spillover correction of\nSection~\\ref{sec:spillover} addresses approximately.",
     "which is what the exact two-round objective of\nSection~\\ref{sec:exact} accounts for."),
    ("so we do not run it; the spillover\ncorrection plays the corresponding role in our controller.",
     "so we do not run it."),
    ("the\nplanners and IMM variants we use as references know the true parameters\nand are given the same per-round action structure.",
     "the\nrepeated-greedy planners we use as references are given the same\nper-round action structure."),
]) + related_new

model = sub(blk(306, 387), [
    ("this per-node marginal is the reward weight MF-BWI-Fair uses\n(Section~\\ref{sec:fairness-fix}).",
     "this per-node marginal is the reward weight the controllers use\n(Section~\\ref{sec:fairness-weights})."),
])
local = blk(388, 475)
_i = local.index("The non-monotonicity\nconcerns deactivation only.") if "The non-monotonicity\nconcerns deactivation only." in local else local.index("The non-monotonicity")
_j = local.index("Since $m$ is an integer on a graph, the condition of item~1, which")
local = local[:_i] + stationary.rstrip("\n").rsplit("Since $m$ is an integer", 1)[0] + local[_j:]
seeding = blk(506, 555) + "\n" + blk(618, 633)
control = sub(blk(634, 720), [
    ("indirectly, and Section~\\ref{sec:results-robust} tests the controller\nwith fixed, wrongly scaled parameters instead.",
     "indirectly; we do not treat that case (Section~\\ref{sec:limits})."),
    ("\\textbf{Surrogate.} MF-BWI-Fair does not solve this problem. Each round it\nreplaces it by",
     "\\textbf{Per-node priced problem.} A per-node index policy does not solve\nthis problem. Each round it replaces it by"),
    ("correction of Section~\\ref{sec:spillover} is a first-order repair of\nthe second.",
     "correction of Section~\\ref{sec:baselines} is a first-order repair of\nthe second."),
    ("which lets the controller rank all nodes with one\nclosed-form evaluation each.",
     "which lets a controller rank all nodes with one\nclosed-form evaluation each and gives the budget price and the terminal\nvalue used in Section~\\ref{sec:terminal}."),
])
control = control.replace("The proof is in \\ref{sec:index}", "The proof is in Appendix~\\ref{sec:index}")

graphs_par = blk(989, 1012)
graphs_tab = sub(blk(1014, 1045).replace("& 4/16/64 \\\\", "& 16/64 \\\\").replace("& 4/16 \\\\", "& 16 \\\\"), [
    ("RG lists the repeated-greedy sample counts that\nwere run. ``15 (4)\'\': 15 trials at full budget, 4 in the reduced\nconfiguration (Appendix~\\ref{app:onefactor}).",
     "RG and Trials describe the\nstored runs of the earlier battery (Appendix~\\ref{app:labels}): sample counts of\nrepeated greedy with true parameters and number of trials, of which the first four (two on ca-GrQc)\nare the development set. The main comparison uses four new trials on every graph."),
    ("& 15 (4) &", "& 15 &"),
    ("\\footnotesize\n\\setlength{\\tabcolsep}{3pt}", "\\scriptsize\n\\setlength{\\tabcolsep}{2pt}"),
])

rest = sub(rest, [("__GRAPHS_PARAGRAPH__", graphs_par), ("__GRAPHS_TABLE__", graphs_tab)])
body, back = rest.split("\\backmatter")

appendix = sub(blk(1876, 1985), [
    ("Given the belief field (Section~\\ref{sec:algorithm}), each\nnode's per-round control problem",
     "Given the natural transition probabilities at the observed state, each\nnode's per-round control problem"),
])
settings = ("\\section{Per-graph settings}\\label{app:settings}\n\n"
    "All runs make $T=31$ decisions. The per-round budget is $B=100$ on the main\n"
    "benchmark, the real graphs and the $n=500$ families, $B=50$ on\n"
    "\\texttt{small\\_sbm}, $B=125$ on \\texttt{barabasi\\_albert} and $B=200$ on\n"
    "\\texttt{large\\_sbm} and \\texttt{large\\_community\\_sbm}. The earlier\n"
    "all-graph runs of Appendix~\\ref{app:labels} use the stored $\\beta$ sweep of each graph: six values\n"
    "($0,0.1,0.2,0.3,0.5,0.7$) on the main benchmark and the real graphs, and\n"
    "four ($0,0.15,0.3,0.5$) on the other graphs, with the lapse rate fixed\n"
    "at the value of that sweep ($q=0.05$ on the main benchmark, the two\n"
    "larger real networks and the controlled families; the remaining values\n"
    "are in the repository). The development set is the first four stored\n"
    "trials of each sweep (two trials and four $\\beta$ values on ca-GrQc)\n"
    "and the held-out set trials 4--7 where stored references exist (two\n"
    "trials on \\texttt{large\\_community\\_sbm} and email-Eu-core), with the\n"
    "parameters and random seeds of the stored baseline runs. The\n"
    "spread is averaged over the 30 states that follow decisions 2 to 31\n"
    "(Section~\\ref{sec:setup}); the repository calls this configuration $T=30$. The results were produced with the\n"
    "repository at the commit that adds\n"
    "\\texttt{experiments/results\\_revision/e2\\_battery}.\n")

doc = (front + related + model + local + seeding + control + costate + body
       + "\\backmatter" + back
       + "\n\\begin{appendices}\n\n" + appendix + "\n" + settings + "\n" + (here / "sections/07_labels_appendix.tex").read_text() + "\n\\end{appendices}\n\n"
       + "\\bibliography{references}\n\n\\end{document}\n")
doc = doc.replace("\\ref{app:experiments}", "Appendix~\\ref{app:settings}")
for _a, _b in [
    ("Non-progressive variants lose submodularity under threshold\nrules~\\cite{chan2015influence,fazli2011nonprogressive}, keep it under an\nengineered rule~\\cite{golnari2014revisiting},",
     "Non-progressive variants have been studied under threshold\nrules~\\cite{chan2015influence,fazli2011nonprogressive}, under a rule\ndesigned to keep submodularity~\\cite{golnari2014revisiting},"),
    ("Treat $m\\ge0$ as continuous and let $\\beta>0$ and $0<q<1$.",
     "Treat $m\\ge0$ as continuous and let $0<p<1$, $0<\\beta\\le1$ and $0<q<1$."),
    ("With backfire the spread is in fact not submodular in general.", "With backfire the spread need not be submodular."),
    ("an action has either sign and depends on the neighbours' states, and the\nsubmodularity used by Zhang and Wang fails\n(Proposition~\\ref{prop:nonsubmodular}).",
     "an action has either sign and depends on the neighbours' states, and the\nspread need not be submodular (Proposition~\\ref{prop:nonsubmodular}), so a\nstructural property of that kind is not available."),
    ("The surrogate is re-solved every round from the observed\nstate, so its errors do not accumulate in the way an open-loop plan's\nwould.",
     "The surrogate is re-solved every round from the observed\nstate, which corrects the predicted state but not the approximations in the\nobjective; we claim no guarantee for the resulting closed loop."),
]:
    assert _a in doc, _a[:60]
    doc = doc.replace(_a, _b)
# sn-jnl wraps tables in threeparttable: inline the table bodies and drop \resizebox
doc = re.sub(r"\\input\{tables/(\w+)\}", lambda m: (here / f"tables/{m.group(1)}.tex").read_text().rstrip(), doc)
doc = doc.replace("\\resizebox{\\linewidth}{!}{%\n", "").replace("\\end{tabular}}", "\\end{tabular}")
doc = doc.replace("Index (\\texttt{mf})", "Index").replace("Index+S (\\texttt{mf\\_s})", "Index+S")
doc = doc.replace("actions). \\ref{sec:index} gives the four", "actions). This appendix gives the four")
doc = doc.replace("\\subsection{Consequences for seeding: what carries over from influence maximization}", "\\subsection{What carries over from influence maximization}")
def _wrap(m):
    # sn-jnl redefines tabular inside table floats, so a wide tabular is typeset in a
    # box before the float and scaled down there only if it exceeds the line width.
    block = m.group(0)
    k0 = block.index("\\begin{tabular}")
    k1 = block.index("\\end{tabular}") + len("\\end{tabular}")
    tab = block[k0:k1]
    inner = ("\\begin{tabular}{@{}c@{}}\n\\ifdim\\wd\\widetabbox>\\linewidth\\resizebox{\\linewidth}{!}{\\usebox{\\widetabbox}}"
             "\\else\\usebox{\\widetabbox}\\fi\n\\end{tabular}")
    head = block[:k0].replace("\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n", "")
    return ("\\begin{lrbox}{\\widetabbox}\\footnotesize\\setlength{\\tabcolsep}{3pt}%\n" + tab
            + "%\n\\end{lrbox}\n" + head + inner + block[k1:])
doc = re.sub(r"\\begin\{table\}(?:(?!\\end\{table\}).)*?\\scriptsize\n.*?\\end\{table\}", _wrap, doc, flags=re.S)
def _tab(m):
    body = (here / f"tables/tab_e2_{m.group(1)}.tex").read_text()
    body = "\n".join(l for l in body.splitlines() if not l.startswith("%"))
    for x, y in [(" (\\texttt{ts\\_opt})", ""), ("CI (costate)", "CI"), ("Index (\\texttt{mf})", "Index"),
                 ("Index+S (\\texttt{mf\\_s})", "Index+S"), (" (part V)", ""), (" (part A)", ""), (" (part S)", ""),
                 ("in part V (", "in the held-out validation ("), ("and part A (", "and the all-graph comparison ("),
                 ("Part V", "Validation"), ("Part A, all trials", "All graphs"), (" (part A, all trials)", " (all graphs)"),
                 ("for the 19 graphs of part A", "for the 19 graphs"), ("over the part A E2 runs", "over the E2 runs of the all-graph comparison"),
                 ("Global pooling (E2/global pooling)", "Global pooling"), ("Beta(1,1) learning (E2/Beta(1,1))", "Beta(1,1) estimates"),
                 ("No recomputation (E2-static)", "No recomputation (E2-static)"),
                 ("E2 vs E2/global pooling", "E2 vs E2, global pooling"), ("E2 vs E2/Beta(1,1)", "E2 vs E2, Beta(1,1)"),
                 ("E2 vs CI/\\\\global pooling", "E2 vs CI,\\\\global pooling"),
                 ("; E2-true vs RG$_{16}$ gives means only", ""), (" E2 is the incremental greedy of part T2.", " E2 uses the local updates of Section~\\ref{sec:complexity}."), ("measured timings come from this battery,", "measured timings come from the runs of this paper,"), ("per run in part V (", "per run in the validation ("), ("The last three rows of each panel", "The last three rows")]:
        body = body.replace(x, y)
    if m.group(1) == "allgraphs":
        # two panels -> two floats, so that neither is taller than a page
        a, b = body.split("\\medskip")
        a = a.rstrip() + "\n\\end{table}\n"
        b = ("\\begin{table}[t]\n\\caption{All control graphs, continued: E2 against CI and E2-static with the same "
             "learning (95\\% $t$-intervals over jobs), and E2-true against RG$_{16}$ (means). Rows and trial sets as in "
             "Table~\\ref{tab:allgraphs}.}\n\\label{tab:allgraphs2}\n\\scriptsize\n\\setlength{\\tabcolsep}{2pt}\n" + b.lstrip())
        body = a + "\n" + b
    if m.group(1) in ("validation",):
        note = " Original node numbering."
        lines = body.split("\n")
        for i, l in enumerate(lines):
            if l.startswith("\\caption{") and l.rstrip().endswith("}"):
                lines[i] = l.rstrip()[:-1] + note + "}"
        body = "\n".join(lines)
    if m.group(1) in ("fresh", "neutral", "matched", "stress", "validation"):  # wide: scale to the line width
        body = re.sub(r"\\begin\{table\}(?:(?!\\end\{table\}).)*?\\scriptsize\n.*?\\end\{table\}", _wrap, body, flags=re.S)
    return body
doc = re.sub(r"__TAB_(\w+)__", _tab, doc)
import sys
for _k in ("part V", "part A", "part S", "__TAB", "__GRAPHS"):
    for _l in doc.splitlines():
        if _k in _l: print("LEFTOVER", _k, _l[:150], file=sys.stderr)
(here / "exact_two_round_control.tex").write_text(doc)
print("written", len(doc.split("\n")), "lines")
