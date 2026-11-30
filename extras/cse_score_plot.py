"""
Compare the weighted expression cost ("score") of ODE-toolbox output with and without CSE.

Score = sum of ``weighted_expression_cost`` over all propagators and update expressions,
plus (with CSE) the cost of every CSE temporary and ``TEMPORARY_OVERHEAD`` per temporary --
the same accounting that ``_run_profitable_cse`` uses to accept/reject CSE.

Each variant is analysed twice: with the default choice of solver (top panel: propagators), and with
``disable_analytic_solver=True`` (bottom panel: right-hand sides for a numeric solver, for every model).
Singularity detection is disabled, so there is one set of expressions per solver.
"""

import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # repository root
sys.path.insert(0, REPO)

import odetoolbox
from odetoolbox.expression_optimisation import weighted_expression_cost, TEMPORARY_OVERHEAD

MODELS = {"iaf_psc_exp": "tests/iaf_psc_exp.json",
          "amat_symbolic": "tests/amat_symbolic.json",
          "hh_symbolic": "tests/hh_symbolic.json"}

# applied to every model for variants that do not set their own simplify_expression (see VARIANTS), overriding any
# "simplify_expression" option in the model file; set to None to use each file's own setting
#SIMPLIFY_EXPRESSION = "sympy.logcombine(sympy.powsimp(sympy.expand(expr)))"
SIMPLIFY_EXPRESSION = None

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

_IDENT = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_FUNCS = {"exp", "log", "sin", "cos", "tan", "sinh", "cosh", "tanh", "atan", "erf", "sqrt", "Abs", "Piecewise", "Min", "Max"}


def parse(s: str) -> sympy.Expr:
    local = {name: sympy.Symbol(name, real=True) for name in _IDENT.findall(s) if name not in _FUNCS}
    return sympy.parse_expr(s, local_dict=local)


CATEGORIES = ("propagators", "update_expressions")


def score_category(region: dict, key: str) -> dict:
    """score one category of expressions in one execution region, including the CSE temporaries belonging to it"""
    main = sum(weighted_expression_cost(parse(e)) for e in region.get(key, {}).values())
    temps = list(region.get("cse", {}).get(key, {}).values())
    temp_cost = sum(weighted_expression_cost(parse(e)) for e in temps)
    overhead = len(temps) * TEMPORARY_OVERHEAD
    return {"main": main, "temps": temp_cost, "overhead": overhead, "n_temps": len(temps),
            "total": main + temp_cost + overhead}


def score_solvers(solvers: list) -> dict:
    """returns {category: score}, summed across solver blocks (singularity detection is disabled, so one region per solver)"""
    out = {}
    for solver in solvers:
        assert "conditions" not in solver
        for key in CATEGORIES:
            s = score_category(solver, key)
            if key in out:
                for k in s:
                    out[key][k] += s[k]
            else:
                out[key] = s
    return out


# (key, legend label, disable_cse, preserve_expressions, simplify_expression or None for the default -- see SIMPLIFY_EXPRESSION)
VARIANTS = (("without CSE", "without CSE", True, False, None),
            ("CSE, sympy.simplify", "with CSE, simplify_expression=\"sympy.simplify(expr)\"", False, False, "sympy.simplify(expr)"),
            ("CSE, no simplification", "with CSE, simplify_expression=\"expr\"", False, False, "expr"),
            ("CSE, powsimp/factor_terms", "with CSE, simplify_expression=\"sympy.powsimp(sympy.factor_terms(sympy.powsimp(expr)))\"",
             False, False, "sympy.powsimp(sympy.factor_terms(sympy.powsimp(expr)))"),
            ("CSE, preserve_expressions", "with CSE, preserve_expressions=True", False, True, None))
BASELINE = VARIANTS[0][0]
PRESERVE = VARIANTS[-1][0]

NUMERIC_RHS = "numeric_update_expressions"     # update expressions when all variables are solved numerically

results = {}
for model, path in MODELS.items():
    with open(os.path.join(REPO, path)) as f:
        base_indict = json.load(f)
    results[model] = {}
    for key, _, disable_cse, preserve, simplify in VARIANTS:
        indict = json.loads(json.dumps(base_indict))
        simplify = simplify or SIMPLIFY_EXPRESSION
        if simplify is not None:
            indict.setdefault("options", {})["simplify_expression"] = simplify
        kwargs = dict(disable_stiffness_check=True, disable_cse=disable_cse, preserve_expressions=preserve,
                      disable_singularity_detection=True, disable_singularity_mitigation=True)
        solvers = odetoolbox.analysis(indict, **kwargs)
        outputs = {"": solvers}     # file name suffix -> solvers
        numeric_solvers = solvers
        if any("analytic" in solver["solver"] for solver in solvers):
            numeric_solvers = odetoolbox.analysis(indict, disable_analytic_solver=True, **kwargs)
            outputs["_numeric"] = numeric_solvers
        results[model][key] = score_solvers(solvers)
        results[model][key][NUMERIC_RHS] = score_solvers(numeric_solvers)["update_expressions"]
        for suffix, output in outputs.items():
            out_name = f"cse_output_{model}_{re.sub(r'[^A-Za-z0-9]+', '_', key).strip('_')}{suffix}.json"
            with open(os.path.join(OUT_DIR, out_name), "w") as f:
                json.dump(output, f, indent=2)

with open(os.path.join(OUT_DIR, "cse_scores.json"), "w") as f:
    json.dump(results, f, indent=2)

print(f"\n{'model':<14}{'category':<28}" + "".join(f"{k:>28}" for k, *_ in VARIANTS))
for model, r in results.items():
    for cat in CATEGORIES + (NUMERIC_RHS,):
        a = r[BASELINE][cat]["total"]
        cells = []
        for k, *_ in VARIANTS:
            v = r[k][cat]["total"]
            cells.append(f"{v:.0f}" + (f" ({100 * (v - a) / a:+.0f}%)" if k != BASELINE and a > 0 else ""))
        print(f"{model:<14}{cat:<28}" + "".join(f"{c:>28}" for c in cells))


# ---- plot: propagators of the analytic solver, and right-hand sides of the numeric solver ----

TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
# blue = baseline; the three CSE simplification variants are shades of orange, lighter = less simplification
# (bars are drawn in VARIANTS order, so the shades need not be monotonic left to right); green = preserve_expressions (hatched, since it is hard to tell from dark orange under deuteranopia)
STYLE = {"without CSE": ("#2a78d6", None),
         "CSE, no simplification": ("#f2a07a", None),
         "CSE, powsimp/factor_terms": ("#eb6834", None),
         "CSE, sympy.simplify": ("#b2461a", None),
         "CSE, preserve_expressions": ("#008300", "//")}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2})

models = list(results)
x = range(len(models))
w = 0.17
gap = 0.015
PANELS = ("propagators", NUMERIC_RHS)
PANEL_TITLES = {"propagators": "Analytic solver: propagators\n(computed once per step size h)",
                NUMERIC_RHS: "Numeric solver: update expressions\n(the ODE right-hand sides, evaluated per solver stage)"}

fig, axes = plt.subplots(2, 1, figsize=(10, 9))
for ax, cat in zip(axes, PANELS):
    # bars per model: preserve_expressions has no effect on propagators, so is only shown for the numeric solver; centre each group
    bars = {k: [] for k, *_ in VARIANTS}     # variant key -> [(x, value)]
    for i, m in enumerate(models):
        shown = [k for k, *_ in VARIANTS if k != PRESERVE or cat == NUMERIC_RHS]
        for j, k in enumerate(shown):
            bars[k].append((i + (j - (len(shown) - 1) / 2) * (w + gap), results[m][k][cat]["total"]))

    for k, legend_label, *_ in VARIANTS:
        if bars[k]:
            xs, vs = zip(*bars[k])
            color, hatch = STYLE[k]
            ax.bar(xs, vs, w, color=color, hatch=hatch, edgecolor="white", linewidth=0,
                   label=legend_label, zorder=3)

    ymax = max(v for b in bars.values() for _, v in b)
    for i, m in enumerate(models):
        a = results[m][BASELINE][cat]["total"]
        group = [(xv, v, k) for k in bars for xv, v in bars[k] if round(xv) == i]
        if all(v == 0 for _, v, _ in group):
            ax.text(i, 0.04 * ymax, "none\n(numeric solver only)", ha="center", va="bottom", color=TEXT2, fontsize=10)
            continue
        for xv, v, k in group:
            txt = f"{v:.0f}"
            if k != BASELINE and a > 0:
                txt += f"\n{'−' if v < a else '+'}{abs(100 * (a - v) / a):.0f}%" if v != a else "\n±0%"
            ax.text(xv, v + 0.015 * ymax, txt, ha="center", va="bottom", color=TEXT, fontsize=9,
                    linespacing=1.1)

    ax.set_title(PANEL_TITLES[cat], color=TEXT, fontsize=11)
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_xlim(-0.5, len(models) - 0.5)     # same in both panels, although the number of bars per group differs
    ax.set_ylim(0, ymax * 1.25)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

for ax in axes:
    ax.set_ylabel("Weighted operation cost (score)")
handles, labels = axes[1].get_legend_handles_labels()     # the bottom panel has all variants
fig.legend(handles, labels, frameon=False, loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.0), fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.86), h_pad=2.5)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT_DIR, f"cse_scores.{ext}"), dpi=200)
print("\nwrote", os.path.join(OUT_DIR, "cse_scores.png"))
