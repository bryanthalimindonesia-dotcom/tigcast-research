"""Write the paper's four figures as TikZ files, with every plotted value computed from the archive.

Usage: python make_figures.py   (run from this folder after python reproduce.py)
Reads numerical_results.json and visuelle/RESULTS.json from that folder and calls reproduce.py's
own predictive() and capstone() functions, so the figures cannot drift from the reported numbers.
"""
import importlib.util
import json
import sys
from pathlib import Path

ARCHIVE = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent).resolve()
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)
spec = importlib.util.spec_from_file_location('reproduce', ARCHIVE / 'reproduce.py')
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)
results = json.loads((ARCHIVE / 'numerical_results.json').read_text())
retail = json.loads((ARCHIVE / 'visuelle' / 'RESULTS.json').read_text())['paired_comparisons']


def minus(value, digits=3):
    text = f'{abs(value):.{digits}f}'
    return ('$-$' if value < 0 else '$+$') + text


# Figure 1: flow (no data).
(OUT / 'fig-flow.tex').write_text(r'''\begin{tikzpicture}[box/.style={draw,minimum width=2.75cm,minimum height=1.05cm,align=center,font=\small},>=stealth]
\node[box] (a) at (0,0) {Paid offer\\[-1pt]\footnotesize $k$ paid among $n$};
\node[box] (b) at (3.45,0) {Update rate\\[-1pt]\footnotesize Beta$(a,b)$};
\node[box] (c) at (6.9,0) {Predict buyers\\[-1pt]\footnotesize $N$ further people};
\node[box] (d) at (10.35,0) {Choose order\\[-1pt]\footnotesize value and cash};
\draw[->] (a) -- (b); \draw[->] (b) -- (c); \draw[->] (c) -- (d);
\draw[->,dashed,tiggrey] (3.45,-1.35) -- (b.south);
\node[font=\footnotesize,text=tiggrey] at (3.45,-1.6) {optional historical rate $\rho$ and weight $m$};
\end{tikzpicture}
''')

# Figure 2: change in regret, exact and simulated, uniform prior.
names = [('Aligned', 'Pattern holds'), ('Uninformative', 'Groups equal'), ('Conflicting', 'Pattern reverses')]
x0, scale = 3.2, 10.2 / 120  # cm at -60 thousand; cm per thousand rupiah
X = lambda thousand: x0 + (thousand + 60) * scale
lines = [r'\begin{tikzpicture}[font=\footnotesize]']
y = 0.0
rows = []
for key, title in names:
    lines.append(rf'\node[anchor=east,font=\footnotesize\itshape] at ({x0 - 0.7:.3f},{y:.3f}) {{{title}}};')
    y -= 0.5
    for policy, label, colour in (('broad', 'Pooled', 'black'), ('matched', 'Matched', 'tigred')):
        world = results['worlds'][key][policy]
        exact = world['enumeration']['mean_regret_difference'] / 1000
        sim = world['simulation']['mean_regret_difference'] / 1000
        lo, hi = (v / 1000 for v in world['simulation']['mc_interval_95'])
        lines.append(rf'\node[anchor=east] at ({x0 - 0.3:.3f},{y:.3f}) {{{label}}};')
        lines.append(rf'\draw[tiggrey] ({X(lo):.3f},{y - 0.12:.3f}) -- ({X(hi):.3f},{y - 0.12:.3f}); \draw[tiggrey] ({X(lo):.3f},{y - 0.19:.3f}) -- ({X(lo):.3f},{y - 0.05:.3f}); \draw[tiggrey] ({X(hi):.3f},{y - 0.19:.3f}) -- ({X(hi):.3f},{y - 0.05:.3f});')
        lines.append(rf'\draw[tiggrey,fill=white] ({X(sim):.3f},{y - 0.12:.3f}) circle (0.06);')
        lines.append(rf'\node[diamond,fill={colour},inner sep=0pt,minimum size=0.17cm] at ({X(exact):.3f},{y + 0.04:.3f}) {{}};')
        rows.append((title, label, exact, sim))
        y -= 0.5
bottom = y - 0.15
lines.append(rf'\draw ({X(0):.3f},0.25) -- ({X(0):.3f},{bottom:.3f});')
lines.append(rf'\draw ({X(-60):.3f},{bottom:.3f}) -- ({X(60):.3f},{bottom:.3f});')
for tick in range(-60, 61, 20):
    lines.append(rf'\draw ({X(tick):.3f},{bottom:.3f}) -- ({X(tick):.3f},{bottom - 0.08:.3f}) node[below] {{${tick}$}};')
lines.append(rf'\node[font=\footnotesize\itshape,text=tiggrey,anchor=east] at ({X(0) - 0.1:.3f},{bottom + 0.18:.3f}) {{$\leftarrow$ borrowing helps}};')
lines.append(rf'\node[font=\footnotesize\itshape,text=tiggrey,anchor=west] at ({X(0) + 0.1:.3f},{bottom + 0.18:.3f}) {{borrowing hurts $\rightarrow$}};')
lines.append(rf'\node at ({X(0):.3f},{bottom - 0.85:.3f}) {{Change in expected regret (thousand Rp per decision)}};')
lines.append(rf'\node[diamond,fill=black,inner sep=0pt,minimum size=0.17cm] at ({X(-50):.3f},0.75) {{}}; \node[anchor=west] at ({X(-48.5):.3f},0.75) {{exact, all 41 pilots}};')
lines.append(rf'\draw[tiggrey] ({X(-12):.3f},0.75) -- ({X(-4):.3f},0.75); \draw[tiggrey,fill=white] ({X(-8):.3f},0.75) circle (0.06); \node[anchor=west] at ({X(-3):.3f},0.75) {{640 simulated pilots, approximate 95\% interval}};')
lines.append(r'\end{tikzpicture}')
(OUT / 'fig-regret.tex').write_text('\n'.join(lines) + '\n')

# Figure 3: Section 5 sensitivity, computed with reproduce.capstone() and reproduce.predictive().
pilot = rep.predictive(200, 4, 48)
with_ref = {h: rep.predictive(200, 4 + 5 * 3 / h, 48 + 5 * (1 - 3 / h)) for h in (16, 17)}
coords = lambda pmf: ' '.join(f'({d},{p:.6f})' for d, p in enumerate(pmf) if d <= 60)
steps = [i / 4 for i in range(51)]  # weights 0 to 12.5 in quarter units, as the web form allows


def threshold(h):
    """Smallest quarter-unit weight at which ordering 24 has positive expected value."""
    for m in steps:
        if rep.capstone(h, m)['value_order24'] > 0:
            return m
    return None


hs = [8 + i * 0.05 for i in range(401)]
edge = [(h, threshold(h)) for h in hs]
edge = [(h, m) for h, m in edge if m is not None]
assert threshold(16) <= 5 < threshold(17), 'h=16 must order and h=17 must wait at weight 5'
edge_coords = ' '.join(f'({h:.2f},{m:.2f})' for h, m in edge)
last_h = edge[-1][0]
(OUT / 'fig-sensitivity.tex').write_text(rf'''\begin{{tikzpicture}}
\begin{{axis}}[name=a,width=6.6cm,height=5cm,xmin=0,xmax=60,ymin=0,ymax=0.065,xtick={{0,12,24,36,48,60}},ytick={{0,0.02,0.04,0.06}},
  yticklabel style={{/pgf/number format/fixed,/pgf/number format/precision=2}},scaled y ticks=false,axis lines=left,clip=false,
  xlabel={{Paid buyers among the next 200}},ylabel={{Probability}},title={{(a) Distribution of future buyers}},
  tick label style={{font=\footnotesize}},label style={{font=\footnotesize}},title style={{font=\footnotesize}}]
\addplot[black,thick,smooth] coordinates {{{coords(pilot)}}};
\addplot[tigred,thick,smooth] coordinates {{{coords(with_ref[16])}}};
\addplot[tigred,thick,dashed,smooth] coordinates {{{coords(with_ref[17])}}};
\draw[tiggrey,densely dotted] (axis cs:24,0) -- (axis cs:24,0.065);
\node[font=\scriptsize,text=tiggrey,anchor=west] at (axis cs:24.5,0.062) {{24-shirt limit}};
\node[font=\scriptsize,anchor=west] at (axis cs:2,0.0605) {{paid pilot only}};
\node[font=\scriptsize,text=tigred,anchor=west,align=left] at (axis cs:33,0.045) {{with reference,\\$h=16$ (solid),\\$h=17$ (dashed)}};
\end{{axis}}
\begin{{axis}}[at={{(a.east)}},anchor=west,xshift=1.3cm,width=6.6cm,height=5cm,xmin=8,xmax=28,ymin=0,ymax=12.5,
  xtick={{8,12,16,20,24,28}},ytick={{0,2.5,5,7.5,10,12.5}},axis lines=left,xlabel={{Assumed shoppers per shop, $h$}},ylabel={{Weight $m$}},
  title={{(b) Best feasible order}},tick label style={{font=\footnotesize}},label style={{font=\footnotesize}},title style={{font=\footnotesize}}]
\addplot[draw=none,fill=black!10,const plot] coordinates {{{edge_coords} ({last_h:.2f},12.5) (8,12.5) (8,{edge[0][1]:.2f})}} -- cycle;
\addplot[black,const plot] coordinates {{{edge_coords}}};
\draw[tiggrey,densely dashed] (axis cs:8,5) -- (axis cs:28,5);
\fill[tigred] (axis cs:16,5) circle (2.2pt); \draw[tigred,fill=white] (axis cs:17,5) circle (2.2pt);
\node[font=\scriptsize,text=tigred,anchor=south east] at (axis cs:16,5.2) {{16}};
\node[font=\scriptsize,text=tigred,anchor=north west] at (axis cs:17,4.8) {{17}};
\node[font=\footnotesize\itshape] at (axis cs:11.5,10.5) {{order 24}};
\node[font=\footnotesize\itshape] at (axis cs:24,2.2) {{wait}};
\end{{axis}}
\end{{tikzpicture}}
''')

# Figure 4: VISUELLE paired differences with launch-date bootstrap intervals.
pairs = [('Photo vs category median', retail['image_minus_category']),
         ('Photo + tags vs tags', retail['tags_image_equal_minus_tags_equal'])]
Xr = lambda v: 4.2 + (v + 0.065) * (6.0 / 0.09)
lines = [r'\begin{tikzpicture}[font=\footnotesize]']
for i, (label, row) in enumerate(pairs):
    yy = -0.9 * i
    lines.append(rf'\node[anchor=east] at (3.9,{yy:.2f}) {{{label}}};')
    lines.append(rf'\draw ({Xr(row["lower"]):.3f},{yy:.2f}) -- ({Xr(row["upper"]):.3f},{yy:.2f}); \draw ({Xr(row["lower"]):.3f},{yy - 0.1:.2f}) -- ({Xr(row["lower"]):.3f},{yy + 0.1:.2f}); \draw ({Xr(row["upper"]):.3f},{yy - 0.1:.2f}) -- ({Xr(row["upper"]):.3f},{yy + 0.1:.2f});')
    lines.append(rf'\fill[tigred] ({Xr(row["mae_difference"]):.3f},{yy:.2f}) circle (0.075);')
    lines.append(rf'\node[anchor=west] at (10.6,{yy:.2f}) {{{minus(row["mae_difference"])} ({minus(row["lower"])} to {minus(row["upper"])})}};')
axis_y = -1.55
lines.append(rf'\draw[tiggrey,densely dashed] ({Xr(0):.3f},0.45) -- ({Xr(0):.3f},{axis_y:.2f});')
lines.append(rf'\draw ({Xr(-0.06):.3f},{axis_y:.2f}) -- ({Xr(0.02):.3f},{axis_y:.2f});')
for tick in (-0.06, -0.04, -0.02, 0.0, 0.02):
    label = f'{tick:.2f}'.replace('-', '$-$') if tick < 0 else f'{tick:.2f}'
    lines.append(rf'\draw ({Xr(tick):.3f},{axis_y:.2f}) -- ({Xr(tick):.3f},{axis_y - 0.08:.2f}) node[below] {{{label}}};')
lines.append(rf'\node at ({Xr(-0.02):.3f},{axis_y - 0.75:.2f}) {{Change in MAE (units per initial shop)}};')
lines.append(r'\end{tikzpicture}')
(OUT / 'fig-retail.tex').write_text('\n'.join(lines) + '\n')

print('Figure 2 rows (thousand Rp, exact / simulated):')
for title, label, exact, sim in rows:
    print(f'  {title:16s} {label:8s} {exact:+8.3f} {sim:+8.3f}')
print('Figure 3 weight needed at h = 10, 16, 17, 20:', [threshold(h) for h in (10, 16, 17, 20)])
print('Figure 4:', [(label, round(r['mae_difference'], 4), round(r['lower'], 4), round(r['upper'], 4)) for label, r in pairs])
