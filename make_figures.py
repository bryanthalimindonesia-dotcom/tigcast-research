"""Write the paper's five figures as TikZ files, with every plotted value computed from the archive.

Usage: python make_figures.py   (run from this folder)
Calls reproduce.py's own functions and reads visuelle/RESULTS.json and real_shoppers/RESULTS.json, so the figures cannot drift
from the reported numbers.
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
retail = json.loads((ARCHIVE / 'visuelle' / 'RESULTS.json').read_text())['paired_comparisons']
shoppers = json.loads((ARCHIVE / 'real_shoppers' / 'RESULTS.json').read_text(encoding='utf-8'))


def minus(value, digits=3):
    text = f'{abs(value):.{digits}f}'
    return ('$-$' if value < 0 else '$+$') + text


def write(name, text):
    (OUT / name).write_text(text, encoding='utf-8', newline='\n')


def rp(v):
    return ('$-$' if v < 0 else '$+$') + f'Rp{abs(round(v)):,}'


def value(h, m):
    return rep.capstone(h, m)['value_order24']


def pts(pairs, digits=3):
    return ' '.join(f'({x:.3f},{y:.{digits}f})' for x, y in pairs)


AXIS = ('anchor=south west,scale only axis,clip=false,axis x line*=bottom,axis y line*=left,axis line style={black!60},'
        'tick align=outside,tick style={black!60,line width=.4pt},major tick length=2.5pt,tick label style={font=\\footnotesize}')


# Figure 1: the value of ordering 24 for each assumed audience of the older shirt.
vals = {h: value(h, 5) for h in range(8, 31)}
pilot = value(10, 0)
assert vals[16] > 0 > vals[17] and round(vals[16]) == 14791 and round(vals[17]) == -6838 and round(pilot) == -223396
every = pts((h, v / 1000) for h, v in vals.items())
up = pts((h, v / 1000) for h, v in vals.items() if v > 0)
down = pts((h, v / 1000) for h, v in vals.items() if v < 0)
write('fig-main.tex', rf'''\begin{{tikzpicture}}[font=\footnotesize]
\path[use as bounding box] (0,0) rectangle (13.97,6.2);
\node[anchor=north west,inner sep=0] at (0,6.2) {{Expected value of ordering 24 shirts (thousand rupiah)}};
\begin{{axis}}[at={{(1.0cm,1.0cm)}},{AXIS},width=12.9cm,height=4.6cm,xmin=7.5,xmax=30.5,ymin=-300,ymax=370,
  xtick={{8,10,12,14,16,18,20,22,24,26,28,30}},ytick={{-200,0,200}},yticklabels={{$-200$,0,$+200$}}]
\draw[black,line width=.7pt] (axis cs:7.5,0) -- (axis cs:30.5,0);
\draw[black!60,line width=.5pt,dashed] (axis cs:7.5,{pilot / 1000:.3f}) -- (axis cs:30.5,{pilot / 1000:.3f});
\addplot[black!50,line width=.5pt] coordinates {{{every}}};
\addplot[only marks,mark=*,mark size=2pt,black] coordinates {{{up}}};
\addplot[only marks,mark=*,mark size=2pt,mark options={{draw=black,fill=white,line width=.6pt}}] coordinates {{{down}}};
\node[anchor=south east,font=\footnotesize\itshape,inner xsep=0] at (axis cs:30.5,4) {{order 24}};
\node[anchor=north east,font=\footnotesize\itshape,inner xsep=0] at (axis cs:30.5,-4) {{order none}};
\draw[black!60,line width=.4pt] (axis cs:16.18,26) -- (axis cs:17.35,118);
\node[anchor=south west,align=left,inner sep=1pt] at (axis cs:17.3,118) {{16 people: {rp(vals[16])}, so order 24}};
\draw[black!60,line width=.4pt] (axis cs:16.8,-18) -- (axis cs:15.75,-96);
\node[anchor=north east,align=right,inner sep=1pt] at (axis cs:15.9,-98) {{17 people: {rp(vals[17])}, so order none}};
\node[anchor=north east,inner xsep=0,inner ysep=2pt] at (axis cs:30.5,{pilot / 1000:.3f}) {{pre-order alone, nothing borrowed: {rp(pilot)}, so order none}};
\end{{axis}}
\node[anchor=south,inner sep=0] at (7.45,0.02) {{People assumed to have seen the older shirt in each shop, $h$}};
\end{{tikzpicture}}
''')

# Figure 2: what a right match saves and what a wrong match costs, by weight.
RATES = rep.WORLD_RATES


def sweep(a0, b0, weights=range(1, 21)):
    base = rep.expected_regret(RATES['Aligned'], lambda k, c: rep.prior_order(k, a0, b0, 0, 0))
    rows = []
    for m in weights:
        right = rep.expected_regret(RATES['Aligned'], lambda k, c: rep.prior_order(k, a0, b0, c, m)) - base
        wrong = rep.expected_regret(RATES['Conflicting'], lambda k, c: rep.prior_order(k, a0, b0, c, m)) - base
        rows.append((m, -right / 1000, wrong / 1000))
    return rows


panels = [('Uniform prior, Beta$(1,1)$', sweep(1, 1)), ('Jeffreys prior, Beta$(0.5,0.5)$', sweep(0.5, 0.5)), ('Beta$(1,9)$, mean 10\\%', sweep(1, 9))]
for _, rows in panels:
    assert all(cost > saved for m, saved, cost in rows if m >= 5)
assert round(1000 * panels[0][1][9][1]) == 41894 and round(1000 * panels[0][1][9][2]) == 60760
body = [r'\begin{tikzpicture}[font=\footnotesize]', r'\path[use as bounding box] (0,0) rectangle (13.97,5.55);',
        r'\node[anchor=north west,inner sep=0] at (0,5.55) {Thousand rupiah per decision};']
for i, (title, rows) in enumerate(panels):
    x = 0.75 + i * 4.52
    ylab = '{0,50,100,150}' if i == 0 else '{}'
    body.append(rf'''\begin{{axis}}[at={{({x:.2f}cm,1.0cm)}},{AXIS},width=4.05cm,height=3.45cm,xmin=0,xmax=21,ymin=0,ymax=158,
  xtick={{1,5,10,15,20}},ytick={{0,50,100,150}},yticklabels={ylab},ymajorgrids,grid style={{black!14,line width=.3pt}}]
\draw[black!45,line width=.4pt] (axis cs:10,0) -- (axis cs:10,158);
\addplot[black!55,line width=.6pt,mark=*,mark size=1.3pt,mark options={{draw=black!70,fill=white,line width=.5pt}}] coordinates {{{pts((m, s) for m, s, _ in rows)}}};
\addplot[black,line width=.6pt,mark=*,mark size=1.3pt] coordinates {{{pts((m, w) for m, _, w in rows)}}};
\node[anchor=south west,inner sep=0] at (axis cs:0,166) {{{title}}};''')
    if i == 0:
        body.append(r'\node[anchor=south east,align=right,inner sep=0] at (axis cs:20.8,121) {a wrong\\match costs};'
                    r'\node[anchor=north east,align=right,inner sep=0] at (axis cs:20.8,42) {a right\\match saves};')
    body.append(r'\end{axis}')
body += [r'\node[anchor=south,inner sep=0] at (7.3,0.02) {Weight given to the older product, $m$ (people)};', r'\end{tikzpicture}', '']
write('fig-regret.tex', '\n'.join(body))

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

# Figure 4: real later buyers against both forecasts, from the check on real shoppers.
later = shoppers['studies'][0]['sets']['new, later']; first, careful = 'Tigcast today, Beta(1, 1)', 'Learned start, discounted'
rows = [r for r in later['by k'] if r['k'] <= 9]
at = lambda key: ' '.join(f"({r['k']},{key(r):.2f})" for r in rows)
bars = ' '.join(f"({r['k']},{r['real average']:.2f}) +- (0,{r['real 10 to 90%'][1] - r['real average']:.2f}) -= (0,{r['real average'] - r['real 10 to 90%'][0]:.2f})" for r in rows)
write('fig-shoppers.tex', rf'''\begin{{tikzpicture}}[font=\footnotesize]
\begin{{axis}}[width=11.6cm,height=6.2cm,xmin=-0.6,xmax=11.6,ymin=0,ymax=42,xtick={{0,1,...,9}},ytick={{0,10,20,30,40}},axis lines=left,clip=false,
  xlabel={{Buyers among the first 50 visitors, $k$}},ylabel={{Buyers among the next 200}},tick label style={{font=\footnotesize}},label style={{font=\footnotesize}}]
\addplot[tiggrey!60,only marks,mark=none,error bars/.cd,y dir=both,y explicit,error mark=none,error bar style={{line width=.6pt}}] coordinates {{{bars}}};
\addplot[black,thick,dashed] coordinates {{{at(lambda r: r[first]['average'])}}};
\addplot[tigred,thick] coordinates {{{at(lambda r: r[careful]['average'])}}};
\addplot[black,only marks,mark=*,mark size=2pt] coordinates {{{at(lambda r: r['real average'])}}};
\node[anchor=west] at (axis cs:9.2,38.6) {{original model}};
\node[anchor=west] at (axis cs:9.2,26.2) {{careful version}};
\node[anchor=west] at (axis cs:9.2,20.4) {{what happened}};
\end{{axis}}
\end{{tikzpicture}}
''')

# Figure 5: VISUELLE paired differences with launch-date bootstrap intervals.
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

print('Figure 3 weight needed at h = 10, 16, 17, 20:', [threshold(h) for h in (10, 16, 17, 20)])
print('Figure 5:', [(label, round(r['mae_difference'], 4), round(r['lower'], 4), round(r['upper'], 4)) for label, r in pairs])
