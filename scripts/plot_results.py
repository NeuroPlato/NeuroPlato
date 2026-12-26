"""Draw the README results rings (assets/fig/results_{light,dark}.svg) from the numbers reported in the paper.

The PNGs in assets/fig were rendered from these SVGs with a headless browser at 2x scale.
"""
import math

GROUPS = [  # species, [(signal, dataset, top-1 %, candidates, colour light, colour dark)]
    ("Human", [("EEG", "THINGS-EEG2", 97.4, 200, "#2a78d6", "#4b93ea"),
               ("MEG", "THINGS-MEG", 81.8, 200, "#eb6834", "#f07b4b"),
               ("fMRI", "THINGS-fMRI", 94.0, 100, "#b23e5b", "#d9627f")]),
    ("Macaque", [("MUA", "TVSD", 100.0, 100, "#1baf7a", "#2cc48d"),
                 ("LFP", "TVSD", 100.0, 100, "#b384e6", "#c19bec")]),
    ("Mouse", [("Calcium", "Du et al. 2025", 38.5, 500, "#e0b000", "#efc432"),
               ("Spikes", "MTSD", 43.3, 100, "#96512a", "#bd7747")]),
]


def svg(mode):
    dark = mode == "dark"
    bg = "#0d1117" if dark else "#ffffff"
    ink = "#f0f3f6" if dark else "#191919"
    sub = "#9198a1" if dark else "#59636e"
    track = "#262c36" if dark else "#eef0f3"
    rule = "#3d444d" if dark else "#d1d9e0"
    n = sum(len(g[1]) for g in GROUPS)
    step, R, sw, gap = 300, 104, 22, 60
    W = step * n + gap * (len(GROUPS) - 1)
    H = 560
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="{bg}"/>',
           '<style>text{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif}</style>']
    x0 = 0
    for species, items in GROUPS:
        gw = step * len(items)
        out.append(f'<text x="{x0 + gw / 2}" y="48" text-anchor="middle" font-size="38" font-weight="700" fill="{ink}">{species}</text>')
        out.append(f'<line x1="{x0 + 24}" y1="72" x2="{x0 + gw - 24}" y2="72" stroke="{rule}" stroke-width="2"/>')
        for i, (sig, ds, v, cand, cl, cd) in enumerate(items):
            col = cd if dark else cl
            cx, cy = x0 + step * (i + .5), 220
            circ = 2 * math.pi * R
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{track}" stroke-width="{sw}"/>')
            out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" '
                       f'stroke-dasharray="{circ * v / 100:.1f} {circ:.1f}" transform="rotate(-90 {cx} {cy})"/>')
            out.append(f'<text x="{cx}" y="{cy + 16}" text-anchor="middle" font-size="60" font-weight="700" fill="{ink}">{v:.{0 if v == 100 else 1}f}<tspan font-size="30" dx="2">%</tspan></text>')
            out.append(f'<text x="{cx}" y="{cy + 52}" text-anchor="middle" font-size="22" fill="{sub}">{v * cand / 100:.0f}× chance</text>')
            out.append(f'<rect x="{cx - 12 - 10.5 * len(sig)}" y="{cy + R + 42}" width="20" height="20" rx="5" fill="{col}"/>')
            out.append(f'<text x="{cx + 14 - 10.5 * len(sig)}" y="{cy + R + 61}" font-size="32" font-weight="700" fill="{ink}">{sig}</text>')
            out.append(f'<text x="{cx}" y="{cy + R + 102}" text-anchor="middle" font-size="26" fill="{sub}">{ds}</text>')
            out.append(f'<text x="{cx}" y="{cy + R + 136}" text-anchor="middle" font-size="26" fill="{sub}">1 of {cand} images</text>')
        x0 += gw + gap
    out.append('</svg>')
    return "\n".join(out), W, H


if __name__ == "__main__":
    for m in ("light", "dark"):
        s, w, h = svg(m)
        open(f"assets/fig/results_{m}.svg", "w").write(s)
    print(w, h)
