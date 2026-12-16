"""Draw the README results rings (assets/fig/results_{light,dark}.svg) from the numbers reported in the paper.

The PNGs in assets/fig were rendered from these SVGs with a headless browser at 2x scale.
"""
import math
items = [  # signal, species, dataset, value, candidates, chance, colour light, colour dark
  ("EEG", "Human", "THINGS-EEG2", 96.3, 200, 0.5, "#2a78d6", "#4b93ea"),
  ("MEG", "Human", "THINGS-MEG", 81.2, 200, 0.5, "#eb6834", "#f07b4b"),
  ("fMRI", "Human", "THINGS-fMRI", 90.8, 100, 1.0, "#3a3a38", "#c9c9c4"),
  ("MUA", "Macaque", "TVSD", 99.5, 100, 1.0, "#1baf7a", "#2cc48d"),
  ("LFP", "Macaque", "TVSD", 99.8, 100, 1.0, "#9460c9", "#a97ee0"),
]


def svg(mode):
    dark = mode == "dark"
    bg = "#0d1117" if dark else "#ffffff"
    ink = "#f0f3f6" if dark else "#191919"
    sub = "#9198a1" if dark else "#59636e"
    track = "#262c36" if dark else "#eef0f3"
    W, H, R, sw = 1600, 470, 118, 26
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="{bg}"/>',
           '<style>text{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif}</style>']
    step = W / len(items)
    for i, (sig, sp, ds, v, cand, ch, cl, cd) in enumerate(items):
        col = cd if dark else cl
        cx, cy = step * (i + .5), 160
        circ = 2 * math.pi * R
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{track}" stroke-width="{sw}"/>')
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" '
                   f'stroke-dasharray="{circ * v / 100:.1f} {circ:.1f}" transform="rotate(-90 {cx} {cy})"/>')
        out.append(f'<text x="{cx}" y="{cy + 14}" text-anchor="middle" font-size="56" font-weight="700" fill="{ink}">{v:.1f}<tspan font-size="30" dx="2">%</tspan></text>')
        out.append(f'<text x="{cx}" y="{cy + 50}" text-anchor="middle" font-size="19" fill="{sub}">{v / ch:.0f}× chance</text>')
        out.append(f'<rect x="{cx - 64}" y="{cy + R + 46}" width="16" height="16" rx="4" fill="{col}"/>')
        out.append(f'<text x="{cx - 40}" y="{cy + R + 60}" font-size="27" font-weight="700" fill="{ink}">{sig}</text>')
        out.append(f'<text x="{cx}" y="{cy + R + 96}" text-anchor="middle" font-size="21" fill="{sub}">{sp} · {ds}</text>')
        out.append(f'<text x="{cx}" y="{cy + R + 126}" text-anchor="middle" font-size="21" fill="{sub}">1 of {cand} images</text>')
    out.append('</svg>')
    return "\n".join(out)


if __name__ == "__main__":
    for m in ("light", "dark"):
        open(f"assets/fig/results_{m}.svg", "w").write(svg(m))
