"""Rewrite a Spectra spec into the syntax the TOSEM artifact parses (as its case studies): ini φ -> φ,
alw(φ) -> G(φ), alwEv(φ) -> GF(φ), v=true -> v, v=false -> !v, names as identifiers. Purely syntactic.
    python -m ch8.spectra_tosem_style <in> <out>"""
import re
import sys


def convert(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"^(\s*)(assumption|guarantee)\s*--\s*(.*?)\s*$", line)
        if m:
            out.append(f"{m.group(1)}{m.group(2)} -- {re.sub(r'[^A-Za-z0-9_]+', '_', m.group(3)).strip('_')}")
            continue
        line = re.sub(r"\balwEv\s*\(", "GF(", line)
        line = re.sub(r"\balw\s*\(", "G(", line)
        line = re.sub(r"^(\s*)ini\s+", r"\1", line)
        line = re.sub(r"\b(\w+)\s*=\s*true\b", r"\1", line)
        line = re.sub(r"\b(\w+)\s*=\s*false\b", r"!\1", line)
        out.append(line.rstrip())
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    with open(sys.argv[1]) as f, open(sys.argv[2], "w") as g:
        g.write(convert(f.read()))
