"""Feasibility scan: static synthesis time of the TOSEM case_study_3 originals (read-only inputs).
G(a -> F(b)) conjuncts are encoded with the artifact's pRespondsToS pattern (code/files/pRespondsToS.txt).
    python -m ch8.scan_tosem_synth [case ...]"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

A = os.path.expanduser("~/Documents/PhD/artifact-tosem/code")
CASES = os.path.join(A, "input-files", "case-studies", "spectra", "case_study_3")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "ch8_overnight", "further_case_studies")


def encode_f(text):
    lines, n = text.splitlines(), 0
    for i, l in enumerate(lines):
        m = re.match(r"^(\s*)G\((.*)->\s*F\((.*)\)\);\s*$", l)
        if m:
            lines[i] = f"{m.group(1)}pRespondsToS({m.group(2).strip()}, {m.group(3).strip()});"
            n += 1
    out = "\n".join(lines) + "\n"
    if n:
        out += "\n" + open(os.path.join(A, "files", "pRespondsToS.txt")).read() + "\n"
    return out, n


def synth(case):
    text, n_f = encode_f(open(os.path.join(CASES, case, "original.spectra")).read())
    d = os.path.join(OUT, "synth", case)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "spec.spectra"), "w") as f:
        f.write(text)
    t0 = time.time()
    p = subprocess.run(["java", "--finalization=disabled", "-jar", os.path.join(ROOT, "bin", "spectra-cli.jar"),
                        "-i", os.path.join(d, "spec.spectra"), "--jtlv", "-s", "--static", "-o", d],
                       capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    res = "synthesised" if "Successfully synthesized" in out else "unrealisable" if "unrealizable" in out.lower() \
        else "error: " + next((l for l in out.splitlines() if "rror" in l), out[-200:])
    return {"case": case, "F_encoded": n_f, "result": res, "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    cases = sys.argv[1:] or sorted(os.listdir(CASES))
    rows = [synth(c) for c in cases]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "synthesis_scan.json"), "w") as f:
        json.dump(rows, f, indent=1)
    for r in rows:
        print(json.dumps(r))
