"""Transplant a learned spec's assumption changes into the original `alw`-dialect spec.
    python -m ch8.transplant_alw <original alw spec> <artifact input (G dialect)> <learned spec (G dialect)> <out>
Assumptions (by name) that are new or changed relative to the artifact input are written with alw/alwEv;
assumptions absent from the learned spec are dropped; everything else stays exactly as in the original."""
import re
import sys

from ch8.spectra_tosem_style import convert


def blocks(text):
    """name -> (kind, body) for `assumption|guarantee -- name` followed by its formula line(s) up to ';'."""
    out, lines, i = {}, text.splitlines(), 0
    while i < len(lines):
        m = re.match(r"\s*(assumption|guarantee)\s*--\s*(.*?)\s*$", lines[i])
        if m:
            body, i = [], i + 1
            while i < len(lines) and not body or (body and not body[-1].rstrip().endswith(";")):
                if i >= len(lines):
                    break
                if lines[i].strip():
                    body.append(lines[i].strip())
                i += 1
            name = re.sub(r"[^A-Za-z0-9_]+", "_", m.group(2)).strip("_")
            out[name] = (m.group(1), " ".join(body))
        else:
            i += 1
    return out


def to_alw(body):
    body = re.sub(r"\bGF\s*\(", "alwEv(", body)
    return re.sub(r"\bG\s*\(", "alw(", body)


if __name__ == "__main__":
    orig_text = open(sys.argv[1]).read()
    base, learned = blocks(open(sys.argv[2]).read()), blocks(open(sys.argv[3]).read())
    changed = {n: b for n, b in learned.items() if b[0] == "assumption" and base.get(n) != b}
    dropped = {n for n, b in base.items() if b[0] == "assumption" and n not in learned}
    gchanged = {n for n, b in learned.items() if b[0] == "guarantee" and base.get(n) != b} | \
        {n for n, b in base.items() if b[0] == "guarantee" and n not in learned}
    out, lines, i = [], orig_text.splitlines(), 0
    while i < len(lines):
        m = re.match(r"\s*assumption\s*--\s*(.*?)\s*$", lines[i])
        if m and re.sub(r"[^A-Za-z0-9_]+", "_", m.group(1)).strip("_") in dropped | set(changed):
            i += 1
            while i < len(lines) and not lines[i].rstrip().endswith(";"):
                i += 1
            i += 1
            continue
        out.append(lines[i])
        i += 1
    out.append("")
    for n, (_, body) in changed.items():
        out += [f"assumption -- {n}", f"\t{to_alw(body)}", ""]
    open(sys.argv[4], "w").write("\n".join(out) + "\n")
    print(f"changed/new assumptions: {sorted(changed)}; dropped: {sorted(dropped - set(changed))}; "
          f"guarantees changed/dropped in learned spec (not transplanted): {sorted(gchanged)}")
