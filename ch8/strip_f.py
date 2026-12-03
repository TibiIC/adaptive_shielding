import re
import sys

src, dst = sys.argv[1], sys.argv[2]
lines, out, dropped, i = open(src).read().split("\n"), [], [], 0
while i < len(lines):
    if lines[i].strip().startswith(("assumption", "guarantee")) and i + 1 < len(lines) and re.search(r"\bF\(", lines[i + 1]):
        dropped.append(lines[i].strip())
        i += 2
        continue
    out.append(lines[i])
    i += 1
open(dst, "w").write("\n".join(out))
print("dropped", dropped)
