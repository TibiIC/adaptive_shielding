import json
import os
import re
import sys

import jpype

from ch8.minepump_common import controller
from spec_repair.config import PATH_TO_JVM

SYS_VARS = ("pump", "flag")


def strip_prev(f):
    out, i = "", 0
    while i < len(f):
        if f.startswith("PREV(", i):
            depth, i = 1, i + 5
            while depth:
                depth += {"(": 1, ")": -1}.get(f[i], 0)
                i += 1
        else:
            out, i = out + f[i], i + 1
    return out


def sys_refs(path):
    lines, res = open(path).read().split("\n"), {}
    for k, l in enumerate(lines):
        m = re.match(r"\s*assumption\s*--\s*(\S+)", l)
        if m and k + 1 < len(lines):
            body = strip_prev(lines[k + 1])
            refs = [v for v in SYS_VARS if re.search(rf"\b{v}\b", body)]
            if refs:
                nxt = [v for v in refs if re.search(rf"next\([^;]*\b{v}\b", body)]
                res[m.group(1)] = {"current_or_next": refs, "inside_next": nxt}
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    d = controller(name)
    path = os.path.join(d, "spec_synth.spectra") if os.path.exists(os.path.join(d, "spec_synth.spectra")) \
        else os.path.join(d, "spec.spectra")
    jar = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "spectra_unrealizable_cores.jar")
    jpype.startJVM(PATH_TO_JVM, classpath=[jar])
    J = jpype.JClass
    J("tau.smlab.syntech.jtlv.BDDPackage").setCurrPackage(J("tau.smlab.syntech.jtlv.BDDPackage").JTLV,
                                                          J("tau.smlab.syntech.jtlv.BDDPackage$BBDPackageVersion").DEFAULT)
    J("tau.smlab.syntech.jtlv.Env").enableReorder()
    gi = J("tau.smlab.syntech.spectragameinput.SpectraInputProviderNoIDE")().getGameInput(path)
    J("tau.smlab.syntech.gameinputtrans.TranslationProvider").translate(gi)
    model = J("tau.smlab.syntech.bddgenerator.BDDGenerator").generateGameModel(
        gi, J("tau.smlab.syntech.bddgenerator.BDDGenerator$TraceInfo").ALL)
    WS = "tau.smlab.syntech.games.gr1.wellseparation.WellSeparationChecker"
    res = {"spec": name, "file": os.path.basename(path)}
    for s in ("NONE", "SPEC"):
        diag = J(WS)().diagnose(model, getattr(J(WS + "$Systems"), s))
        res[f"non_well_separated_{s}"] = [str(x) for x in diag]
    res["assumptions_with_sys_vars_outside_PREV"] = sys_refs(path)
    print("WELLSEP", json.dumps(res))
