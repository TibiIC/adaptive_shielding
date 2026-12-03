"""Static synthesis through Spectra's API (as `spectra-cli --jtlv -s --static`) that also saves the game, in the
same session as the controller so the variable indices match vars.doms: env_ini.bdd, env_trans.bdd, sys_ini.bdd,
sys_trans.bdd (auxiliary PREV/pattern constraints are part of the sys module) and win.bdd (W).
Shield convention (Tibi, 3 Dec): an assumption G(phi) with no next() and no system variable is synthesised as
alw(phi), so a violating input is rejected at the step it occurs. Everything else is kept as written.
    python -m ch8.synth_game <spec> <out dir>"""
import os
import re
import sys

import jpype

from spec_repair.config import PATH_TO_JVM

CLI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin", "spectra-cli.jar")


def shield_dialect(text):
    """G(phi) -> alw(phi) for assumptions whose phi has no next() and no system variable (incl. under PREV)."""
    sys_vars = re.findall(r"^\s*sys\s+\S+(?:\(.*?\))?\s+(\w+)\s*;", text, re.M)
    lines, changed = text.splitlines(), []
    for i, l in enumerate(lines):
        if not re.match(r"\s*assumption\b", l) or i + 1 >= len(lines):
            continue
        body = lines[i + 1]
        m = re.match(r"^(\s*)G\s*\((.*)\)\s*;\s*$", body)
        if m and "next(" not in m.group(2) and not any(re.search(rf"\b{v}\b", m.group(2)) for v in sys_vars):
            lines[i + 1] = f"{m.group(1)}alw({m.group(2)});"
            changed.append(l.split("--", 1)[-1].strip())
    return "\n".join(lines) + "\n", changed


def synth(spec_path, out):
    os.makedirs(out, exist_ok=True)
    text, changed = shield_dialect(open(spec_path).read())
    with open(os.path.join(out, "spec_shield.spectra"), "w") as f:
        f.write(text)
    jpype.startJVM(PATH_TO_JVM, "--finalization=disabled", classpath=[CLI])
    J = jpype.JClass
    System = J("java.lang.System")
    System.setOut(J("java.io.PrintStream")(J("java.io.OutputStream").nullOutputStream()))
    J("tau.smlab.syntech.jtlv.BDDPackage").setCurrPackage(J("tau.smlab.syntech.jtlv.BDDPackage").JTLV,
                                                          J("tau.smlab.syntech.jtlv.BDDPackage$BBDPackageVersion").DEFAULT)
    Env = J("tau.smlab.syntech.jtlv.Env")
    Env.enableReorder()
    gi = J("tau.smlab.syntech.spectragameinput.SpectraInputProviderNoIDE")().getGameInput(
        os.path.join(out, "spec_shield.spectra"))
    J("tau.smlab.syntech.gameinputtrans.TranslationProvider").translate(
        gi, J("tau.smlab.syntech.gameinputtrans.translator.DefaultTranslators").getDefaultTranslators())
    model = J("tau.smlab.syntech.bddgenerator.BDDGenerator").generateGameModel(
        gi, J("tau.smlab.syntech.bddgenerator.BDDGenerator$TraceInfo").NONE, False,
        J("tau.smlab.syntech.gamemodel.PlayerModule$TransFuncType").SINGLE_FUNC, False)
    game = J("tau.smlab.syntech.games.gr1.GR1Game")(model)
    if not game.checkRealizability():
        print("UNREALISABLE", spec_path)
        return False
    W = game.sysWinningStates()
    ctrl = J("tau.smlab.syntech.games.gr1.GR1SymbolicControllerConstruction")(game.getMem(), model) \
        .calculateSymbolicController()
    Env.disableReorder()
    J("tau.smlab.syntech.games.controller.symbolic.SymbolicControllerReaderWriter").writeSymbolicController(
        ctrl, model, out, False)
    for name, b in (("env_ini", model.getEnv().initial()), ("env_trans", model.getEnv().trans()),
                    ("sys_ini", model.getSys().initial()), ("sys_trans", model.getSys().trans()), ("win", W)):
        Env.saveBDD(os.path.join(out, name + ".bdd"), b, False)
    with open(os.path.join(out, "shield_dialect.txt"), "w") as f:
        f.write("assumptions synthesised as alw: " + ", ".join(changed) + "\n")
    print("SYNTHESISED", out, "alw:", changed)
    return True


if __name__ == "__main__":
    sys.exit(0 if synth(sys.argv[1], sys.argv[2]) else 1)
