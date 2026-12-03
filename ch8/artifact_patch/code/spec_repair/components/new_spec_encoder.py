from __future__ import annotations
import os
import re
from collections import defaultdict
from typing import List, Optional, TYPE_CHECKING

from spec_repair.interfaces.ispecification import ISpecification
from spec_repair.enums import Learning, When
from spec_repair.interfaces.iheuristic_manager import IHeuristicManager
from spec_repair.components.heuristic_managers.no_filter_heuristic_manager import NoFilterHeuristicManager
from spec_repair.ltl_types import GR1FormulaType, GR1AtomType, GR1TemporalType
from spec_repair.util.asp_trace_util import trace_list_to_asp_form, trace_list_to_ilasp_form, \
    create_atom_signature_asp
from spec_repair.util.formula_string_util import parse_formula_str
from spec_repair.wrappers.spectra_toolbox import run_all_unrealisable_cores
from spec_repair.components.spec_generator import SpecGenerator

if TYPE_CHECKING:
    from spec_repair.model.counter_trace import CounterTrace



# Initial formulas are never weakened by the learner.
#
# Weakening an initial assumption or guarantee changes which states the system
# may start in - that changes the realisability question rather than answering
# it - and an exception attached to an initial assumption drags system variables
# into it, which Spectra's CLI rejects outright.
#
# This excludes them from the *learning task* only. encode_ASP keeps them, where
# they are still needed to decide what the trace violates and whether a repair
# is correct.
NON_LEARNABLE_WHEN = GR1TemporalType.INITIAL

# k of Listing mode_declaration_for_consequent_weakening: the literals of each sign
# in the conjunction of a consequent exception.
CONSEQUENT_LITERAL_BOUND = 2


def _may_learn(policy, when: GR1TemporalType) -> bool:
    """
    May a formula of this temporal type enter the learning task?

    Asks the learner's own `LearningConfig` when there is one, so two learners
    can differ. Falls back to the module-level NON_LEARNABLE_WHEN for a plain
    heuristic manager, which is what the encoder is handed by callers that
    predate per-learner configuration - and which gives exactly the previous
    behaviour, INITIAL excluded and nothing else.
    """
    if hasattr(policy, "may_learn"):
        return policy.may_learn(when)
    return when != NON_LEARNABLE_WHEN


class NewSpecEncoder:
    """
    Builds the ASP and ILASP/FastLAS tasks for one learning step.

    Holds a *policy* - a `LearningConfig`, set per task via
    `set_learning_config` - not a heuristic manager. It was named `_hm` while
    genuinely being handed a mutated deep copy of the shared manager; the field
    was renamed once that stopped being true, since the two answer different
    questions and only one of them belongs here.
    """

    def __init__(self, heuristic_manager: Optional[IHeuristicManager] = None):
        # A bare NoFilterHeuristicManager answers `is_enabled` with the same
        # defaults a fresh LearningConfig does, so an un-configured encoder
        # behaves as before until a config is set.
        self._config = heuristic_manager if heuristic_manager is not None \
            else NoFilterHeuristicManager()

    @staticmethod
    def encode_ASP(spec: ISpecification, trace: list[str], ct_list: List[CounterTrace]) -> str:
        """
        ASSUMES LEARNING ASSUMPTION WEAKENING ONLY
        """
        # Generate first Clingo file to find violating assumptions/guarantees
        formulas_string = spec.to_asp(for_clingo=True)
        signature_string = create_atom_signature_asp(spec.get_atoms())
        violation_trace = trace_list_to_asp_form(trace)
        cs_trace_string: str = ''.join([cs_trace.get_asp_form() for cs_trace in ct_list])
        return SpecGenerator.generate_clingo(formulas_string, "", signature_string, violation_trace,
                                             cs_trace_string)

    @staticmethod
    def encode_ASP_deadlock_extension(spec: ISpecification, ct_to_extend: CounterTrace) -> str:
        """
        ASSUMES LEARNING ASSUMPTION WEAKENING ONLY
        """
        # Generate first Clingo file to find violating assumptions/guarantees
        formulas_string = spec.to_asp(for_clingo=True)
        signature_string = create_atom_signature_asp(spec.get_atoms())
        cs_trace_string: str = ct_to_extend.get_asp_form_awaiting_deadlock()
        elements_to_show = ["violation_holds/3", "entailed/1", "atom_set_to/2"]
        return SpecGenerator.generate_clingo(formulas_string, "", signature_string, "",
                                             cs_trace_string, elements_to_show)

    def encode_ILASP(self, spec: ISpecification, trace: List[str], ct_list: List[CounterTrace],
                     violations: list[str],
                     learning_type: Learning):
        mode_declaration = self._create_mode_bias(spec, violations, learning_type)
        trace_asp = trace_list_to_asp_form(trace)
        trace_ilasp = trace_list_to_ilasp_form(trace_asp, learning=Learning.ASSUMPTION_WEAKENING)
        ct_list_ilasp: str = ''.join([cs_trace.get_ilasp_form(learning=learning_type) for cs_trace in ct_list])
        # The background knowledge holds T'(forms) for the formulas of this side,
        # initial formulas included (Definition ilp_task_of_an_adaptation_step): no
        # hypothesis can change them, so a trace that violates one has no solution
        # (Lemma existence_of_a_hypothesis). They carry no exception atoms, and are
        # not named by `expression_v`.
        formula_type = learning_type.formula_type()
        sub_spec = spec.extract_sub_specification(lambda x: x['type'] == formula_type)
        if learning_type == Learning.ASSUMPTION_WEAKENING:
            exp_names_to_learn = get_violated_expression_names_of_type(violations, learning_type.exp_type_str())
        else:
            exp_names_to_learn = get_unrealisable_core_expression_names(spec)
            # exp_names_to_learn = get_expression_names_of_type(violations, learning_type.exp_type_str())
        expressions_to_weaken = sub_spec.to_asp(learning_names=exp_names_to_learn, for_clingo=False, hm=self._config)
        signature_string = create_atom_signature_asp(spec.get_atoms())
        las = SpecGenerator.generate_ilasp(mode_declaration, expressions_to_weaken, signature_string, trace_ilasp,
                                           ct_list_ilasp)
        return las

    def _create_mode_bias(self, spec: ISpecification, violations: list[str], learning_type) -> str:
        """
        The mode declarations of Section 5.2.3 and Appendix C.1. A task with several
        operators takes the union of their listings.
        """
        output = "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n" \
                 "%% Mode Declaration\n" \
                 "%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n\n"
        antecedent = self._config.is_enabled("ANTECEDENT_WEAKENING")
        consequent = self._config.is_enabled("CONSEQUENT_WEAKENING")
        eventually = self._config.is_enabled("INVARIANT_TO_RESPONSE_WEAKENING")
        # A temporal literal may use any of the three operators on either side
        # (production rule R6; Definitions translation_of_temporal_literals and
        # translation_of_the_conjunction_of_an_exception).
        temp_ops = ["current"]
        if self._config.is_enabled("INCLUDE_PREV"):
            temp_ops.append("prev")
        if self._config.is_enabled("INCLUDE_NEXT"):
            temp_ops.append("next")

        if antecedent:
            output += "#modeh(antecedent_exception(const(expression_v), const(index), var(time), var(trace))).\n"
            output += "#modeb(1,timepoint(var(time), var(trace)), (positive)).\n"
            output += "#modeb(1,holds_at_op(const(temp_op_a), const(usable_atom), var(time), var(trace))).\n"
            output += "#modeb(1,not_holds_at_op(const(temp_op_a), const(usable_atom), var(time), var(trace))).\n"
            for op in temp_ops:
                output += f"#constant(temp_op_a,{op}).\n"
        if consequent:
            output += "#modeh(consequent_exception(const(expression_v), var(time), var(trace))).\n"
            output += f"#modeb({len(temp_ops)},timepoint_of_op(const(temp_op_c), var(time), var(time), var(trace)), (positive)).\n"
            output += f"#modeb({CONSEQUENT_LITERAL_BOUND},holds_at(const(usable_atom), var(time), var(trace)), (positive)).\n"
            output += f"#modeb({CONSEQUENT_LITERAL_BOUND},not_holds_at(const(usable_atom), var(time), var(trace)), (positive)).\n"
            for op in temp_ops:
                output += f"#constant(temp_op_c,{op}).\n"
        if eventually:
            output += "#modeh(ev_temp_op(const(expression_v))).\n"

        atoms = sorted(spec.get_atoms())
        for atom in atoms:
            output += f"#constant(usable_atom,{atom.name}).\n"

        # This determines which rules can be weakened.
        if learning_type == Learning.GUARANTEE_WEAKENING:
            formula_names = get_unrealisable_core_expression_names(spec)
            # formula_names = get_expression_names_of_type(violations, learning_type.exp_type_str())
        elif not violations:
            formula_names = spec.filter(lambda x: x['type'] == GR1FormulaType.ASM)["name"]
        else:
            formula_names = get_violated_expression_names_of_type(violations, learning_type.exp_type_str())

        # Same gate as encode_ILASP's sub-specification. Applied here too
        # because these three branches pick names by a different route - the
        # unrealisable core, or which expressions the trace violated - and an
        # initial formula can appear in either without ever passing through the
        # sub-specification filter.
        initial_names = set(spec.filter(
            lambda x: ~x['when'].map(lambda w: _may_learn(self._config, w)))["name"])
        names = [name for name in formula_names if name not in initial_names]
        for name in names:
            output += f"#constant(expression_v, {name}).\n"
        if antecedent:
            disjuncts = {name: spec.get_formula(name).antecedent_disjunct_count() for name in names}
            output += f"#constant(index,1..{max(disjuncts.values(), default=1)}).\n"

        output += "#bias(\"\n"
        output += ":- constraint.\n"
        if antecedent:
            output += ":- head(antecedent_exception(_,_,_,_)), body(timepoint_of_op(_,_,_,_)).\n"
            output += ":- head(antecedent_exception(_,_,_,_)), body(holds_at(_,_,_)).\n"
            output += ":- head(antecedent_exception(_,_,_,_)), body(not_holds_at(_,_,_)).\n"
            output += ":- body(holds_at_op(_,_,_,_)).\n"
            output += ":- body(not_holds_at_op(_,_,_,_)).\n"
            output += ":- body(naf(holds_at_op(_,_,_,_))), body(naf(not_holds_at_op(_,_,_,_))).\n"
            output += ":- head(antecedent_exception(_,_,_,_)), not body(naf(holds_at_op(_,_,_,_))), not body(naf(not_holds_at_op(_,_,_,_))).\n"
            for name, count in disjuncts.items():
                output += f":- head(antecedent_exception({name},I,_,_)), I > {count}.\n"
        if consequent:
            output += ":- head(consequent_exception(_,_,_)), body(timepoint(_,_)).\n"
            output += ":- head(consequent_exception(_,_,_)), body(naf(holds_at_op(_,_,_,_))).\n"
            output += ":- head(consequent_exception(_,_,_)), body(naf(not_holds_at_op(_,_,_,_))).\n"
            output += ":- head(consequent_exception(_,V1,V2)), body(timepoint_of_op(_,V3,_,V4)), (V1,V2) != (V3,V4).\n"
            output += ":- head(consequent_exception(_,V1,_)), not body(timepoint_of_op(current,V1,V1,_)).\n"
            output += ":- body(timepoint_of_op(current,V1,V2,_)), V1 != V2.\n"
            # A prev or next atom has a time variable of its own, distinct from
            # the head's and from each other's.
            output += ":- body(timepoint_of_op(next,V1,V2,_)), V1 == V2.\n"
            output += ":- body(timepoint_of_op(prev,V1,V2,_)), V1 == V2.\n"
            output += ":- body(timepoint_of_op(prev,_,V,_)), body(timepoint_of_op(next,_,V,_)).\n"
            output += ":- body(timepoint_of_op(O,_,V1,_)), body(timepoint_of_op(O,_,V2,_)), V1 != V2.\n"
            output += ":- body(holds_at(_,V1,V2)), not body(timepoint_of_op(_,_,V1,V2)).\n"
            output += ":- body(not_holds_at(_,V1,V2)), not body(timepoint_of_op(_,_,V1,V2)).\n"
            output += ":- body(holds_at(A,V,_)), body(not_holds_at(A,V,_)).\n"
            output += ":- body(timepoint_of_op(next,_,V,_)), not body(holds_at(_,V,_)), not body(not_holds_at(_,V,_)).\n"
            output += ":- body(timepoint_of_op(prev,_,V,_)), not body(holds_at(_,V,_)), not body(not_holds_at(_,V,_)).\n"
            output += ":- head(consequent_exception(_,_,_)), not body(holds_at(_,_,_)), not body(not_holds_at(_,_,_)).\n"
        if eventually:
            output += ":- head(ev_temp_op(_)), body(_).\n"
            for name in names:
                if spec.get_formula(name).is_response():
                    output += f":- head(ev_temp_op({name})).\n"
        if learning_type == Learning.ASSUMPTION_WEAKENING and "next" in temp_ops:
            # Not in the thesis: Spectra rejects next(sys) in an assumption, on
            # either side of the implication.
            for atom in atoms:
                if atom.atom_type == GR1AtomType.SYS:
                    if antecedent:
                        output += f":- body(naf(holds_at_op(next,{atom.name},_,_))).\n"
                        output += f":- body(naf(not_holds_at_op(next,{atom.name},_,_))).\n"
                    if consequent:
                        output += f":- body(timepoint_of_op(next,_,V,_)), body(holds_at({atom.name},V,_)).\n"
                        output += f":- body(timepoint_of_op(next,_,V,_)), body(not_holds_at({atom.name},V,_)).\n"

        if learning_type == Learning.ASSUMPTION_WEAKENING and os.environ.get("SPEC_REPAIR_NO_SAME_STEP") == "1":
            output += _no_same_step_bias(spec, names, atoms, antecedent, consequent)
        output += "\").\n\n"
        return output

    def set_learning_config(self, config):
        """
        Set the policy for the next learning task.

        Takes a `LearningConfig` - immutable, so the encoder cannot be looking at
        different settings than the learner that handed them over. Previously
        this took a mutated deep copy of the shared heuristic manager, which made
        "what is enabled" a question with a time-dependent answer.
        """
        self._config = config

    def set_heuristic_manager(self, heuristic_manager):
        """Deprecated alias for `set_learning_config`. Both only need `is_enabled`."""
        self._config = heuristic_manager


def get_violated_expression_names_of_type(violations: list[str], exp_type: str) -> list[str]:
    assert exp_type in ["assumption", "guarantee"]
    vs: list[str] = get_violated_expression_names(violations)
    es: list[str] = get_expression_names_of_type(violations, exp_type)
    return list(dict.fromkeys([v for v in vs if v in es]))


def get_expression_names_of_type(asp_text: list[str], exp_type: str):
    assert exp_type in ["assumption", "guarantee"]
    return re.findall(rf"{exp_type}\(\b([^,^)]*)", ''.join(asp_text))


def get_unrealisable_core_expression_names(spec: ISpecification) -> List[str]:
    unrealisable_cores = run_all_unrealisable_cores(spec.to_str(is_to_compile=True))
    return sorted(set().union(*unrealisable_cores))


def get_violated_expression_names(violations: list[str]) -> list[str]:
    return re.findall(r"violation_holds\(\b([^,^)]*)", ''.join(violations))


all_temp_ops = ["prev", "current", "next", "eventually"]
temp_ops_order_map = {string: index for index, string in enumerate(all_temp_ops)}


def get_temp_ops(rule: str) -> List[str]:
    """
    Extracts the first argument of the "holds_at" expression.
    On error (generally means string is empty), returns the
    "current" temporal operator.
    @param rule:
    @return:
    """
    try:
        ops = list(set(re.findall(r"holds_at\((\w+)(?:,\w+)*\)", rule)))
        return sorted(ops, key=lambda x: temp_ops_order_map[x])
    except AttributeError:
        return ["current"]


def store_placeholder_OP_rules_by_replaced_rule(input_string):
    # Define a default dictionary to store the functions by their first variable
    rule_by_temp_op = defaultdict(list)

    # Regular expression to capture holds_at or not_holds_at functions and their first variable
    pattern = r"(holds_at|not_holds_at)\((\w+),(.*?)\)"

    # Find all functions and group them by their first variable
    matches = re.findall(pattern, input_string)
    for func_type, first_var, rest in matches:
        # Replace the first variable with "OP"
        new_rule = f"{func_type}(OP,{rest.strip()})"
        rule_by_temp_op[first_var].append(new_rule)

    # Prepare the output dictionary
    result = {}
    for var, functions in rule_by_temp_op.items():
        # Join the functions by ",\n" and add them to the dictionary
        result[var] = ",\n\t".join(functions)

    return result


def propositionalise_antecedent(line, exception=False):
    output = ""
    disjunction_of_conjunctions = parse_formula_str(line["antecedent"])
    n_root_antecedents = 0
    timepoint = "T" if line['when'] != When.INITIALLY else "0"
    if len(disjunction_of_conjunctions) == 0 and exception:
        disjunction_of_conjunctions = [defaultdict(list)]
    component_body = f"antecedent_holds({line['name']},{timepoint},S):-\n" + \
                     f"\ttrace(S),\n" + \
                     f"\ttimepoint({timepoint},S)"
    for asm_id, disjunct in enumerate(disjunction_of_conjunctions):
        output += component_body
        for i, (temp_op, conjuncts) in enumerate(disjunct.items()):
            output += f",\n{component_end_antecedent(line['name'], temp_op, timepoint, n_root_antecedents + i)}"
        if exception:
            output += f",\n\tnot antecedent_exception({line['name']},{asm_id},{timepoint},S)"
        output += ".\n\n"
        for temp_op, conjuncts in disjunct.items():
            output += root_antecedent_body(line['name'], n_root_antecedents)
            for conjunct in conjuncts:
                conjunct_and_value = conjunct.split("=")
                c = conjunct_and_value[0]
                v = conjunct_and_value[1] == "true"
                output += f",\n\t{'' if v else 'not_'}holds_at({c},T2,S)"
            output += ".\n\n"
            n_root_antecedents += 1

    return output


def propositionalise_consequent(line, exception=False, is_ev_temp_op=True):
    output = ""
    disjunction_of_conjunctions = parse_formula_str(line["consequent"])
    n_root_consequents = 0
    timepoint = "T" if line['when'] != When.INITIALLY else "0"
    if len(disjunction_of_conjunctions) == 0 and exception:
        disjunction_of_conjunctions = [defaultdict(list)]
    component_body = f"consequent_holds({line['name']},{timepoint},S):-\n" + \
                     f"\ttrace(S),\n" + \
                     f"\ttimepoint({timepoint},S)"
    for disjunct in disjunction_of_conjunctions:
        output += component_body
        for i, (temp_op, conjuncts) in enumerate(disjunct.items()):
            if line['when'] == When.EVENTUALLY:
                temp_op = "eventually"
            output += f",\n{component_end_consequent(line['name'], temp_op, timepoint, n_root_consequents + i)}"
        if "eventually" not in disjunct.keys() and exception and is_ev_temp_op and timepoint == "T":
            output += f",\n\tnot ev_temp_op({line['name']})"
        output += ".\n\n"
        if exception and is_ev_temp_op:
            output += component_body
            for i in range(len(disjunct)):
                output += f",\n{component_end_consequent(line['name'], 'eventually', timepoint, n_root_consequents + i)}"
            output += f",\n\tev_temp_op({line['name']}).\n\n"
        for temp_op, conjuncts in disjunct.items():
            output += root_consequent_body(line['name'], n_root_consequents)
            for conjunct in conjuncts:
                conjunct_and_value = conjunct.split("=")
                c = conjunct_and_value[0]
                v = conjunct_and_value[1] == "true"
                output += f",\n\t{'' if v else 'not_'}holds_at({c},T2,S)"
            output += ".\n\n"
            n_root_consequents += 1

    if exception and line['type'] == "guarantee":
        output += component_body
        output += f",\n\tconsequent_exception({line['name']},{timepoint},S)"
        if is_ev_temp_op:
            output += f",\n\tnot ev_temp_op({line['name']})"
        output += f".\n\n"

    return output


def root_antecedent_body(name, id: int):
    out = f"root_antecedent_holds(OP,{name},{id},T1,S):-\n" + \
          f"\ttrace(S),\n" + \
          f"\ttimepoint(T1,S),\n" + \
          f"\tnot weak_timepoint(T1,S),\n" + \
          f"\ttimepoint(T2,S),\n" + \
          f"\ttemporal_operator(OP),\n" + \
          f"\ttimepoint_of_op(OP,T1,T2,S)"
    return out


def component_end_antecedent(name, temp_op, timepoint, id: int):
    assert temp_op in ["current", "next", "prev"]
    out = f"\troot_antecedent_holds({temp_op},{name},{id},{timepoint},S)"
    return out


def root_consequent_body(name, id: int):
    out = f"root_consequent_holds(OP,{name},{id},T1,S):-\n" + \
          f"\ttrace(S),\n" + \
          f"\ttimepoint(T1,S),\n" + \
          f"\tnot weak_timepoint(T1,S),\n" + \
          f"\ttimepoint(T2,S),\n" + \
          f"\ttemporal_operator(OP),\n" + \
          f"\ttimepoint_of_op(OP,T1,T2,S)"
    return out


def component_end_consequent(name, temp_op, timepoint, id: int):
    assert temp_op in ["current", "next", "prev", "eventually"]
    out = f"\troot_consequent_holds({temp_op},{name},{id},{timepoint},S)"
    return out


def _current_atoms(formula_text: str, atom_names) -> set:
    """Atoms of a formula outside PREV(...) and next(...): the ones it reads at the current step."""
    out, i = "", 0
    while i < len(formula_text):
        m = re.match(r"(PREV|next)\s*\(", formula_text[i:])
        if m:
            depth, i = 1, i + m.end()
            while depth and i < len(formula_text):
                depth += {"(": 1, ")": -1}.get(formula_text[i], 0)
                i += 1
        else:
            out, i = out + formula_text[i], i + 1
    return {a for a in atom_names if re.search(rf"\b{re.escape(a)}\b", out)}


def _no_same_step_bias(spec, names, atoms, antecedent, consequent) -> str:
    """ch8 patch (C, Tibi 3 Dec): a learned assumption never relates an env variable to a sys variable at the same
    time step. PREV(sys) and sys-now -> next(env) stay allowed. Only the hypothesis space changes."""
    env = [a.name for a in atoms if a.atom_type == GR1AtomType.ENV]
    sys_ = [a.name for a in atoms if a.atom_type == GR1AtomType.SYS]
    text = spec.to_str()
    out = ""
    for name in names:
        m = re.search(rf"assumption\s*--\s*{re.escape(name)}\s*\n\s*(.*?);", text)
        cur = _current_atoms(m.group(1), env + sys_) if m else set()
        banned = (sys_ if cur & set(env) else []) + (env if cur & set(sys_) else [])
        for a in banned:
            if antecedent:
                out += f":- head(antecedent_exception({name},_,_,_)), body(naf(holds_at_op(current,{a},_,_))).\n"
                out += f":- head(antecedent_exception({name},_,_,_)), body(naf(not_holds_at_op(current,{a},_,_))).\n"
            if consequent:
                out += f":- head(consequent_exception({name},V,_)), body(holds_at({a},V,_)).\n"
                out += f":- head(consequent_exception({name},V,_)), body(not_holds_at({a},V,_)).\n"
    if consequent:
        for e in env:
            for y in sys_:
                for pe in ("holds_at", "not_holds_at"):
                    for py in ("holds_at", "not_holds_at"):
                        out += f":- head(consequent_exception(_,V,_)), body({pe}({e},V,_)), body({py}({y},V,_)).\n"
    return out
