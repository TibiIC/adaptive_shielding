import os
import re
import subprocess
import sys
from copy import deepcopy
from typing import Optional, List, Set, Tuple

import jpype

from spec_repair.exceptions import SpecificationNotVerifiableException
from spec_repair.interfaces.ioracle import IOracle
from spec_repair.components.new_spec_encoder import NewSpecEncoder
from spec_repair.components.repair_data import RepairData
from spec_repair.model.counter_strategy import CounterStrategy
from spec_repair.model.counter_trace import cts_from_cs, CounterTrace
from spec_repair.helpers.parsers.spectra_cs_parser import SpectraCSParser
from spec_repair.model.spectra_specification import SpectraSpecification
from spec_repair.util.file_util import discard_temp_file, generate_temp_filename, write_to_file
from spec_repair.wrappers.spectra_toolbox import synthesise_extract_counter_strategies, \
    synthesise_check_realisability_only, run_all_unrealisable_cores
from spec_repair.wrappers.asp_wrappers import get_violations


def filter_counter_traces(cts: List[CounterTrace], spec: SpectraSpecification) -> List[CounterTrace]:
    """
    Keep the counter-traces worth branching on.

    The unrealisable cores are computed lazily, on the first counter-trace that
    actually has violations, because that is the only branch that reads them.
    Computing them up front would run Spectra's exhaustive `exploreAllCores`
    search on every call, even when every counter-trace is violation-free and
    the answer is never looked at. Same verdicts either way.
    """
    cores_cache: List[Set[str]] = []

    def unrealisable_cores() -> Set[str]:
        if not cores_cache:
            cores_cache.append(set(get_unrealisable_core_expression_names(spec)))
        return cores_cache[0]

    filtered_cts = []
    for ct in cts:
        asp: str = NewSpecEncoder.encode_ASP(spec, [""], [ct])
        violations = get_violations(asp)
        if not violations:
            filtered_cts.append(ct)
        else:
            pattern = r'violation_holds\(\s*([^,]+),'
            violated_expressions = set(re.findall(pattern, violations[0]))
            guarantees = set(re.findall(r'guarantee\(\s*([^)]+)\s*\)', violations[0]))
            violated_guarantees = violated_expressions.intersection(guarantees)
            if not violated_guarantees - unrealisable_cores():
                filtered_cts.append(ct)
    return filtered_cts

def _synthesise_or_reject(synthesise, spec: SpectraSpecification) -> Optional[str]:
    """
    Run a synthesis call, turning a JVM heap exhaustion into the same named
    exception `_reject_unverifiable` raises.

    Spectra's BDD engine can exhaust the heap on a large enough state space
    (ColorSort does), and an uncaught `java.lang.OutOfMemoryError` propagating
    out of jpype would end the whole run.

    Treating it as "not verifiable" is the honest reading: Spectra never
    reached a verdict, exactly as when `violations_in_initial_conditions`
    rejects a file up front, and the caller already knows to end that branch
    and continue. It is emphatically *not* "unrealisable" - that would record a
    verdict the tool never gave.
    """
    try:
        return synthesise()
    except jpype.JException as e:
        if "OutOfMemoryError" not in str(type(e).__name__) and "OutOfMemoryError" not in str(e):
            raise
        raise SpecificationNotVerifiableException(
            "Spectra ran out of heap checking this specification: its BDD engine "
            "exhausted the JVM heap before reaching a verdict.\n"
            f"{spec.to_str()}") from e


def _reject_unverifiable(output: Optional[str], spec: SpectraSpecification) -> None:
    """
    Turn "Spectra could not check this" into a named exception.

    The synthesis wrappers return None - not output - when
    `violations_in_initial_conditions` rejects the file up front: an initial
    condition referring to a primed variable, or an initial assumption referring
    to a system variable. Every caller here then ran `re.search` over that None
    and died with `TypeError: expected string or bytes-like object`, several
    frames from the cause and saying nothing about it.

    Raising instead of returning a verdict is deliberate. There is no honest
    answer to give: "realisable" would record a malformed specification as a
    repair, and "unrealisable" would claim a verdict Spectra never reached. The
    caller decides what to do with a candidate it cannot check.
    """
    if output is None:
        raise SpecificationNotVerifiableException(
            "Spectra could not check this specification: it breaks a structural rule of the "
            "CLI (an initial condition referring to a primed variable, or an initial "
            "assumption referring to a system variable).\n"
            f"{spec.to_str()}")


def get_unrealisable_core_expression_names(spec: SpectraSpecification) -> List[str]:
    """
    Every guarantee that appears in some unrealisable core of `spec`.

    Which enumeration answers that is chosen by `SPEC_REPAIR_MARCO_CORES`,
    default off, because the two do not return the same set.

    Syntech's `exploreAllCores` is the default. Its memoisation is quadratic -
    `Checker$Memoize.lookupPos` walks every previously checked subset calling
    `isSubset` - so on GenBuf it does not terminate in practice.

    With `SPEC_REPAIR_MARCO_CORES=1` the cores come from our own MARCO
    enumeration instead, which is not quadratic and returns every core, each
    minimal. That is a *larger* set than Syntech's incomplete answer, so more
    counter-traces survive `filter_counter_traces` - the results differ, which
    is why this is opt-in rather than a swap.
    """
    import os
    if os.environ.get("SPEC_REPAIR_MARCO_CORES") == "1":
        from spec_repair.diagnosis.all_unrealisable_cores import all_unrealisable_cores
        unrealisable_cores = all_unrealisable_cores(spec)
    else:
        unrealisable_cores = run_all_unrealisable_cores(spec.to_str(is_to_compile=True))
    if not unrealisable_cores:
        return []
    return list(set().union(*unrealisable_cores))

class SpectraGR1Oracle(IOracle):
    def __init__(self):
        self._ct_cnt = 0
        self._hm = None

    def is_valid_or_counter_arguments(
            self,
            new_spec: SpectraSpecification,
            data: RepairData
    ) -> Optional[List[Tuple[CounterTrace, RepairData]]]:
        counter_strategy = self._synthesise_and_check(new_spec)
        if counter_strategy:
            all_counter_traces = cts_from_cs(counter_strategy, cs_id=self._ct_cnt)
            possible_counter_traces = filter_counter_traces(all_counter_traces, new_spec)
            if self._hm:
                possible_counter_traces = self._hm.select_counter_traces(possible_counter_traces)
            self._ct_cnt += 1
            possible_counter_traces_with_data = [(possible_counter_trace, deepcopy(data)) for possible_counter_trace in possible_counter_traces]
            return possible_counter_traces_with_data
        else:
            return None

    @staticmethod
    def is_realisable(
            spec: SpectraSpecification
    ) -> bool:
        """
        Uses Spectra under the hood to check whether specifcation is realisable.
        If it is, nothing is returned. Otherwise, it returns a CounterStrategy.

        Deliberately uses the lightweight synthesis path (no
        --counter-strategy) rather than _synthesise/_synthesise_and_check's
        one: this method only ever reads the realizable/unrealizable verdict
        out of the CLI output, never the counter-strategy itself, and
        --counter-strategy extraction can be dramatically more expensive for
        large state spaces (confirmed: ran the JVM's BDD engine out of heap
        memory on a spec where the lightweight check completes in seconds).
        _synthesise_and_check (used by is_valid_or_counter_arguments, which
        genuinely needs a CounterStrategy object) is untouched.
        """
        output = _synthesise_or_reject(
            lambda: SpectraGR1Oracle._synthesise_realisability_only(spec), spec)
        _reject_unverifiable(output, spec)
        if re.search("Result: Specification is unrealizable", output):
            return False
        elif re.search("Result: Specification is realizable", output):
            return _online_check(spec)
        else:
            raise Exception(output)

    def _synthesise_and_check(self, spec: SpectraSpecification) -> Optional[CounterStrategy]:
        """
        Uses Spectra under the hood to check whether specifcation is realisable.
        If it is, nothing is returned. Otherwise, it returns a CounterStrategy.
        """
        output = _synthesise_or_reject(lambda: self._synthesise(spec), spec)
        _reject_unverifiable(output, spec)
        if re.search("Result: Specification is unrealizable", output):
            return SpectraCSParser.from_str(output)
        elif re.search("Result: Specification is realizable", output):
            return None
        else:
            raise Exception(output)

    @staticmethod
    def _synthesise(spec: SpectraSpecification):
        spec_str = spec.to_str(is_to_compile=True)
        spectra_file: str = generate_temp_filename(ext=".spectra")
        write_to_file(spectra_file, spec_str)
        try:
            return synthesise_extract_counter_strategies(spectra_file)
        finally:
            # Every candidate the search verifies writes one of these. Spectra
            # has read the file by the time it returns, and on failure the
            # specification is reachable from the exception rather than from a
            # path in /tmp.
            discard_temp_file(spectra_file)

    @staticmethod
    def _synthesise_realisability_only(spec: SpectraSpecification):
        spec_str = spec.to_str(is_to_compile=True)
        spectra_file: str = generate_temp_filename(ext=".spectra")
        write_to_file(spectra_file, spec_str)
        try:
            return synthesise_check_realisability_only(spectra_file)
        finally:
            discard_temp_file(spectra_file)


_ONLINE = {"first": None, "cache": {}}


def _online_check(spec: SpectraSpecification) -> bool:
    """ch8 patch (D, Tibi 3 Dec): with SPEC_REPAIR_ONLINE_TRACE set, a realisable candidate counts only if, after
    replaying the trace under the shield's adaptation semantics, the current state is in its winning region
    (scripts/online_check.py). The first specification checked is the input one (search precondition): skipped."""
    trace = os.environ.get("SPEC_REPAIR_ONLINE_TRACE")
    if not trace:
        return True
    text = spec.to_str(is_to_compile=True)
    if _ONLINE["first"] is None:
        _ONLINE["first"] = text
    if text == _ONLINE["first"]:
        return True
    if text not in _ONLINE["cache"]:
        f = generate_temp_filename(ext=".spectra")
        write_to_file(f, text)
        code = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        p = subprocess.run([sys.executable, os.path.join(code, "scripts", "online_check.py"), f, trace],
                           capture_output=True, text=True, cwd=code, env=dict(os.environ, PYTHONPATH=code))
        line = next((l for l in p.stdout.splitlines() if l.startswith("ONLINE_")), "ONLINE_FAIL no verdict: " + p.stderr[-300:])
        print(f"[online check] {line}", flush=True)
        _ONLINE["cache"][text] = line == "ONLINE_OK"
        discard_temp_file(f)
    return _ONLINE["cache"][text]
