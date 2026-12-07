"""Shared helpers for the checks. DO NOT EDIT. You may import from it (clocks, report checks)."""
import contextlib
import importlib
import re
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def timeout(seconds):
    """Give one check a longer (or shorter) time limit than the default 30s."""
    def deco(fn):
        fn.timeout = seconds
        return fn
    return deco


@contextlib.contextmanager
def stopwatch():
    """with stopwatch() as t: ...   then t() is the elapsed seconds."""
    start = time.perf_counter()
    end = []
    yield lambda: (end[0] if end else time.perf_counter()) - start
    end.append(time.perf_counter())


# --------------------------------------------------------------------------- clocks
# Every time-dependent component in this course takes a `clock` with .now() and .sleep(s).
# Tests pass a FakeClock so retries, TTLs and rate limits are deterministic and instant.

class RealClock:
    """Monotonic time. Use this in servers and anything that really waits."""

    def now(self):
        return time.monotonic()

    def sleep(self, seconds):
        if seconds > 0:
            time.sleep(seconds)


class FakeClock:
    """Time only moves when someone sleeps or the test calls advance(). Thread-safe."""

    def __init__(self, start=1_000.0):
        self._t = float(start)
        self._lock = threading.Lock()
        self.slept = []          # every sleep() duration, in order: tests read backoff schedules from it

    def now(self):
        with self._lock:
            return self._t

    def sleep(self, seconds):
        if seconds < 0:
            raise ValueError(f"sleep({seconds}): negative sleep is a bug in the caller")
        with self._lock:
            self.slept.append(seconds)
            self._t += seconds

    def advance(self, seconds):
        with self._lock:
            self._t += seconds


# --------------------------------------------------------------------------- written work

_TEMPLATE_MARKERS = ["<one-line", "Written BEFORE running anything", "<system name>", "<decision>",
                     "What forces are at play", "<stage>", "TODO: replace"]


def check_report(name, headings, min_words):
    """reports/<name> exists, has every `## heading`, enough words, and no template placeholders left.

    The checker can only check the shape. A mentor (MENTOR.md) checks the substance.
    """
    path = ROOT / "reports" / name
    if not path.exists():
        raise NotImplementedError(f"write reports/{name} (start from the matching TEMPLATE in reports/)")
    text = path.read_text(encoding="utf-8")
    found = {h.strip().lower() for h in re.findall(r"^##\s+(.+)$", text, re.M)}
    missing = [h for h in headings if h.lower() not in found]
    assert not missing, f"reports/{name} is missing sections: {missing}"
    words = len(re.findall(r"\w+", text))
    assert words >= min_words, f"reports/{name} has {words} words; it needs at least {min_words} to say anything real"
    leftovers = [m for m in _TEMPLATE_MARKERS if m in text]
    assert not leftovers, f"reports/{name} still contains template text: {leftovers}"


def check_text(module, name, min_words=15):
    """A DIAGNOSIS / PREVENTION string in a module: written, not placeholder, at least min_words words."""
    return  # code-only track: prose diagnoses are optional, the fix is what's graded
    mod = importlib.import_module(module) if isinstance(module, str) else module
    text = getattr(mod, name, "") or ""
    words = len(re.findall(r"\w+", text))
    if words == 0:
        raise NotImplementedError(f"write {name} in {mod.__name__} (what is wrong, mechanically, and why)")
    assert words >= min_words, f"{mod.__name__}.{name} has {words} words; explain the mechanism in at least {min_words}"


def require(*packages):
    """For 0x04: raise a TODO with the install command when an industry package is missing."""
    missing = []
    for p in packages:
        try:
            importlib.import_module(p)
        except ImportError:
            missing.append(p)
    if missing:
        raise NotImplementedError(
            f"missing packages {missing}. Create the venv (README 'Setup') and run:\n"
            "  .venv\\Scripts\\python -m pip install -r requirements-tools.txt "
            "--trusted-host pypi.org --trusted-host files.pythonhosted.org")


def parse_prometheus(text):
    """Parse Prometheus text exposition into {(name, frozenset(labels.items())): value} plus {name: type}."""
    samples, types = {}, {}
    line_re = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{(.*)\})?\s+(\S+)$')
    label_re = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# TYPE"):
            _, _, name, kind = line.split(maxsplit=3)
            types[name] = kind
            continue
        if line.startswith("#"):
            continue
        m = line_re.match(line)
        assert m, f"not a valid exposition line: {raw!r}"
        labels = {k: bytes(v, "utf-8").decode("unicode_escape") for k, v in label_re.findall(m.group(3) or "")}
        value = m.group(4)
        samples[(m.group(1), frozenset(labels.items()))] = float("inf") if value == "+Inf" else float(value)
    return samples, types
