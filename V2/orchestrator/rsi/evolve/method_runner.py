"""Runs one Loop C control method (manager-written Python) on a batch of inputs. Stdlib only; executed in a separate
process inside the OS sandbox (no network, nothing writable but its temp dir), with a restricted namespace on top:
no ``open``, no ``exec``/``eval``, imports limited to pure computation modules.

stdin: {"code": str, "params": dict, "inputs": list}; stdout: {"ok": true, "outputs": list} or {"ok": false, "error": str}.
"""
import json
import sys

ALLOWED_MODULES = {"math", "statistics", "itertools", "functools", "collections", "bisect", "heapq", "operator"}
SAFE_BUILTINS = ("abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter", "float", "frozenset", "int",
                 "isinstance", "len", "list", "map", "max", "min", "pow", "range", "reversed", "round", "set",
                 "sorted", "str", "sum", "tuple", "zip", "ValueError", "ZeroDivisionError", "Exception",
                 "KeyError", "IndexError", "TypeError", "ArithmeticError", "None", "True", "False")


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"import of {name!r} is not allowed in a control method")
    return __import__(name, globals, locals, fromlist, level)


def main() -> None:
    req = json.loads(sys.stdin.read())
    import builtins
    env_builtins = {k: getattr(builtins, k) for k in SAFE_BUILTINS if hasattr(builtins, k)}
    env_builtins["__import__"] = _import
    ns = {"__builtins__": env_builtins, "__name__": "control_method"}
    try:
        exec(compile(req["code"], "<control method>", "exec"), ns)
        fn = ns.get("run")
        if not callable(fn):
            raise ValueError("the method must define run(inputs, params)")
        out = fn(req.get("inputs") or [], dict(req.get("params") or {}))
        if not isinstance(out, list) or len(out) != len(req.get("inputs") or []):
            raise ValueError("run() must return a list with one output per input")
        json.dumps(out)
        print(json.dumps({"ok": True, "outputs": out}))
    except Exception as e:  # reported to the caller; the method is then rejected
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}"}))


if __name__ == "__main__":
    main()
