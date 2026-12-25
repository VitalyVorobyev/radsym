"""The type stubs must describe exactly what the module exports."""

import ast
import inspect
from pathlib import Path

import radsym

STUB_FILE = Path(__file__).parents[1] / "python" / "radsym" / "__init__.pyi"
STUB = ast.parse(STUB_FILE.read_text())


def stub_parameters(function):
    """Names, kinds and defaults, without `self`."""
    a = function.args
    positional = [arg.arg for arg in a.args]
    defaults = [inspect.Parameter.empty] * (len(positional) - len(a.defaults))
    defaults += [ast.literal_eval(d) for d in a.defaults]
    result = [(n, "positional", d) for n, d in zip(positional, defaults) if n != "self"]
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        result.append((arg.arg, "keyword", ast.literal_eval(default)))
    return result


def runtime_parameters(function):
    result = []
    for p in inspect.signature(function).parameters.values():
        if p.name != "self":
            kind = "keyword" if p.kind is p.KEYWORD_ONLY else "positional"
            result.append((p.name, kind, p.default))
    return result


def assert_same_parameters(name, stub, function):
    expected = runtime_parameters(function)
    actual = stub_parameters(stub)
    # PyO3 shows tuple defaults as `...`.
    expected = [(n, k, a[2] if d is ... else d) for (n, k, d), a in zip(expected, actual)] + (
        expected[len(actual) :]
    )
    assert actual == expected, name


def test_stubs_match_the_module():
    stubs = {
        node.name: node for node in STUB.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    exported = {
        name
        for name in dir(radsym)
        if not name.startswith("_") and not inspect.ismodule(getattr(radsym, name))
    }
    assert set(stubs) == exported

    for name, stub in stubs.items():
        item = getattr(radsym, name)
        if isinstance(stub, ast.FunctionDef):
            assert_same_parameters(name, stub, item)
            continue
        members = {node.name: node for node in stub.body}
        constructor = members.pop("__init__", None)
        if constructor:
            assert_same_parameters(name, constructor, item)
        assert set(members) == {m for m in vars(item) if not m.startswith("_")}, name
        for member, node in members.items():
            is_property = any(getattr(d, "id", "") == "property" for d in node.decorator_list)
            assert is_property == inspect.isgetsetdescriptor(vars(item)[member]), (name, member)
