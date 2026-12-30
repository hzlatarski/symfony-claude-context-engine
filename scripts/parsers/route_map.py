"""Symfony route map parser.

Extracts #[Route(...)] attributes from src/Controller/**/*.php, resolving
class-level prefixes and method-level suffixes. Links routes to the
templates they render and the services they inject.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import FileMemo, scan_files

# Matches: #[Route('/path', name: 'foo', methods: ['GET','POST'])]
# ``args`` is everything between the parentheses. Strings and one level of
# ``[...]`` are consumed whole, so a ``]`` or ``)`` inside
# ``methods: ['POST']`` or ``requirements: ['id' => '[a-z]+']`` does not end
# the attribute.
_STRING = r"'[^']*'|\"[^\"]*\""
_ROUTE_ATTR_RE = re.compile(
    rf"#\[Route\s*\((?P<args>(?:{_STRING}|\[(?:{_STRING}|[^\]'\"])*\]|[^\[\]'\"])*)\]",
)

# The path is the first argument or ``path:``. It is one string, or one string
# per locale: ``['en' => '/about', 'bg' => '/za-nas']``.
_PATH_RE = re.compile(
    rf"(?:^|,)\s*path\s*:\s*(?P<named>{_STRING}|\[(?:{_STRING}|[^\]'\"])*\])"
    rf"|^\s*(?P<first>{_STRING}|\[(?:{_STRING}|[^\]'\"])*\])",
)
_LOCALE_PATH_RE = re.compile(rf"({_STRING})\s*=>\s*({_STRING})")

# Grab name: 'foo' from the rest of the attribute args
_NAME_RE = re.compile(r"name\s*:\s*['\"]([^'\"]+)['\"]")

# Grab methods: ['GET', 'POST'] or methods: 'GET'
_METHODS_LIST_RE = re.compile(r"methods\s*:\s*\[([^\]]*)\]")
_METHODS_SINGLE_RE = re.compile(r"methods\s*:\s*['\"]([A-Z]+)['\"]")
_METHOD_ITEM_RE = re.compile(r"['\"]([A-Z]+)['\"]")

# Matches: class FooController
_CLASS_RE = re.compile(r"^\s*(?:final\s+|abstract\s+|readonly\s+)*class\s+(\w+)", re.MULTILINE)

# Matches: namespace App\Controller\Api;
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+(App\\[\w\\]+)\s*;", re.MULTILINE)

# Matches: public function foo(
_FUNCTION_RE = re.compile(r"public\s+function\s+(\w+)\s*\(")
_INVOKE_RE = re.compile(r"public\s+function\s+(__invoke)\s*\(")
_NEXT_METHOD_RE = re.compile(r"\bfunction\s+\w+\s*\(")
_CONSTRUCTOR_RE = re.compile(r"function\s+__construct\s*\(")

# Matches: $this->render('path/to/template.html.twig'
_RENDER_RE = re.compile(r"\$this->render\s*\(\s*['\"]([^'\"]+\.html\.twig)['\"]")

# Matches constructor argument types: private readonly FooService $foo
_CTOR_PARAM_RE = re.compile(
    r"(?:private|protected|public)?\s*(?:readonly\s+)?(\\?[\w\\]+)\s+\$\w+",
)


def _extract_paths(args: str) -> dict[str | None, str]:
    """The paths of a route attribute by locale; one under None when it has no locales."""
    match = _PATH_RE.search(args)
    if match is None:
        return {None: ""}
    value = match.group("named") or match.group("first")
    if value.startswith("["):
        paths = {locale[1:-1]: path[1:-1] for locale, path in _LOCALE_PATH_RE.findall(value)}
        return paths or {None: ""}
    return {None: value[1:-1]}


def _join_paths(
    prefixes: dict[str | None, str], paths: dict[str | None, str],
) -> list[str]:
    """Class prefix + action path. With locales on both, only equal ones meet."""
    return [
        (prefix.rstrip("/") + "/" + path.lstrip("/")).rstrip("/") or "/"
        for prefix_locale, prefix in prefixes.items()
        for locale, path in paths.items()
        if prefix_locale is None or locale is None or prefix_locale == locale
    ]


def _extract_methods(attr_rest: str) -> list[str]:
    """The methods argument of a route attribute. Empty means any method."""
    list_match = _METHODS_LIST_RE.search(attr_rest)
    if list_match:
        return [m.group(1) for m in _METHOD_ITEM_RE.finditer(list_match.group(1))]
    single_match = _METHODS_SINGLE_RE.search(attr_rest)
    if single_match:
        return [single_match.group(1)]
    return []


def _constructor_params(content: str) -> str:
    """The parameter list of ``__construct``, attributes with ``(...)`` included."""
    match = _CONSTRUCTOR_RE.search(content)
    if match is None:
        return ""
    depth = 1
    for position in range(match.end(), len(content)):
        if content[position] == "(":
            depth += 1
        elif content[position] == ")":
            depth -= 1
            if not depth:
                return content[match.end():position]
    return ""


def _extract_services_from_constructor(content: str) -> list[str]:
    """Pull injected service short names from the __construct block."""
    params = _constructor_params(content)
    services: list[str] = []
    for type_match in _CTOR_PARAM_RE.finditer(params):
        typ = type_match.group(1).lstrip("\\")
        short = typ.split("\\")[-1]
        # Filter out framework types by convention: keep only App\... services
        if "App\\" in typ or short.endswith(("Service", "Repository", "Manager", "Factory", "Provider", "Handler")):
            services.append(short)
    return services


def _parse_controller(source: bytes, rel_path: str) -> list[dict]:
    """The routes one controller file declares."""
    content = source.decode("utf-8", errors="replace").replace("\r\n", "\n")
    ns_match = _NAMESPACE_RE.search(content)
    class_match = _CLASS_RE.search(content)
    if not ns_match or not class_match:
        return []
    fqcn = f"{ns_match.group(1)}\\{class_match.group(1)}"
    services = _extract_services_from_constructor(content)

    # A #[Route] above the class gives every action a path and name prefix.
    class_route = _ROUTE_ATTR_RE.search(content, 0, class_match.start())
    class_args = class_route.group("args") if class_route else ""
    class_name = _NAME_RE.search(class_args)

    routes: list[dict] = []

    def add(
        action: re.Match[str], paths: list[str], name: str | None, methods: list[str],
    ) -> None:
        next_method = _NEXT_METHOD_RE.search(content, action.end())
        render = _RENDER_RE.search(
            content, action.end(), next_method.start() if next_method else len(content),
        )
        for path in paths:
            routes.append({
                "path": path,
                "name": name,
                "methods": methods,
                "controller": fqcn,
                "action": action.group(1),
                "file": rel_path,
                "template": render.group(1) if render else None,
                "services": services,
            })

    for attribute in _ROUTE_ATTR_RE.finditer(content, class_match.start()):
        action = _FUNCTION_RE.search(content, attribute.end())
        if action is None:
            continue
        args = attribute.group("args")
        name = _NAME_RE.search(args)
        add(
            action,
            _join_paths(_extract_paths(class_args), _extract_paths(args)),
            (class_name.group(1) if class_name else "") + name.group(1) if name else None,
            _extract_methods(args) or _extract_methods(class_args),
        )

    invoke = _INVOKE_RE.search(content, class_match.start())
    if not routes and invoke is not None:
        # Without a route on any method, the ones above the class are the
        # routes of ``__invoke`` and not a prefix.
        for attribute in _ROUTE_ATTR_RE.finditer(content, 0, class_match.start()):
            args = attribute.group("args")
            name = _NAME_RE.search(args)
            add(
                invoke,
                _join_paths({None: ""}, _extract_paths(args)),
                name.group(1) if name else None,
                _extract_methods(args),
            )
    return routes


_memo: FileMemo[list[dict]] = FileMemo()


def parse(project_root: Path) -> dict:
    """Scan src/Controller/**/*.php and build the route table.

    ``routes`` is a list: one path can have several actions, one per HTTP
    method.
    """
    controller_dir = project_root / "src" / "Controller"
    routes = [
        route
        for _rel, file_routes in _memo.read(
            controller_dir,
            scan_files(controller_dir, ".php"),
            lambda source, rel: _parse_controller(source, f"src/Controller/{rel}"),
        )
        for route in file_routes
    ]

    by_prefix: dict[str, int] = {}
    for route in routes:
        prefix = "/" + route["path"].split("/")[1]
        by_prefix[prefix] = by_prefix.get(prefix, 0) + 1

    return {
        "routes": routes,
        "stats": {
            "total_routes": len(routes),
            "by_prefix": by_prefix,
        },
    }
