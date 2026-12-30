"""Tests for Symfony route map parser."""
from scripts.parsers import PROJECT_ROOT, route_map


def test_parse_returns_expected_shape():
    result = route_map.parse(PROJECT_ROOT)
    assert "routes" in result
    assert "stats" in result
    assert "total_routes" in result["stats"]
    assert "by_prefix" in result["stats"]


def test_finds_api_routes():
    result = route_map.parse(PROJECT_ROOT)
    api_routes = [r for r in result["routes"] if r["path"].startswith("/api")]
    assert len(api_routes) >= 5, f"Expected >=5 API routes, got {len(api_routes)}"


def test_route_has_required_fields():
    result = route_map.parse(PROJECT_ROOT)
    assert result["routes"], "Expected at least one route"
    route = result["routes"][0]
    assert route["path"].startswith("/")
    assert "methods" in route
    assert "controller" in route
    assert "action" in route
    assert "file" in route
    assert "services" in route
    assert isinstance(route["methods"], list)
    assert isinstance(route["services"], list)


def test_class_prefix_is_combined_with_method_path():
    """If a class has #[Route('/api/foo')] and a method has #[Route('/bar')],
    the combined path should be /api/foo/bar."""
    result = route_map.parse(PROJECT_ROOT)
    # ConsentApiController has class-level #[Route('/api/consent')]
    consent_routes = [r for r in result["routes"] if r["path"].startswith("/api/consent")]
    assert len(consent_routes) >= 1, f"Expected /api/consent routes, got {consent_routes}"


def test_methods_list_is_extracted_from_array_argument():
    """``methods: ['POST']`` must be parsed as ['POST'], not silently lost.

    Regression: the original ATTR regex used ``[^\\]]*`` for ``rest``, which
    stopped at the inner ``]`` of the methods array, causing the methods
    list extractor to find nothing.
    """
    result = route_map.parse(PROJECT_ROOT)
    start = next((r for r in result["routes"] if r["path"] == "/api/session/start"), None)
    assert start is not None, "expected /api/session/start to be discovered"
    assert "POST" in start["methods"], (
        f"expected POST in methods, got {start['methods']}"
    )


def _routes(tmp_path, body: str, header: str = "") -> list[dict]:
    """The routes of one controller with ``body`` inside the class."""
    folder = tmp_path / "src" / "Controller"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ThingController.php").write_text(
        f"<?php\nnamespace App\\Controller;\n{header}\nclass ThingController\n{{\n{body}\n}}\n",
        encoding="utf-8",
    )
    return route_map.parse(tmp_path)["routes"]


def test_two_actions_on_one_path_are_both_listed(tmp_path):
    routes = _routes(tmp_path, """
    #[Route('/thing/{id}', methods: ['PUT'])]
    public function update() {}
    #[Route('/thing/{id}', methods: ['DELETE'])]
    public function remove() {}
""")
    assert [(r["path"], r["methods"], r["action"]) for r in routes] == [
        ("/thing/{id}", ["PUT"], "update"),
        ("/thing/{id}", ["DELETE"], "remove"),
    ]


def test_path_per_locale_and_class_prefixes(tmp_path):
    routes = _routes(tmp_path, """
    #[Route(path: ['en' => '/about', 'bg' => '/za-nas'], name: 'about')]
    public function about() {}
    #[Route('', name: 'index')]
    public function index() {}
""", header="#[Route('/{_locale}', name: 'site_', requirements: ['_locale' => '[a-z]{2}'], methods: ['GET'])]")
    assert [(r["path"], r["name"], r["methods"]) for r in routes] == [
        ("/{_locale}/about", "site_about", ["GET"]),
        ("/{_locale}/za-nas", "site_about", ["GET"]),
        ("/{_locale}", "site_index", ["GET"]),
    ]


def test_locales_of_prefix_and_path_are_not_mixed(tmp_path):
    body = """
    #[Route(['en' => '/about', 'bg' => '/za-nas'])]
    public function about() {}
    #[Route('/faq')]
    public function faq() {}
"""
    routes = _routes(tmp_path, body, header="#[Route(['en' => '/en', 'bg' => '/bg'])]")
    assert [r["path"] for r in routes] == ["/en/about", "/bg/za-nas", "/en/faq", "/bg/faq"]


def test_routes_of_an_invokable_controller(tmp_path):
    header = "#[Route('/thing', name: 'thing', methods: ['GET'])]\n#[Route('/old-thing')]"
    body = """
    public function __construct(private readonly BillingService $billing) {}
    public function __invoke() { return $this->render('thing.html.twig'); }
"""
    routes = _routes(tmp_path, body, header)
    assert [(r["path"], r["name"], r["methods"], r["action"], r["template"]) for r in routes] == [
        ("/thing", "thing", ["GET"], "__invoke", "thing.html.twig"),
        ("/old-thing", None, [], "__invoke", "thing.html.twig"),
    ]

    # With a route on a method, the one above the class is a prefix again.
    routes = _routes(tmp_path, body + "#[Route('/list')]\npublic function list() {}", header)
    assert [(r["path"], r["action"]) for r in routes] == [("/thing/list", "list")]


def test_route_without_methods_accepts_any(tmp_path):
    routes = _routes(tmp_path, "#[Route('/any')]\npublic function any() {}")
    assert routes[0]["methods"] == []


def test_template_comes_from_the_action_itself(tmp_path):
    routes = _routes(tmp_path, """
    #[Route('/go')]
    public function go() { return $this->redirectToRoute('x'); }
    private function other() { return $this->render('other.html.twig'); }
    #[Route('/far')]
    public function far() {
        """ + "$x = 1;\n" * 900 + """
        return $this->render('far.html.twig');
    }
""")
    assert [r["template"] for r in routes] == [None, "far.html.twig"]


def test_services_after_an_attribute_with_parentheses(tmp_path):
    routes = _routes(tmp_path, """
    public function __construct(
        #[Autowire('%env(KEY)%')] private string $key,
        private readonly BillingService $billing,
    ) {}
    #[Route('/x')]
    public function x() {}
""")
    assert routes[0]["services"] == ["BillingService"]
