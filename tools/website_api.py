"""Build API lookup metadata and keep the sidebar at topic and module levels."""

import inspect
import re


def on_page_context(context, page, **kwargs):
    if page.meta.get("template") != "api.html":
        return

    import octavian

    # Use the package's actual public imports to distinguish e.g. solve()
    # from Mission.solve() and support aliases like study_grid.
    anchors = re.findall(r'id="(octavian\.[^"]+)" class="doc doc-heading"', page.content)
    exports = {}
    for name in octavian.__all__:
        obj = getattr(octavian, name)
        if not (inspect.isroutine(obj) or inspect.isclass(obj)):
            continue
        path = f"{obj.__module__}.{obj.__name__}"
        if path not in anchors:
            # Some definitions are documented at a re-exporting module.
            matches = [anchor for anchor in anchors if anchor.endswith("." + obj.__name__)]
            if len(matches) != 1:
                continue
            path = matches[0]
        exports[path] = name
    context["api_exports"] = exports

    # The full set of member headings is still in the document, where both
    # Material's search and the API finder can index it.
    for root in page.toc:
        for topic in root.children:
            for module in topic.children:
                module.children = []
