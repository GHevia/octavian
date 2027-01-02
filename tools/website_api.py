"""Keep the reference sidebar at the topic and module levels."""


def on_page_context(context, page, **kwargs):
    if page.meta.get("template") != "api.html":
        return

    # The full set of member headings is still in the document, where both
    # Material's search and the API finder can index it.
    for root in page.toc:
        for topic in root.children:
            for module in topic.children:
                module.children = []
