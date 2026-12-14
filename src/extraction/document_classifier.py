
import re


def classify_document(document):

    title = document["title"].lower()

    document_type = document.get(
        "document_type", ""
    ).lower()

    text = document["text"][:5000].lower()

    # Clinical trial registry
    if document["file_format"] == "json":

        return "clinical_trial_registry"

    # Health economics
    if re.search(
        r"cost.effectiveness|economic evaluation"
        r"|cost.utility|cost.benefit",
        title
    ):

        return "health_economics"

    # Review articles
    if (
        document_type in {
            "review-article",
            "systematic-review"
        }
        or re.search(
            r"systematic review|meta.analysis"
            r"|literature review|scoping review",
            title
        )
    ):

        return "review_article"

    # Preclinical research
    if re.search(
        r"\bmice\b|\bmouse\b|\brats?\b"
        r"|cell lines?|in vitro|murine",
        title
    ):

        return "preclinical_research"

    # Clinical research
    if re.search(
        r"\bpatients?\b|\bparticipants?\b"
        r"|clinical trial|cohort study"
        r"|randomi[sz]ed|real.world"
        r"|observational study",
        title
    ):

        return "clinical_research"

    if re.search(
        r"animal model|cell culture"
        r"|male rats|female rats"
        r"|male mice|female mice",
        text
    ):

        return "preclinical_research"

    if re.search(
        r"patients were|participants were"
        r"|patients with|participants with"
        r"|informed consent",
        text
    ):

        return "clinical_research"

    return "other_research"
