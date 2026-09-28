import re


def strip_annotations(ds):
    """Remove <<...>> calculator annotations from GSM8K answers. Applied to
    every split: fewshot exemplars lose their annotations (the point of the
    gsm8k_eot_noannot variant); test targets are unaffected downstream since
    metrics only consume the '#### N' tail, which stripping preserves."""
    return ds.map(lambda d: {"answer": re.sub(r"<<[^>]*>>", "", d["answer"])})
