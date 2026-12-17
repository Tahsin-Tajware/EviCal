"""Model names used in the paper, the thesis and the reports (draft v8, 2026-10-20).

The model has one name, EviCal (evidence-calibrated ranker), and was built in three pre-specified stages. Protocols,
code and result files keep the run names under which the work was done:

  run name                      paper name
  ECP (v1), ECP v1, ECP-GBDT    EviCal stage 1
  ECP-linear                    EviCal stage 1 (linear ranker)
  ECP-v2 (P5 candidate C3)      EviCal stage 2
  ECP-X (P10b candidate X4)     EviCal          (the final model, stage 3)

paper(text)   converts text written with the run names (verification templates, draft v6 and earlier) to the paper
              names. A bare "ECP" in run-name text always meant stage 1.
from_v7(text) converts text written with the draft-v7 paper names (ECP-core = stage 1, ECP-GB = stage 2, ECP = the
              final model) to the paper names, keeping every run name unchanged.
"""
import re

_FINAL = "\x00EVICALFINAL\x00"
_STAGES = "\x00EVICALSTAGES\x00"
RUN_NAMES = r"ECP\s*\(v1\)|ECP\s+v1\b|ECP-GBDT|ECP-v2|ECP-X|ECP-linear"


def paper(text):
    t = text.replace("ECP-X", _FINAL)
    t = t.replace("ECP-v2", "EviCal stage 2")
    t = re.sub(r"ECP\s*\(v1\)", "EviCal stage 1", t)
    t = re.sub(r"ECP\s+v1", "EviCal stage 1", t).replace("ECP-GBDT", "EviCal stage 1")
    t = t.replace("ECP-linear", "EviCal stage 1 (linear ranker)")
    t = t.replace("ECP family", _STAGES)
    t = re.sub(r"\bECP-(?=[\u0980-\u09FF])", "EviCal stage 1-", t)      # ECP- followed by a Bangla case suffix
    t = re.sub(r"\bECP\b(?![-\w(])", "EviCal stage 1", t)
    return t.replace(_FINAL, "EviCal").replace(_STAGES, "EviCal stages")


_V7_RULES = [
    (r"[Tt]he final ECP's", "EviCal's"), (r"[Tt]he final ECP\b", "EviCal"),
    (r"ECP-core \(stage 1\)", "EviCal stage 1"), (r"ECP-GB \(stage 2\)", "EviCal stage 2"),
    (r"ECP-GB \(stage 2, ", "EviCal stage 2 ("), (r"ECP \(stage 3, ", "EviCal ("), (r"ECP \(stage 3\)", "EviCal"),
    (r"ECP \(final, stage 3; ", "EviCal ("), (r"ECP \(final, stage 3\)", "EviCal"), (r"ECP \(final\)", "EviCal"),
    (r"ECP-core \(linear ranker\)", "EviCal stage 1 (linear ranker)"), (r"ECP-core, linear ranker", "EviCal stage 1, linear ranker"),
    (r"ECP-core", "EviCal stage 1"), (r"ECP-GB", "EviCal stage 2"), (r"ECP stages", "EviCal stages"), (r"\bECP\b", "EviCal"),
]


def from_v7(text):
    keep = {}

    def hide(m):
        k = "\x00RUN%d\x00" % len(keep)
        keep[k] = m.group(0)
        return k
    t = re.sub(RUN_NAMES, hide, text)
    for a, b in _V7_RULES:
        t = re.sub(a, b, t)
    for k, v in keep.items():
        t = t.replace(k, v)
    return t
