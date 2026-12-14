"""Condition labels and roles, resolved from the `dataset:` config."""
from __future__ import annotations
import numpy as np, warnings, difflib, re


# --- conditions ---
def match_condition(name, cfg):
    """Fuzzy-match a condition name to a label -> (label, score); keeps the name below match_ratio."""
    d = cfg["dataset"]["conditions"]
    labels = d.get("labels") or []
    if not labels:
        return name, None
    low = str(name).lower()
    best, score = None, 0.0
    for lab in labels:
        s = max(
            difflib.SequenceMatcher(None, low, lab.lower()).ratio(),
            1.0 if lab.lower() in low else 0.0,      # substring is a full match
        )
        if s > score:
            best, score = lab, s
    return (best, score) if score >= d["match_ratio"] else (name, score)


def label_conditions(names, cfg, order=None):
    """Label conditions; treatments by name, baseline = first condition matching no treatment."""
    d = cfg["dataset"]["conditions"]
    base = d["roles"].get("baseline")
    treatments = [l for l in (d.get("labels") or []) if l != base]
    sub = dict(cfg)
    sub["dataset"] = {**cfg["dataset"],
                      "conditions": {**d, "labels": treatments}}
    tails = condition_tails(names)
    out = []
    for n, tail in zip(names, tails):
        both = _named_drugs(tail, treatments)
        out.append("+".join(both) if len(both) > 1 else match_condition(n, sub)[0])
    unmatched = [i for i, (l, n) in enumerate(zip(out, names)) if l == n]
    if base and unmatched:
        # earliest unmatched condition is the baseline; any others keep their name
        out[unmatched[0]] = base
        unmatched = unmatched[1:]
    if unmatched:
        # keep the filename rather than guess, but warn
        warnings.warn(
            "these conditions match no label in dataset.conditions.labels and "
            "keep their filename, so they will not group with the same drug in "
            f"other recordings: {[names[i] for i in unmatched]}. Fix the "
            "filename, add the spelling to labels, or lower "
            f"dataset.conditions.match_ratio (currently {d['match_ratio']}).")
    return out


def role_mask(labels, cfg, role):
    """Mask of conditions filling a role ('silencing', 'baseline'); warns if none match."""
    want = cfg["dataset"]["conditions"]["roles"].get(role)
    labels = list(labels)
    if not want:
        return np.zeros(len(labels), bool)
    # a combined label ("Gabazine+TTX") fills the role of any of its drugs
    mask = np.array([str(want).lower() in str(l).lower().split("+") for l in labels])
    if not mask.any():
        warnings.warn(
            f"dataset.conditions.roles.{role} = {want!r} matches none of "
            f"{labels}. Any step depending on it will be skipped, not guessed.")
    return mask


# --- doses ---
_SEP = re.compile(r"[^A-Za-z0-9.µ]+")


def condition_tails(names):
    """Each name without the recording's shared prefix, extension and trailing file index (_00)."""
    names = [str(n) for n in names]
    if not names:
        return []
    stems = [re.sub(r"\.[A-Za-z0-9]+$", "", n) for n in names]
    pre = ""
    if len(stems) > 1:
        import os
        pre = os.path.commonprefix(stems)
        # keep the prefix only if it ends at a separator in every name, else back off to one
        if not all(len(t) == len(pre) or not t[len(pre)].isalnum() for t in stems):
            cut = max((i for i, ch in enumerate(pre) if not ch.isalnum()), default=-1)
            pre = pre[:cut + 1]
    return [re.sub(r"(^|[_-])\d{1,3}$", "", t[len(pre):].strip("_- ")).strip("_- ") for t in stems]


def _named_drugs(tail, labels):
    """Labels written out in `tail`, in filename order; a label inside a longer match is dropped."""
    low, hits = tail.lower(), []
    for lab in labels:
        for m in re.finditer(re.escape(lab.lower()), low):
            hits.append((m.start(), m.end(), lab))
    keep = [h for h in hits if not any(o[0] <= h[0] and h[1] <= o[1] and o != h for o in hits)]
    seen, out = set(), []
    for _, _, lab in sorted(keep):
        if lab not in seen:
            seen.add(lab); out.append(lab)
    return out


def _dose_regex(cfg):
    pat = cfg["dataset"]["conditions"].get("dose_pattern")
    return re.compile(pat, re.IGNORECASE) if pat else None


def _dose_text(m):
    """'0p5', 'UM' -> '0.5uM'; patterns without two groups give the whole match."""
    if m.re.groups < 2:
        return re.sub(r"\s+", "", m.group(0))
    num, unit = m.group(1).replace("p", ".").replace("P", "."), m.group(2)
    unit = unit[:-1].lower().replace("µ", "u") + unit[-1].upper() if len(unit) > 1 else unit
    return num + unit


def condition_doses(names, cfg):
    """Dose text per condition ('150uM+30uM'), '' when none is written or dose_pattern is empty."""
    rx = _dose_regex(cfg)
    if rx is None:
        return [""] * len(names)
    return ["+".join(_dose_text(m) for m in rx.finditer(t)) for t in condition_tails(names)]


def condition_notes(names, cfg):
    """Warnings for `mea conditions`: digits left unread, and same drug at an unknown or equal dose."""
    d = cfg["dataset"]["conditions"]
    base = d["roles"].get("baseline")
    treatments = [l for l in (d.get("labels") or []) if l != base]
    rx = _dose_regex(cfg)
    labels = label_conditions(names, cfg)
    doses = condition_doses(names, cfg)
    notes = []
    if len(names) > 1:
        for n, tail in zip(names, condition_tails(names)):
            rest = tail
            for lab in _named_drugs(tail, treatments):
                rest = re.sub(re.escape(lab), " ", rest, flags=re.IGNORECASE)
            if rx is not None:
                rest = rx.sub(" ", rest)
            odd = [w for w in _SEP.split(rest) if any(ch.isdigit() for ch in w)]
            if odd:
                notes.append(f"{n}: text not read as a drug or dose: {', '.join(odd)}")
    seen = {}
    for n, lab, dose in zip(names, labels, doses):
        if lab == base or lab == n:
            continue
        seen.setdefault((lab, dose), []).append(n)
    for (lab, dose), files in seen.items():
        if len(files) > 1:
            how = f"the same dose ({dose})" if dose else "no dose in the name"
            notes.append(f"{lab}: {len(files)} files with {how}, told apart only by filename: "
                         + ", ".join(files))
    return notes
