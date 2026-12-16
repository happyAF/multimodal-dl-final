"""Compare methods on independently reviewed score notes and summarize separate listening windows."""

import argparse
import json
import math
from pathlib import Path


METHODS = ("rule", "timing", "joint")
VERDICTS = {"note": ("different", "matches", "unsure"), "window": ("found", "none", "unsure")}


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def pitch(value):
    return type(value) is int and 0 <= value <= 127


def validate_trials(key):
    if not isinstance(key, dict) or not isinstance(key.get("review_id"), str) or not key["review_id"]:
        raise ValueError("Expected a review key with a review_id.")
    if not isinstance(key.get("trials"), list) or not key["trials"]:
        raise ValueError("The key needs at least one trial.")
    trials = {}
    windows = []
    targets = set()
    for trial in key["trials"]:
        if not isinstance(trial, dict):
            raise ValueError("Expected a trial object.")
        trial_id, kind = trial.get("id"), trial.get("kind")
        if not isinstance(trial_id, str) or not trial_id or trial_id in trials:
            raise ValueError(f"Invalid or duplicate trial ID: {trial_id!r}")
        if kind not in ("note", "window"):
            raise ValueError(f"{trial_id}: unknown trial kind.")
        start, end = trial.get("start"), trial.get("end")
        if not number(start) or not number(end) or not 0 <= start < end:
            raise ValueError(f"{trial_id}: invalid excerpt bounds.")
        if kind == "window":
            if any(trial.get(method, False) is not False for method in METHODS):
                raise ValueError(f"{trial_id}: window contains an alert.")
            windows.append((start, end))
        else:
            t, bar, beat = trial.get("time"), trial.get("bar"), trial.get("beat")
            if (not number(t) or not start <= t <= end or type(bar) is not int or bar < 0
                    or not number(beat) or beat < 1):
                raise ValueError(f"{trial_id}: invalid target position.")
            if not pitch(trial.get("expected")) or (trial.get("played") is not None and not pitch(trial["played"])):
                raise ValueError(f"{trial_id}: invalid target pitch.")
            if any(type(trial.get(method)) is not bool for method in METHODS):
                raise ValueError(f"{trial_id}: each method needs a boolean decision.")
            pool = trial.get("pool", "mxl_rule")
            if pool not in ("mxl_rule", "midi_edition"):
                raise ValueError(f"{trial_id}: unknown note pool.")
            if pool == "mxl_rule" and not trial["rule"]:
                raise ValueError(f"{trial_id}: MXL proposal requires a rule alert.")
            if pool == "midi_edition" and any(trial[method] for method in METHODS):
                raise ValueError(f"{trial_id}: edition-only checks must be unflagged by all MXL methods.")
            target = (t, trial["expected"])
            if target in targets:
                raise ValueError(f"{trial_id}: duplicate target note.")
            targets.add(target)
        trials[trial_id] = trial
    windows.sort()
    for (_, end), (start, _) in zip(windows, windows[1:]):
        if start < end:
            raise ValueError("Independent listening windows overlap.")
    if any(start <= t <= end for start, end in windows for t, _ in targets):
        raise ValueError("A listening window overlaps a note trial target.")
    return trials


def evaluate(key, review):
    trials = validate_trials(key)
    if not isinstance(review, dict) or review.get("review_id") != key["review_id"]:
        raise ValueError("The answers and key must have the same review_id.")
    answers = review.get("answers")
    if not isinstance(answers, dict) or answers.keys() - trials.keys():
        raise ValueError("Expected answers indexed by trial IDs from the key.")

    notes = {pool: dict.fromkeys(("pending", *VERDICTS["note"]), 0) for pool in ("mxl_rule", "midi_edition")}
    windows = dict.fromkeys(("pending", *VERDICTS["window"]), 0)
    methods = {
        method: dict.fromkeys(("confirmed_alerts", "false_alerts", "omitted_differences", "matching_unflagged"), 0)
        for method in METHODS
    }
    findings = []
    seen_findings = set()
    for trial_id, trial in trials.items():
        kind = trial["kind"]
        pool = trial.get("pool", "mxl_rule")
        counts = notes[pool] if kind == "note" else windows
        answer = answers.get(trial_id, {})
        if not isinstance(answer, dict) or not isinstance(answer.get("comment", ""), str):
            raise ValueError(f"{trial_id}: invalid answer or comment.")
        verdict = answer.get("verdict")
        missed = answer.get("missed", [])
        if not isinstance(missed, list) or (bool(missed) != (kind == "window" and verdict == "found")):
            raise ValueError(f"{trial_id}: a 'found' window needs at least one timestamp, and only it can have findings.")
        if verdict in (None, ""):
            counts["pending"] += 1
            continue
        if verdict not in VERDICTS[kind]:
            raise ValueError(f"{trial_id}: unexpected verdict {verdict!r}.")
        counts[verdict] += 1
        if kind == "note" and pool == "mxl_rule" and verdict != "unsure":
            if verdict == "different":
                flagged, unflagged = "confirmed_alerts", "omitted_differences"
            else:
                flagged, unflagged = "false_alerts", "matching_unflagged"
            for method in METHODS:
                methods[method][flagged if trial[method] else unflagged] += 1
        for event in missed:
            if not isinstance(event, dict):
                raise ValueError(f"{trial_id}: invalid finding.")
            t = event.get("time")
            if not number(t) or not trial["start"] <= t <= trial["end"]:
                raise ValueError(f"{trial_id}: finding time must lie in the excerpt on the recording clock.")
            expected, played = event.get("expected"), event.get("played")
            if any(p is not None and not pitch(p) for p in (expected, played)):
                raise ValueError(f"{trial_id}: invalid finding pitch.")
            identity = (t, expected, played)
            if identity in seen_findings:
                raise ValueError(f"{trial_id}: duplicate window finding.")
            seen_findings.add(identity)
            findings.append(dict(trial_id=trial_id, time=t, expected=expected, played=played))

    return {
        "review_id": key["review_id"],
        "complete": all(group["pending"] == 0 for group in (*notes.values(), windows)),
        "scope": "Methods count independently judged expected-note differences within MXL proposals. Edition checks and open listening windows are reported separately.",
        "note_verdicts_by_pool": notes,
        "methods_on_judged_mxl_rule_notes": methods,
        "window_verdicts": windows,
        "window_findings": sorted(findings, key=lambda entry: entry["time"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="Write the result JSON to this path (default: stdout).")
    args = parser.parse_args()
    try:
        key, review = (json.loads(path.read_text(encoding="utf-8")) for path in (args.key, args.answers))
        result = evaluate(key, review)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    content = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        if args.out.resolve() in (args.key.resolve(), args.answers.resolve()):
            parser.error("Choose an output path separate from the key and answers.")
        args.out.write_text(content, encoding="utf-8")
    else:
        print(content, end="")


if __name__ == "__main__":
    main()
