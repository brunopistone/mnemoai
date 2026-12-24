"""Evaluate trusted-base review criteria on labelled, local Git history."""

import argparse
import contextlib
import json
import sys
from pathlib import Path


def score(expected, actual):
    def locations(rows):
        return {(r["path"], int(r["line"])) for r in rows}

    reference, found = locations(expected), locations(actual)
    return {
        "matched": len(reference & found),
        "missed": len(reference - found),
        "unmatched_findings": len(found - reference),
    }


def cli(argv):
    from mnemoai.client import batch

    parser = argparse.ArgumentParser(prog="mnemoai review-eval")
    parser.add_argument(
        "cases", type=Path, help="JSON array of {base,head,expected:[{path,line}]}"
    )
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            cases = json.loads(args.cases.read_text())
            if not isinstance(cases, list) or not 1 <= len(cases) <= 30:
                raise ValueError("Supply 1–30 labelled review cases")
            root = Path(
                batch._git(Path.cwd(), "rev-parse", "--show-toplevel").decode().strip()
            ).resolve()
            controller = batch.LangChainLLMController()
            controller.initialize_model()
            model = controller.get_model()
            results = []
            for item in cases:
                evidence = batch.branch_review(root, item["base"], item["head"])
                row = {
                    "base": evidence["base"],
                    "head": evidence["head"],
                    "omitted_or_truncated": evidence["omitted_or_truncated"],
                }
                for label, criteria in (
                    ("baseline", {}),
                    ("with_criteria", evidence["criteria"]),
                ):
                    prompt = json.dumps({**evidence, "criteria": criteria})
                    answer = batch.run_readonly(
                        model,
                        prompt,
                        root,
                        lambda *a, **kw: None,
                        schema=batch._FINDINGS,
                        review=True,
                    )
                    if not isinstance(answer, dict):
                        raise ValueError("Review must return a JSON object")
                    batch.check_locations(answer, evidence)
                    row[label] = score(item["expected"], answer["findings"])
                results.append(row)
        print(json.dumps({"cases": results}, ensure_ascii=False))
        return 0
    except (KeyboardInterrupt, Exception) as exc:
        print(
            f"Review evaluation failed ({type(exc).__name__}): {exc}", file=sys.stderr
        )
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
