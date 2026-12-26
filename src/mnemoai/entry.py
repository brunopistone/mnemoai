"""Keep batch stdout clean even when config or provider imports print diagnostics."""

import contextlib
import sys


def cli():
    if sys.argv[1:2] == ["review-eval"]:
        with contextlib.redirect_stdout(sys.stderr):
            from mnemoai.client.reviews.review_eval import cli as run_eval
        raise SystemExit(run_eval(sys.argv[2:]))
    if sys.argv[1:2] == ["eval"]:
        from mnemoai.client.evaluations import cli as eval_cli

        raise SystemExit(eval_cli(sys.argv[2:]))
    if sys.argv[1:2] in (["exec"], ["review"]):
        with contextlib.redirect_stdout(sys.stderr):
            from mnemoai.client.batch import cli as batch_cli
        raise SystemExit(batch_cli(sys.argv[1], sys.argv[2:]))
    from mnemoai.main import cli as interactive

    return interactive()
