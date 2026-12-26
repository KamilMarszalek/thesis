"""Command line: `python -m paper_trading <command>`.

serve            API + live scheduler (default live mode; PT_RUN_SCHEDULER=false serves a database read-only)
replay           replay the live engine on archived data into a separate database
verify-model     load a model package, check its inputs and strategy, and run a smoke inference
shared-code      SHA-256 of the production `quant` modules the strategy imports
openapi          write the OpenAPI schema (used to generate the frontend types)
parity           live/batch parity stages P1-P7: app vs quant batch, and vs archived backtest outputs
live-check       recompute a live session's features and scores from its stored data
"""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path


def _logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from paper_trading.api.app import build_app
    from paper_trading.runtime import Runtime
    from paper_trading.settings import load_settings

    settings = load_settings(host=args.host, port=args.port)
    _logging(settings.log_level)
    app = build_app(Runtime(settings))
    uvicorn.run(app, host=settings.host, port=settings.port, log_level=settings.log_level.lower())


def cmd_replay(args: argparse.Namespace) -> None:
    from paper_trading.engine.replay import run_replay
    from paper_trading.settings import load_settings

    override = None
    model_package = None
    if args.scores == "archive":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tests import reference

        override = reference.scored_tcn()
        model_package = reference.MODEL_PACKAGE
    settings = load_settings(model_package=model_package)
    _logging(settings.log_level)
    db = Path(args.db)
    if db.exists() and not args.resume:
        raise SystemExit(
            f"{db} exists; replay writes a new database (use --resume to continue its session)"
        )
    run_replay(
        settings,
        args.start,
        args.end,
        db_path=db,
        score_override=override,
        block_features=not args.strict,
        progress=lambda i, n, s: print(f"{i}/{n} cycles, {s:.0f} s", flush=True),
    )
    print(f"Replay written to {db}")


def cmd_verify_model(args: argparse.Namespace) -> None:
    from paper_trading.model.package import build_model, load_package
    from paper_trading.strategy.config import verify_strategy
    from paper_trading.strategy.features import verify_inputs

    package = load_package(args.package)
    verify_inputs(package.manifest)
    verify_strategy(package.strategy)
    model = build_model(package)
    print(
        json.dumps(
            {"identity": package.identity, "status": "OK", "model": type(model).__name__}, indent=2
        )
    )


def cmd_shared_code(_args: argparse.Namespace) -> None:
    from paper_trading import shared_code

    print(json.dumps(shared_code.report(), indent=2))


def cmd_openapi(args: argparse.Namespace) -> None:
    from paper_trading.api.app import build_app
    from paper_trading.runtime import Runtime
    from paper_trading.settings import load_settings

    settings = load_settings(run_scheduler=False)
    app = build_app(Runtime(settings), manage_runtime=False)
    Path(args.out).write_text(json.dumps(app.openapi(), indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")


def cmd_parity(args: argparse.Namespace) -> None:
    from paper_trading.parity import run

    run(
        [s.strip() for s in args.stages.split(",") if s.strip()],
        args.out,
        args.archive_db,
        args.model_db,
    )


def cmd_live_check(args: argparse.Namespace) -> None:
    from paper_trading.live_check import run
    from paper_trading.settings import load_settings

    db = Path(args.db).resolve()
    settings = load_settings(run_scheduler=False, var_dir=str(db.parent))
    run(db, args.out, settings)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="paper_trading",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("replay")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--db", required=True)
    p.add_argument("--scores", choices=["model", "archive"], default="model")
    p.add_argument("--strict", action="store_true", help="per-hour features under the as-of guard")
    p.add_argument("--resume", action="store_true", help="continue the session already in --db")
    p.set_defaults(fn=cmd_replay)
    p = sub.add_parser("verify-model")
    p.add_argument("package")
    p.set_defaults(fn=cmd_verify_model)
    p = sub.add_parser("shared-code")
    p.set_defaults(fn=cmd_shared_code)
    p = sub.add_parser("openapi")
    p.add_argument("--out", default="openapi.json")
    p.set_defaults(fn=cmd_openapi)
    p = sub.add_parser("parity")
    p.add_argument("--out", required=True)
    p.add_argument("--stages", default="P1P2,P3P4,P5,P6P7")
    p.add_argument("--archive-db")
    p.add_argument("--model-db")
    p.set_defaults(fn=cmd_parity)
    p = sub.add_parser(
        "live-check", help="recompute a live session's features and scores from its stored data"
    )
    p.add_argument("--db", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_live_check)
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
