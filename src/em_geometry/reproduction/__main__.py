"""Offline entry point for the Step 1 artifacts."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from em_geometry.evidence import under


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_ in (("anchors", "verify saved-distance parity"), ("report", "compare with Section 3")):
        command = commands.add_parser(name, help=help_)
        command.add_argument("--evidence-root", type=Path, required=True, help="snapshot tree containing data/ and results/")
        command.add_argument("--out-dir", type=Path, required=True, help="output directory separate from the evidence")
        if name == "anchors":
            command.add_argument("--anchor", default="all", help="all or one packaged anchor ID")
    args = parser.parse_args(argv)
    evidence, output = args.evidence_root.resolve(), args.out_dir.resolve()
    try:
        if output.is_relative_to(evidence) or evidence.is_relative_to(output):
            raise ValueError("out-dir and evidence-root must not overlap")
        filename = "replay_anchors.json" if args.command == "anchors" else "report.json"
        dest = under(output, filename)
        if args.command == "anchors":
            from .replay import replay_anchors
            report = replay_anchors(evidence, args.anchor)
            summary = f"PASS: {len(report['anchors'])} anchors"
        else:
            from .report import build_report, render_figure
            image = under(output, "comparison.png")
            report = build_report(evidence)
            summary = "Wrote Section 3 comparison and saved controls"
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        output.mkdir(parents=True, exist_ok=True)
        if args.command == "report":
            render_figure(report, image)
        # Replace via a new inode, including if an existing regular file is a hardlink.

        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output, delete=False) as temp:
            staged = Path(temp.name)
            try:
                temp.write(payload)
                temp.close()
                os.replace(staged, dest)
            finally:
                staged.unlink(missing_ok=True)
        print(f"{summary}: {dest}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{args.command} failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
