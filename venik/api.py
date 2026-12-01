import argparse
import difflib
import os
import sys
import yaml

from mlflow.tracking import MlflowClient


def parse_arguments():
    parser = argparse.ArgumentParser(description="Fetch information from the MLflow API")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("parameters", "metrics"):
        commands.add_parser(command).add_argument("run_id", help="The ID of the run")
    diff = commands.add_parser("diff", help="Compare the parameters of two runs")
    diff.add_argument("run_id", help="The ID of the first run")
    diff.add_argument("other_run_id", help="The ID of the second run")
    return parser.parse_args()


def print_parameter_diff(before, after, before_id, after_id):
    lines = difflib.unified_diff(
        yaml.safe_dump(before, sort_keys=True).splitlines(),
        yaml.safe_dump(after, sort_keys=True).splitlines(),
        fromfile=before_id,
        tofile=after_id,
        n=0,
        lineterm="",
    )
    colors = {"-": "31", "+": "32", "@": "36"}
    for line in lines:
        color = colors.get(line[:1])
        print(f"\033[{color}m{line}\033[0m" if color else line)


def main(args):
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", None)
    if tracking_uri is None:
        raise RuntimeError("Need MLFLOW_TRACKING_URI environment variable")
    client = MlflowClient(tracking_uri)
    run = client.get_run(args.run_id)
    if args.command == "diff":
        other = client.get_run(args.other_run_id)
        print_parameter_diff(run.data.params, other.data.params, args.run_id, args.other_run_id)
        return
    if args.command == "parameters":
        result = run.data.params
    elif args.command == "metrics":
        result = run.data.metrics
    else:
        assert False
    result = {k: v for k, v in sorted(result.items())}
    yaml.safe_dump(result, sys.stdout)


if __name__ == "__main__":
    args = parse_arguments()
    main(args)
