"""Run one experiment, reading a JSON object from a file or stdin."""

import argparse
import json
from pathlib import Path
import sys

from . import __version__, observations, scoring, thresholds

MODES = {"observations": observations, "scoring": scoring, "thresholds": thresholds}
MAX_BYTES = 4 * 1024 * 1024


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON property")
        result[key] = value
    return result


def reject(_):
    raise ValueError("use integers or fixed-point decimal strings")


def parse(stream):
    data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("input exceeds 4 MiB")
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=reject, parse_constant=reject)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("input", help="UTF-8 JSON file or - for stdin")
    parser.add_argument("--compact", action="store_true", help="omit indentation")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    try:
        if args.input == "-":
            data = parse(sys.stdin.buffer)
        else:
            with Path(args.input).open("rb") as stream:
                data = parse(stream)
        result = MODES[args.mode].analyze(data)
        out = json.dumps(result, allow_nan=False, indent=None if args.compact else 2)
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))
    print(out)


if __name__ == "__main__":
    main()
