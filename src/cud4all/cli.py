import argparse
import json
from .doctor import inventory

def main(argv=None):
    parser = argparse.ArgumentParser(prog="cud4all")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor = sub.add_parser("doctor", help="Read-only hardware inventory")
    doctor.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = inventory()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("Cud4All Doctor — hardware inventory (no compute test)")
        for key, value in report.items():
            print(f"{key}: {value}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
