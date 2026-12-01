from __future__ import annotations

import argparse

from unihealth.audit import audit_records, load_jsonl, write_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="unihealth")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit_parser = subparsers.add_parser("audit", help="Audit a landmark JSONL manifest")
    audit_parser.add_argument("--manifest", required=True)
    audit_parser.add_argument("--output", required=True)

    args = parser.parse_args()
    if args.command == "audit":
        records = load_jsonl(args.manifest)
        report = audit_records(records)
        write_report(report, args.output)
        print(f"Audit complete: {args.output}")
        print(
            f"Valid records: {report['records_valid']}/{report['records_total']}; "
            f"invalid: {report['records_invalid']}"
        )


if __name__ == "__main__":
    main()
