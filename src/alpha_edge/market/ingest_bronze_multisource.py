"""Run bounded Bronze acquisition using the existing provider-specific jobs."""

import argparse
import json

import boto3

from alpha_edge.market import ingest_bronze_full_history as provider_job
from alpha_edge.market import ingest_bronze_incremental as yahoo_job
from alpha_edge.market.economic_series_registry_v3 import PROVIDERS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", default=provider_job.DEFAULT_BUCKET)
    parser.add_argument("--region", default=provider_job.DEFAULT_REGION)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--source-fingerprint", required=True)
    parser.add_argument("--yahoo-parent-run-id", required=True)
    parser.add_argument("--yahoo-fallback-parent-run-id", action="append", default=[])
    parser.add_argument("--watermark-registry-sha256", required=True)
    parser.add_argument("--reference-registry-version", required=True)
    parser.add_argument("--eodhd-mapping-version", required=True)
    parser.add_argument("--allow-unmapped-eodhd", action="store_true", help="Report EODHD mapping gaps explicitly")
    parser.add_argument("--start", required=True, help="Inclusive EODHD and reference-series start")
    parser.add_argument("--end", required=True, help="Exclusive cutoff for all sources")
    parser.add_argument("--workers", type=int, default=4, help="Maximum concurrent assets or series per provider")
    parser.add_argument("--pause-seconds", type=float, default=0.5)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=args.region)
    common = {
        "end": args.end,
        "workers": args.workers,
        "pause_seconds": args.pause_seconds,
    }

    def run(provider: str, execute: bool) -> dict:
        if provider == "yahoo":
            return yahoo_job.ingest(
                s3,
                args.bucket,
                **common,
                run_id=args.run_id,
                fingerprint=args.source_fingerprint,
                parent_run_id=args.yahoo_parent_run_id,
                fallback_parent_run_ids=tuple(args.yahoo_fallback_parent_run_id),
                watermark_registry_sha256=args.watermark_registry_sha256,
                detect_revisions=True,
                execute=execute,
            )
        return provider_job.ingest(
            s3,
            args.bucket,
            **common,
            run_id=args.run_id,
            region=args.region,
            fingerprint=args.source_fingerprint if provider == "eodhd" else args.reference_registry_version,
            mapping_version=args.eodhd_mapping_version if provider == "eodhd" else None,
            allow_unmapped_eodhd=args.allow_unmapped_eodhd and provider == "eodhd",
            provider=provider,
            start=args.start,
            execute=execute,
        )

    sources = ("yahoo", "eodhd", *PROVIDERS)
    result = {source: run(source, False) for source in sources}
    if args.execute and not any(report.get("failed") for report in result.values()):
        result = {source: run(source, True) for source in sources}
    print(
        json.dumps(
            {
                source: {k: v for k, v in report.items() if k not in {"planned", "successes"}}
                for source, report in result.items()
            },
            indent=2,
        )
    )
    if any(report.get("failed") for report in result.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
