"""Approve and activate audited daily v3 snapshots for historical valuation."""

import argparse
import base64
import json
from datetime import date

import boto3
from botocore.exceptions import ClientError

from alpha_edge.market.lakehouse_v3.storage import (
    ROOT,
    LakehouseError,
    digest,
    json_bytes,
    put_json,
    verified_bytes,
)

SCOPE = f"{ROOT}/gold/production_daily/v1"
POINTER = f"{SCOPE}/current.json"
KEY_PARAMETER = "/alpha-edge/market-data/v3-release-review-key-arn"
ALGORITHM = "RSASSA_PSS_SHA_256"
USE = "historical_valuation"
AUDITS = (
    ("gold_returns_audit", "alpha_edge_gold_return_acceptance_v1"),
    ("gold_indicators_audit", "alpha_edge_gold_indicator_acceptance_v1"),
)


def candidate(s3, bucket, ref):
    """Verify the exact daily receipt, release lineage, and full-universe audits."""

    def read(artifact):
        return json.loads(verified_bytes(s3, bucket, artifact))

    receipt = read(ref)
    if (
        not ref["key"].startswith(f"{ROOT}/gold/daily/v1/runs/")
        or not ref["key"].endswith("/receipt.json")
        or receipt.get("schema") != "alpha_edge_daily_promotion_receipt_v1"
        or receipt.get("state") != "candidate_pass"
    ):
        raise LakehouseError("Expected a passing daily candidate receipt")
    bronze = read(receipt["bronze_replay"])
    verification = bronze["verification"]
    count = verification["expected"]
    run_id = bronze["run_id"]
    cutoff = run_id.removeprefix("bronze-daily-")
    if (
        bronze.get("schema") != "alpha_edge_bronze_daily_replay_inputs_v1"
        or run_id != f"bronze-daily-{date.fromisoformat(cutoff).isoformat()}"
        or verification["state"] != "pass"
        or verification["review_required"]
        or count <= 0
        or verification["committed"] != count
    ):
        raise LakehouseError("Expected a complete verified daily Bronze replay")
    inputs = read(receipt["inputs"])
    silver = read(receipt["silver_usd"])
    returns = read(receipt["gold_returns"])
    indicators = read(receipt["gold_indicators"])
    if (
        inputs.get("bronze_replay") != receipt["bronze_replay"]
        or inputs.get("end_exclusive") != cutoff
        or silver.get("plan") != inputs.get("adjusted_plan")
        or silver.get("fx") != inputs.get("fx_audit")
        or returns.get("silver") != receipt["silver_usd"]
        or indicators.get("gold") != receipt["gold_returns"]
        or indicators.get("acceptance") != receipt["gold_returns_audit"]
    ):
        raise LakehouseError("Release evidence does not describe the same daily snapshot")
    asset_ids = {row["asset_id"] for row in silver["assets"]}
    for document in (silver, returns, indicators):
        if len(document["assets"]) != count or {row["asset_id"] for row in document["assets"]} != asset_ids:
            raise LakehouseError("Release manifests disagree on asset population")
    for field, schema in AUDITS:
        audit = read(receipt[field])
        if (
            audit.get("schema") != schema
            or audit.get("state") != "pass"
            or audit.get("full_universe") is not True
            or audit.get("asset_count") != count
            or audit.get("passed_assets") != count
            or audit.get("failed_assets") != 0
            or len(audit["assets"]) != count
            or {row["asset_id"] for row in audit["assets"]} != asset_ids
            or audit.get("gold") != receipt["gold_returns"]
        ):
            raise LakehouseError(f"Incomplete or mismatched release audit: {field}")
        links = (
            {"silver": receipt["silver_usd"]}
            if field == "gold_returns_audit"
            else {"indicator": receipt["gold_indicators"], "acceptance": receipt["gold_returns_audit"]}
        )
        if any(audit.get(name) != expected for name, expected in links.items()):
            raise LakehouseError(f"Incorrect upstream audit links: {field}")
    return {
        "schema": "alpha_edge_daily_release_approval_v1",
        "bucket": bucket,
        "intended_use": USE,
        "end_exclusive": cutoff,
        "asset_count": count,
        "receipt": {"key": ref["key"], "sha256": ref["sha256"]},
        **{field: receipt[field] for field in ("silver_usd", "gold_returns", "gold_indicators")},
        "observation_time_verified": False,
    }


def _message(document):
    return bytes.fromhex(digest(json_bytes(document)))


def approve(s3, kms, bucket, key, document):
    signature = kms.sign(KeyId=key, Message=_message(document), MessageType="DIGEST", SigningAlgorithm=ALGORITHM)
    envelope = {"document": document, "signature": base64.b64encode(signature["Signature"]).decode("ascii")}
    return put_json(s3, bucket, f"{SCOPE}/approvals/{digest(json_bytes(envelope))}.json", envelope)


def verify_approval(s3, kms, bucket, key, ref):
    if not ref["key"].startswith(f"{SCOPE}/approvals/"):
        raise LakehouseError("Expected an approval reference")
    envelope = json.loads(verified_bytes(s3, bucket, ref))
    document = candidate(s3, bucket, envelope["document"]["receipt"])
    if (
        envelope["document"] != document
        or not kms.verify(
            KeyId=key,
            Message=_message(document),
            MessageType="DIGEST",
            SigningAlgorithm=ALGORITHM,
            Signature=base64.b64decode(envelope["signature"], validate=True),
        )["SignatureValid"]
    ):
        raise LakehouseError("Independent release signature did not verify")
    return document


def current(s3, bucket):
    try:
        response = s3.get_object(Bucket=bucket, Key=POINTER)
    except ClientError as exc:
        if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
            return None, None
        raise
    with response["Body"] as body:
        pointer = json.loads(body.read())
    if pointer.get("schema") != "alpha_edge_daily_release_pointer_v1":
        raise LakehouseError("Unexpected production release pointer")
    return pointer, response["ETag"]


def publish(s3, kms, bucket, key, approval, *, expected, execute=False, rollback=False):
    old, etag = current(s3, bucket)
    active = old["active"] if old else None
    if (active["sha256"] if active else "none") != expected:
        raise LakehouseError("Production pointer has changed since review")
    target = old.get("previous") if rollback and old else approval
    if not target or (rollback and old is None):
        raise LakehouseError("No previous approved release available")
    document = verify_approval(s3, kms, bucket, key, target)
    if active and active["sha256"] == target["sha256"]:
        return {"state": "already_active", "active": active}
    if active:
        prior = verify_approval(s3, kms, bucket, key, active)
        if not rollback and document["end_exclusive"] <= prior["end_exclusive"]:
            raise LakehouseError("Activation requires a later cutoff")
    pointer = {"schema": "alpha_edge_daily_release_pointer_v1", "active": target, "previous": active}
    if execute:
        condition = {"IfMatch": etag} if etag else {"IfNoneMatch": "*"}
        s3.put_object(Bucket=bucket, Key=POINTER, Body=json_bytes(pointer), ContentType="application/json", **condition)
        if current(s3, bucket)[0] != pointer:
            raise LakehouseError("Production pointer changed before readback")
    return {"state": "activated" if execute else "preview", **pointer, "release": document}


def load_active_release(s3, kms, bucket, key):
    """Resolve one verified snapshot for all three datasets."""
    pointer, _ = current(s3, bucket)
    if pointer is None:
        raise LakehouseError("No active daily release")
    return verify_approval(s3, kms, bucket, key, pointer["active"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "approve", "activate", "rollback", "current"))
    parser.add_argument("--bucket", default="alpha-edge-algo")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument("--profile")
    parser.add_argument("--key")
    parser.add_argument("--sha256")
    parser.add_argument("--expected-active")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.action in {"inspect", "approve", "activate"} and not (args.key and args.sha256):
        parser.error("--key and --sha256 are required")
    if args.action in {"activate", "rollback"} and not args.expected_active:
        parser.error("--expected-active is required, use 'none' for first activation")
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3 = session.client("s3")
    ref = {"key": args.key, "sha256": args.sha256}
    if args.action == "inspect":
        result = candidate(s3, args.bucket, ref)
    else:
        kms = session.client("kms")
        key = session.client("ssm").get_parameter(Name=KEY_PARAMETER)["Parameter"]["Value"]
        if args.action == "approve":
            result = candidate(s3, args.bucket, ref)
            if args.execute:
                result = approve(s3, kms, args.bucket, key, result)
        elif args.action == "current":
            pointer, _ = current(s3, args.bucket)
            result = {
                "pointer": pointer,
                "release": verify_approval(s3, kms, args.bucket, key, pointer["active"]) if pointer else None,
            }
        else:
            result = publish(
                s3,
                kms,
                args.bucket,
                key,
                ref,
                expected=args.expected_active,
                execute=args.execute,
                rollback=args.action == "rollback",
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
