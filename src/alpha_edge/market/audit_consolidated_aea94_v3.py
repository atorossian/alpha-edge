"""Audit the pinned full-universe AEA-94 overlay index without activation."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from alpha_edge.market.build_priority_reconstruction_v3 import indexed
from alpha_edge.market.resolve_remaining_aea94_v3 import RETURNS, REVIEWS

PLAN = "aea94-consolidated-audit-plan-20261129"
HOLDS = {"coverage_hold_materialized", "documented_boundary_hold_candidate"}
SOURCE_COLS = ("asset_id", "provider_symbol", "open", "high", "low", "close", "adj_close", "volume", "dividends", "stock_splits", "currency_original")


def overlay_checks(base, final, events):
    """Verify source fidelity and explicitly materialized boundary holds."""
    failures = {}
    if not base.index.equals(final.index):
        return {"session_identity": ["index_mismatch"]}
    for col in SOURCE_COLS:
        if col not in base or col not in final:
            failures[f"source_{col}"] = ["missing_column"]
        elif not base[col].equals(final[col]):
            failures[f"source_{col}"] = ["source_changed"]
    released = base.historical_quarantine.eq(True) & ~final.historical_quarantine.eq(True)
    if released.any():
        failures["quarantine_released"] = list(final.index[released])
    if not final.production_eligible.eq(False).all():
        failures["production_eligible"] = ["non_false_flag"]
    for event in events:
        day = event["date"]
        if event["status"] == "documented_quarantine":
            if day not in final.index or not bool(final.at[day,"historical_quarantine"]):
                failures.setdefault("historical_event_quarantine", []).append(day)
        if event["status"] not in HOLDS:
            continue
        if (day not in final.index or not bool(final.at[day,"candidate_residual_boundary_review"])
                or final.loc[day,list(RETURNS)].notna().any()):
            failures.setdefault("boundary_hold", []).append(day)
    trade = final.loc[final.candidate_expected_session.eq(True)]
    for _, part in trade.groupby("candidate_segment_id",dropna=True):
        close = part.candidate_segment_adjusted_close
        ret = part.candidate_total_return.iloc[1:]
        expected = close.div(close.shift()).sub(1).iloc[1:]
        ok = np.isclose(ret,expected,rtol=1e-7,atol=1e-9,equal_nan=False)
        if not ok.all():
            failures.setdefault("segment_chain", []).extend(list(ret.index[~ok]))
    return failures


def run(s3,bucket,version,run_id,workers,execute):
    from alpha_edge.market.audit_silver_financial_acceptance_v3 import arithmetic_audit
    from alpha_edge.market.lakehouse_v3.storage import check_id,digest,json_bytes,put_immutable,read_object,verified_bytes,verified_frame
    check_id(run_id)
    if not 1<=workers<=16:raise ValueError("Invalid worker count")
    root=f"{REVIEWS}/{run_id}"
    def read(ref):return json.loads(verified_bytes(s3,bucket,ref))
    def save(key,doc):return put_immutable(s3,bucket,key,json_bytes(doc),content_type="application/json",scope=REVIEWS)
    plan_ref={"key":f"{REVIEWS}/{PLAN}/objects/{version}.json","sha256":version}
    plan=read(plan_ref)
    assets=plan["assets"]
    ids={a["asset_id"] for a in assets}
    events={(a["asset_id"],e["date"]) for a in assets for e in a["events"]}
    if len(assets)!=2028 or len(ids)!=2028 or len(events)!=3610 or sum(len(a["events"]) for a in assets)!=3610:
        raise ValueError("Unexpected audit population")
    def process(a):
        aid=a["asset_id"];key=f"{root}/checkpoints/{digest(aid.encode())}.json"
        old=read_object(s3,bucket,key,optional=True) if execute else None
        if old:
            blob,metadata=old;out=json.loads(blob)
            if digest(blob)!=metadata.get("sha256") or out["plan_version"]!=version or out["asset_id"]!=aid or out["candidate"]!=a["output"]:
                raise ValueError("Checkpoint pin mismatch")
            return out,True
        final=verified_frame(s3,bucket,a["output"])
        base=final if a["base"]==a["output"] else verified_frame(s3,bucket,a["base"])
        cal=verified_frame(s3,bucket,a["calendar"]);findings=verified_frame(s3,bucket,a["findings"])
        m=read(a["session_manifest"])
        raw=verified_frame(s3,bucket,{"key":m["source_data_key"],"sha256":m["source_data_sha256"]})
        if len(raw)!=a["source_rows"] or len(final)!=a["candidate_rows"] or not raw.asset_id.eq(aid).all() or not final.asset_id.eq(aid).all():
            raise ValueError(f"Source identity or row count mismatch: {aid}")
        _,_,_,summary=arithmetic_audit(final,cal,findings)
        failures=overlay_checks(indexed(base),indexed(final),a["events"])
        out={"asset_id":aid,"plan_version":version,"candidate":a["output"],"summary":summary,"overlay_failures":failures,
             "events":len(a["events"]),"materialized_holds":sum(e["status"] in HOLDS for e in a["events"]),
             "historical_event_holds":sum(e["status"]=="documented_quarantine" for e in a["events"])}
        if execute:save(key,out)
        return out,False
    reports=[];resumed=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(out,reused) in enumerate(pool.map(process,assets),1):
            reports.append(out);resumed+=int(reused)
            if i%50==0 or i==len(assets):print(f"[AEA94 consolidated audit] {i}/{len(assets)}; resumed={resumed}",flush=True)
    stats={"assets":len(reports),"events":sum(a["events"] for a in reports),"materialized_holds":sum(a["materialized_holds"] for a in reports),
           "historical_event_holds":sum(a["historical_event_holds"] for a in reports),
           "arithmetic_failure_types":dict(sum((Counter(a["summary"]["arithmetic_failures"]) for a in reports),Counter())),
           "arithmetic_failure_sessions":sum(len(a["summary"]["failure_sessions"]) for a in reports),
           "assets_with_overlay_failures":sum(bool(a["overlay_failures"]) for a in reports),
           "rows":sum(a["summary"]["rows"] for a in reports),"observed_total_returns":sum(a["summary"]["observed_total_returns"] for a in reports),
           "historical_quarantined_rows":sum(a["summary"]["historical_quarantined_rows"] for a in reports)}
    bad=[a for a in reports if a["overlay_failures"] or a["summary"]["failure_sessions"]]
    doc={"schema":"alpha_edge_aea94_consolidated_audit_v1","plan":plan_ref,"statistics":stats,"failures":bad,"audit_pass":not bad,
         "production_eligible":False,"quarantine_released":False,"financial_validation_complete":False}
    ref=save(f"{root}/manifest.json",doc) if execute else None
    return {"statistics":stats,"audit_pass":not bad,"failed_assets":[a["asset_id"] for a in bad],"output":ref}


def main():
    import boto3
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bucket",default="alpha-edge-algo");p.add_argument("--region",default="eu-west-1")
    p.add_argument("--plan-version",required=True);p.add_argument("--run-id",required=True);p.add_argument("--workers",type=int,default=4);p.add_argument("--execute",action="store_true")
    a=p.parse_args();print(json.dumps(run(boto3.client("s3",region_name=a.region),a.bucket,a.plan_version,a.run_id,a.workers,a.execute),indent=2,allow_nan=False))


if __name__=="__main__":main()
