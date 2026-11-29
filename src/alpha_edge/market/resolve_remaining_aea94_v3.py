"""Execute source-pinned issuer cash checks and coverage holds, never activate Silver."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from alpha_edge.market.build_priority_reconstruction_v3 import indexed
from alpha_edge.market.review_remaining_aea94_v3 import near, number

REVIEWS = "market/lake_v3/silver/financial_acceptance_reviews/v1/runs"
OUTPUT = "market/lake_v3/silver/priority_reconstruction_candidates/v1/runs"
QUEUE = "aea94-final-review-execution226-20261129"
RETURNS = ("candidate_price_return", "candidate_total_return", "candidate_reference_return", "candidate_adjustment_factor")
OHLC = ("open", "high", "low", "close")


def rebuild(frame):
    """Respect existing unavailable returns/segments; split newly held boundaries."""
    f = frame.copy()
    trade = f.index[f.candidate_expected_session.eq(True)]
    t = f.loc[trade].copy()
    previous = t.candidate_close.shift()
    value = t.candidate_close*t.candidate_share_multiplier + t.candidate_cash
    formulas = (t.candidate_close/previous-1, (value+t.candidate_spin_actual)/previous-1,
                (value+t.candidate_spin_reference)/previous-1,
                (1-(t.candidate_cash+t.candidate_spin_reference)/previous)/t.candidate_share_multiplier)
    for col, calc in zip(RETURNS, formulas):
        t.loc[t[col].notna(), col] = calc.loc[t[col].notna()]
    original_groups = list(t.groupby("candidate_segment_id", dropna=True, sort=False))
    for _, part in original_groups:
        ix = part.index
        ret = part.candidate_total_return.to_numpy(dtype=float)
        breaks = np.flatnonzero(~np.isfinite(ret[1:]) | (ret[1:] <= -1))+1
        limits = np.r_[0, breaks, len(part)]
        for start, end in zip(limits[:-1], limits[1:]):
            rows = ix[start:end]
            close = number(part.candidate_close.iloc[end-1])
            chain = np.cumprod((1+ret[start+1:end])[::-1])[::-1]
            if close is None or close <= 0 or not np.isfinite(chain).all() or not (chain>0).all():
                raise ValueError("Invalid adjustment segment")
            adjusted = np.r_[close/chain, close]
            t.loc[rows, "candidate_segment_adjusted_close"] = adjusted
            t.loc[rows, "candidate_segment_id"] = str(rows[-1])
            known = part.loc[rows, "candidate_adjusted_close"].notna()
            t.loc[rows, "candidate_adjusted_close"] = np.nan
            if end == len(part):
                t.loc[rows[known], "candidate_adjusted_close"] = adjusted[known]
    for col in (*RETURNS,"candidate_segment_id","candidate_adjusted_close","candidate_segment_adjusted_close"):
        f.loc[trade,col] = t[col]
    for col in OHLC[:-1]:
        for prefix in ("candidate_adjusted_", "candidate_segment_adjusted_"):
            f[prefix+col] = f["candidate_"+col]*f[prefix+"close"]/f.candidate_close
    f["candidate_large_return_review"] = f.candidate_total_return.abs().gt(.30)
    return f


def process_event(f, raw, e, responses, event):
    day, route = event["date"], event["route"]
    d = event["latest_diagnostic"]
    out = {"date":day,"route":route,"status":"retain_review","reason":d.get("reason","unresolved")}
    trade = f.index[f.candidate_expected_session.eq(True)]
    if route == "document_coverage_exception":
        # This is a candidate-level explicit review restriction, never a release.
        if day not in trade:
            return {**out,"status":"coverage_hold_no_expected_row"}, False
        f.at[day,"candidate_residual_boundary_review"] = True
        f.at[day,"candidate_provisional"] = True
        f.at[day,"candidate_return_review_required"] = True
        f.at[day,"candidate_unavailable_factor"] = True
        f.loc[day,list(RETURNS)] = np.nan
        return {**out,"status":"coverage_hold_materialized"}, True
    if route == "duplicate_ads_verify":
        next_day="2022-04-08"
        if (day in raw.index and next_day in raw.index and day in f.index and next_day in f.index
                and near(raw.at[day,"stock_splits"],.1) and near(raw.at[next_day,"stock_splits"],.1)
                and any(x["date"]==next_day for x in responses.get("splits",[]))
                and "candidate_residual_split_event" in f
                and near(f.at[day,"candidate_residual_split_event"],0)
                and near(f.at[next_day,"candidate_residual_split_event"],.1)):
            out["status"]="existing_duplicate_suppression_verified"
        return out,False
    if day not in trade or day not in raw.index or trade.get_loc(day)==0:
        return out, False
    pos=trade.get_loc(day); prev=trade[pos-1]
    if prev not in raw.index or e.empty or prev not in e.index or day not in e.index:
        return out, False
    p,c=(number(f.at[x,"candidate_close"]) for x in (prev,day))
    rp,rc=(number(raw.at[x,"close"]) for x in (prev,day))
    ep,ec=(number(e.at[x,"close"]) for x in (prev,day))
    if any(x is None or x<=0 for x in (p,c,rp,rc,ep,ec)):
        return out,False
    cash=number(f.at[day,"candidate_cash"])
    share=number(f.at[day,"candidate_share_multiplier"])
    if not near(share,1,1e-7) or number(f.at[day,"candidate_spin_actual"])!=0 or number(f.at[day,"candidate_spin_reference"])!=0:
        return out,False
    if not near(cash,d.get("candidate_cash"),1e-7):
        return {**out,"reason":"latest_overlay_cash_conflict"},False
    currency=str(raw.at[day,"currency_original"])
    if route in {"cash_patch","cash_preserve"}:
        terms=event["issuer_terms"];ratio=terms["ratio"]
        a=(event.get("anchor_review") or {}).get("anchor_diagnostic") or {}
        pre=d.get("pre") or a.get("best_pre");post=d.get("post") or a.get("best_post")
        if not pre or not post or currency!=terms["currency"] or not near(raw.at[day,"stock_splits"],ratio):
            return out,False
        if not near(post["scale"]/pre["scale"],ratio) or not near(p/rp,1,1e-7) or not near(c/rc,1,1e-7):
            return out,False
        if abs(c/p-ec*ratio/ep)>.005:
            return {**out,"reason":"issuer_event_boundary_disagreement"},False
        # Unit conversion is supported by the complete source share chain.
        later=raw.loc[raw.index>=day,"stock_splits"].fillna(0).replace(0,1)
        chain=float(later.prod())
        if not math.isfinite(chain) or chain<=0 or not near(pre["scale"],1/chain):
            return {**out,"reason":"full_share_chain_not_verified"},False
        proposed=terms["gross_cash_old_share"]/chain
        if not 0<=proposed<p:
            return out,False
        out.update(old_cash=cash,proposed_cash=proposed,return_diagnostic=(c+proposed)/p-1)
        if route=="cash_preserve":
            if near(cash,proposed,.0001):
                out["status"]="issuer_cash_preservation_candidate"
            return out,False
        f.at[day,"candidate_cash"]=proposed
        f.at[day,"candidate_provisional"]=True
        sources=set(str(f.at[day,"correction_sources"]).split(","))|{"issuer_cash_reconciliation"}
        f.at[day,"correction_sources"]=",".join(sorted(sources-{""}))
        out["status"]="issuer_cash_patch_candidate_written"
        return out,True
    if route=="stock_only_validate":
        provider_return=number(d.get("provider_price_return"))
        if cash==0 and d.get("pre") and d.get("post") and provider_return is not None and abs(c/p-1-provider_return)<=.005:
            out["status"]="preserve_zero_cash_stock_only_candidate"
        return out,False
    if route=="cash_match_validate":
        if near(cash,d.get("provider_cash_on_candidate_basis")) and cash is not None and 0<=cash<p:
            ret=number(f.at[day,"candidate_total_return"])
            if ret is not None and abs(ret)<=.30 and near(ret,(c+cash)/p-1,1e-7):
                out["status"]="issuer_cash_preservation_candidate"
        return out,False
    if route=="issuer_share_validate":
        pre,post=d.get("pre"),d.get("post");ratio=number(d.get("source_ratio"))
        if pre and post and ratio and cash==0:
            jump=post["scale"]/pre["scale"]
            provider_ratio=1 if near(jump,1) else ratio if near(jump,ratio) else None
            exact_div=[x for x in responses.get("div",[]) if x["date"]==day]
            if provider_ratio and not exact_div and abs(c/p-ec*provider_ratio/ep)<=.002:
                out["status"]="issuer_share_price_basis_candidate"
        return out,False
    return out,False


def run(s3,bucket,version,run_id,workers,execute):
    from alpha_edge.market.audit_silver_financial_acceptance_v3 import arithmetic_audit
    from alpha_edge.market.lakehouse_v3.storage import check_id,digest,json_bytes,parquet_bytes,put_immutable,read_object,verified_bytes,verified_frame
    check_id(run_id);root=f"{OUTPUT}/{run_id}"
    def read(ref):
        return json.loads(verified_bytes(s3,bucket,ref))
    def write(key,doc):
        return put_immutable(s3,bucket,key,json_bytes(doc),content_type="application/json",scope=OUTPUT)
    plan=read({"key":f"{REVIEWS}/{QUEUE}/objects/{version}.json","sha256":version})
    groups=defaultdict(list)
    for x in plan["entries"]:groups[x["asset_id"]].append(x)
    if len(plan["entries"])!=226 or len({(x["asset_id"],x["date"]) for x in plan["entries"]})!=226:
        raise ValueError("Unexpected plan population")
    def process(item):
        aid,events=item;token=digest(aid.encode());cp=f"{root}/checkpoints/{token}.json"
        existing=read_object(s3,bucket,cp,optional=True) if execute else None
        if existing:
            blob,metadata=existing;saved=json.loads(blob)
            if digest(blob)!=metadata.get("sha256") or saved["plan_version"]!=version or saved["asset_id"]!=aid:raise ValueError("Checkpoint mismatch")
            verified_bytes(s3,bucket,saved["output"])
            return saved,True
        first=events[0]
        for x in events:
            if any(x[k]!=first[k] for k in ("base_output","session_manifest","eodhd")):raise ValueError("Asset pin conflict")
        m=read(first["session_manifest"]);raw=indexed(verified_frame(s3,bucket,{"key":m["source_data_key"],"sha256":m["source_data_sha256"]}))
        f=indexed(verified_frame(s3,bucket,first["base_output"]))
        if not raw.asset_id.eq(aid).all() or ("asset_id" in f and not f.asset_id.eq(aid).all()):raise ValueError("Asset identity mismatch")
        src=read(first["eodhd"]);responses={k:json.loads(v["raw_json"]) for k,v in src["responses"].items()};e=pd.DataFrame(responses["eod"])
        if not e.empty:e=e.set_index("date").sort_index()
        if not e.index.is_unique:raise ValueError("Duplicate provider date")
        reports=[];changed=False
        for event in sorted(events,key=lambda x:x["date"]):
            r,modified=process_event(f,raw,e,responses,event);reports.append(r);changed|=modified
        if changed:f=rebuild(f)
        frame=f.reset_index();_,_,bad,_=arithmetic_audit(frame)
        if bad or f.production_eligible.any():raise ValueError(f"Candidate audit failure {aid}: {sorted(bad)}")
        out=first["base_output"]
        if execute and changed:
            blob=parquet_bytes(frame);out=put_immutable(s3,bucket,f"{root}/assets/{token}/prices-{digest(blob)}.parquet",blob,content_type="application/vnd.apache.parquet",scope=OUTPUT)
        result={"asset_id":aid,"symbol":first["symbol"],"plan_version":version,"base_output":first["base_output"],"output":out,"events":reports,"arithmetic_validation_pass":True}
        if execute:write(cp,result)
        return result,False
    assets=[];resumed=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(a,reused) in enumerate(pool.map(process,sorted(groups.items())),1):
            assets.append(a);resumed+=int(reused)
            if i%10==0 or i==len(groups):print(f"[AEA94 disposition execution] {i}/{len(groups)}; resumed={resumed}",flush=True)
    events=[r for a in assets for r in a["events"]]
    if len(events)!=226:raise ValueError("Incomplete run")
    doc={"schema":"alpha_edge_aea94_resolve_remaining_candidate_v1","plan_version":version,"assets":assets,"statistics":dict(Counter(x["status"] for x in events)),"production_eligible":False,"quarantine_released":False,"financial_validation_complete":False}
    ref=write(f"{root}/manifest.json",doc) if execute else None
    return {"statistics":doc["statistics"],"assets":len(assets),"output":ref}


def main():
    import boto3
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--bucket",default="alpha-edge-algo");p.add_argument("--region",default="eu-west-1");p.add_argument("--queue-version",required=True);p.add_argument("--run-id",required=True);p.add_argument("--workers",type=int,default=4);p.add_argument("--execute",action="store_true");a=p.parse_args()
    print(json.dumps(run(boto3.client("s3",region_name=a.region),a.bucket,a.queue_version,a.run_id,a.workers,a.execute),indent=2,allow_nan=False))


if __name__=="__main__":main()
