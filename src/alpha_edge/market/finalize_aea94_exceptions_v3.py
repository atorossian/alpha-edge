"""Stage the last AEA-94 exception dispositions, without activating production.

Use exact issuer chains where independently supported. Otherwise explicitly
block the event boundary, preserving observations and existing quarantine.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from alpha_edge.market.build_priority_reconstruction_v3 import indexed
from alpha_edge.market.resolve_remaining_aea94_v3 import OHLC, OUTPUT, RETURNS, REVIEWS, rebuild
from alpha_edge.market.review_remaining_aea94_v3 import near, number

QUEUE = "aea94-final149-execution-20261129"


def hold(f, day):
    """Hold the affected expected boundary, not every historical observation."""
    if day not in f.index or not bool(f.at[day, "candidate_expected_session"]):
        return False
    f.at[day, "candidate_residual_boundary_review"] = True
    f.at[day, "candidate_provisional"] = True
    f.at[day, "candidate_return_review_required"] = True
    f.at[day, "candidate_unavailable_factor"] = True
    f.loc[day, list(RETURNS)] = np.nan
    return True


def mark(f, days, name):
    f.loc[days, "candidate_provisional"] = True
    f.loc[days, "candidate_residual_volume_review"] = True
    f.loc[days, "correction_sources"] = f.loc[days, "correction_sources"].map(
        lambda s: ",".join(sorted(set(str(s).split(",")) | {name} - {""})).strip(",")
    )


def exact_factors(raw, terms):
    """Correct source-rounded/omitted share factors on dates BEFORE each event."""
    result = pd.Series(1.0, index=raw.index)
    for term in terms:
        day = term["date"]
        if day not in raw.index:
            raise ValueError("Issuer event missing from source sessions")
        source = number(raw.at[day, "stock_splits"])
        source = 1.0 if source == 0 else source
        legal = float(term["issuer_share_ratio"])
        if source is None or source <= 0 or legal <= 0:
            raise ValueError("Invalid source or issuer share ratio")
        result.loc[result.index < day] *= source/legal
    return result


def ohlc_agrees(raw, provider, dates, factor, tolerance=.005):
    """Strictly require all positive-volume source sessions in the tested interval."""
    dates = dates.intersection(raw.index)
    dates = dates[raw.loc[dates, "volume"].gt(0)]
    if len(dates) < 3 or not set(dates) <= set(provider.index):
        return False
    if not provider.loc[dates, "volume"].gt(0).all():
        return False
    for col in OHLC:
        a = raw.loc[dates, col]*factor.reindex(dates)
        b = provider.loc[dates, col]
        if not (np.isfinite(a).all() and np.isfinite(b).all() and a.gt(0).all() and b.gt(0).all()):
            return False
        if not (a.div(b).sub(1).abs() <= tolerance).all():
            return False
    return True


def scco_chain(f, raw, e, responses, terms):
    """Rebuild the exact current-share basis, including the omitted 2025 event.

    The pre-chain candidate prefix is transformed uniformly, preserving its
    existing return and distribution semantics. Nothing crosses an unverified
    provider basis; a failed check returns the original frame.
    """
    terms = sorted(terms, key=lambda x: x["date"])
    if len(terms) != 10 or e.empty:
        return f, None, "issuer_chain_unavailable"
    day = terms[0]["date"]
    trade = f.index[f.candidate_expected_session.eq(True)]
    if not set(t["date"] for t in terms) <= set(trade) or not set(trade[trade >= day]) <= set(raw.index):
        return f, None, "issuer_session_missing"
    try:
        factors = exact_factors(raw, terms)
    except ValueError:
        return f, None, "invalid_share_chain"
    before = trade[trade < day][-40:]
    after = trade[trade >= day]
    if not raw.loc[after,"volume"].gt(0).all():
        return f,None,"unverified_trading_observation_in_chain"
    if not ohlc_agrees(raw, e, before, factors) or not ohlc_agrees(raw, e, after, factors):
        return f, None, "issuer_chain_full_ohlc_conflict"
    # No unaccounted share event may enter the reconstructed interval.
    event_days = {t["date"] for t in terms}
    splits = raw.loc[raw.index >= day, "stock_splits"].fillna(0)
    if set(splits.index[splits.ne(0)]) - event_days:
        return f, None, "additional_share_event"
    if not f.loc[after, "candidate_share_multiplier"].eq(1).all():
        return f, None, "existing_share_multiplier_conflict"
    # Cross-check all exact cash entitlements on EODHD's post-event share basis.
    div = responses.get("div", [])
    for t in terms:
        d = t["date"]
        matched = [x for x in div if x["date"] == d and x.get("currency") == "USD"]
        expected = t["normalized_cash_on_exact_share_basis"]*t["issuer_share_ratio"]
        if len(matched) != 1 or not near(matched[0].get("value"), expected, .0001):
            return f, None, "issuer_cash_chain_conflict"
        if str(raw.at[d, "currency_original"]) != "USD":
            return f, None, "currency_conflict"
    if (set(f.loc[after].index[f.loc[after,"candidate_cash"].ne(0)]) - event_days
            or f.loc[after,"candidate_spin_actual"].ne(0).any()
            or f.loc[after,"candidate_spin_reference"].ne(0).any()):
        return f, None, "additional_distribution_conflict"
    # Validate a single uniform adjustment to the prior candidate normalization.
    matched = before.intersection(raw.index).intersection(e.index)
    p = f.loc[matched, "candidate_close"]
    target = raw.loc[matched,"close"]*factors.loc[matched]
    ratios = target/p
    if len(ratios)<3 or not np.isfinite(ratios).all() or not ratios.gt(0).all():
        return f,None,"prefix_candidate_basis_missing"
    prefix = float(ratios.median())
    if (ratios/prefix-1).abs().max() > .005:
        return f,None,"prefix_candidate_basis_conflict"
    g=f.copy();prior=g.index[g.index<day];tail=g.index[g.index>=day]
    if not set(tail)<=set(raw.index):
        return f,None,"tail_source_rows_missing"
    for col in OHLC:
        g.loc[prior,"candidate_"+col]*=prefix
        g.loc[tail,"candidate_"+col]=raw.loc[tail,col]*factors.loc[tail]
    for col in ("candidate_cash","candidate_spin_actual","candidate_spin_reference"):
        g.loc[prior,col]*=prefix
    for t in terms:
        d=t["date"]
        g.at[d,"candidate_cash"]=t["normalized_cash_on_exact_share_basis"]
        g.at[d,"candidate_residual_split_event"]=t["issuer_share_ratio"]
    mark(g,g.index,"issuer_exact_share_chain")
    return g,{"prefix_multiplier":prefix,"issuer_events":len(terms),"first_event":day,"source_rows_reconstructed":len(tail)},None


def ggbr_segment(f,raw,e,event):
    """Repair only the verified 2000–2003 quotation segment; hold its start."""
    start,end="2000-05-02","2003-05-02"
    if e.empty or start not in raw.index or end not in raw.index:
        return f,None,"segment_source_missing"
    trade=f.index[f.candidate_expected_session.eq(True)]
    if start not in trade or end not in trade:
        return f,None,"segment_session_missing"
    days=f.index[(f.index>=start)&(f.index<end)]
    if not set(days)<=set(raw.index):
        return f,None,"segment_source_rows_missing"
    span=trade[(trade>=start)&(trade<end)]
    prior=(event.get("anchor_review") or {}).get("anchor_diagnostic") or {}
    pre=prior.get("best_pre") or {};post=prior.get("best_post") or {}
    if not pre.get("scale") or not post.get("scale"):
        return f,None,"segment_anchors_missing"
    if not near(post["scale"]/pre["scale"],.001,.02):
        return f,None,"segment_quote_ratio_conflict"
    factor=pd.Series(float(pre["scale"]),index=raw.index)
    # All OHLC fields must support the same original Yahoo/EODHD quote basis.
    inverse=1/factor
    if not ohlc_agrees(raw,e,span,inverse,.02):
        return f,None,"full_historical_segment_ohlc_not_verified"
    if (f.loc[days,"candidate_cash"].ne(0).any() or f.loc[days,"candidate_spin_actual"].ne(0).any()
            or f.loc[days,"candidate_spin_reference"].ne(0).any()):
        return f,None,"segment_cash_or_noncash_basis_requires_reconciliation"
    for col in OHLC:
        if not np.allclose(f.loc[days,"candidate_"+col],raw.loc[days,col],rtol=1e-7,atol=1e-9,equal_nan=True):
            return f,None,"existing_segment_correction_conflict"
    prev=trade[trade.get_loc(end)-1]
    if prev not in e.index or end not in e.index:
        return f,None,"segment_boundary_provider_missing"
    multiplier=1/1300
    c=float(f.at[end,"candidate_close"]);p=float(f.at[prev,"candidate_close"])*multiplier
    provider=float(e.at[end,"close"])*1.3/float(e.at[prev,"close"])
    if p<=0 or abs(c/p-provider)>.005:
        return f,None,"segment_boundary_conflict"
    g=f.copy()
    for col in OHLC:g.loc[days,"candidate_"+col]*=multiplier
    g.loc[days,"candidate_volume"]=np.nan;g.loc[days,"candidate_adjusted_volume"]=np.nan
    g.at[end,"candidate_residual_split_event"]=.0013
    mark(g,days,"issuer_legal_ratio_quote_segment")
    hold(g,start)  # Prior quotation regime is not established.
    for d in span[~raw.loc[span,"volume"].gt(0)]:
        hold(g,d)
    return g,{"segment_start":start,"segment_end_exclusive":end,"multiplier":multiplier,"rows":len(days),"boundary_return":c/p-1},None


def corroborate(f,raw,e,x,responses):
    d=x["latest_diagnostic"];day=x["date"]
    trade=f.index[f.candidate_expected_session.eq(True)]
    if day not in trade or trade.get_loc(day)==0 or e.empty:return False
    prev=trade[trade.get_loc(day)-1]
    if day not in e.index or prev not in e.index:return False
    pre,post=d.get("pre"),d.get("post")
    if not pre or not post or not pre.get("full_ohlc") or not post.get("full_ohlc"):return False
    ratio=x["additional_share_evidence"]["ratio"]
    if not near(d.get("source_ratio"),ratio):return False
    jump=post["scale"]/pre["scale"]
    provider_ratio=1 if near(jump,1) else ratio if near(jump,ratio) else None
    if provider_ratio is None:return False
    if any(z["date"]==day for z in responses.get("div",[])):return False
    if any(number(f.at[day,c])!=0 for c in ("candidate_cash","candidate_spin_actual","candidate_spin_reference")):return False
    if not near(f.at[day,"candidate_share_multiplier"],1,1e-7):return False
    p,c=(number(f.at[z,"candidate_close"]) for z in (prev,day));ep,ec=(number(e.at[z,"close"]) for z in (prev,day))
    if any(v is None or v<=0 for v in (p,c,ep,ec)):return False
    return abs(c/p-ec*provider_ratio/ep)<=.002


def adjacent_distribution(f,e,x,responses):
    """Confirm the split session and separately recorded adjacent cash date."""
    day=x["date"];d=x["latest_diagnostic"]
    a=(x.get("anchor_review") or {}).get("anchor_diagnostic") or {}
    pre,post=a.get("best_pre"),a.get("best_post")
    ratio=number(a.get("provider_split_ratio"))
    if not pre or not post or not ratio or not near(post["scale"]/pre["scale"],ratio):return False
    trade=f.index[f.candidate_expected_session.eq(True)]
    if day not in trade or trade.get_loc(day)==0:return False
    prev=trade[trade.get_loc(day)-1]
    if e.empty or day not in e.index or prev not in e.index:return False
    if any(number(f.at[day,c])!=0 for c in ("candidate_cash","candidate_spin_actual","candidate_spin_reference")):return False
    if not near(f.at[day,"candidate_share_multiplier"],1,1e-7):return False
    rows=d.get("nearby_distributions") or []
    if not rows:return False
    for row in rows:
        dd=row["date"]
        if dd==day or dd not in trade or not near(f.at[dd,"candidate_cash"],row.get("value"),.005):return False
    p,c=(number(f.at[z,"candidate_close"]) for z in (prev,day));ep,ec=(number(e.at[z,"close"]) for z in (prev,day))
    if any(v is None or v<=0 for v in (p,c,ep,ec)):return False
    return abs(c/p-ec*ratio/ep)<=.002


def run(s3,bucket,version,run_id,workers,execute):
    from alpha_edge.market.audit_silver_financial_acceptance_v3 import arithmetic_audit
    from alpha_edge.market.lakehouse_v3.storage import check_id,digest,json_bytes,parquet_bytes,put_immutable,read_object,verified_bytes,verified_frame
    check_id(run_id);root=f"{OUTPUT}/{run_id}"
    def read(ref):return json.loads(verified_bytes(s3,bucket,ref))
    def write(key,doc):return put_immutable(s3,bucket,key,json_bytes(doc),content_type="application/json",scope=OUTPUT)
    plan=read({"key":f"{REVIEWS}/{QUEUE}/objects/{version}.json","sha256":version})
    groups=defaultdict(list)
    for x in plan["entries"]:groups[x["asset_id"]].append(x)
    if len(plan["entries"])!=149 or len({(x["asset_id"],x["date"]) for x in plan["entries"]})!=149:raise ValueError("Unexpected plan population")
    def process(item):
        aid,events=item;token=digest(aid.encode());cp=f"{root}/checkpoints/{token}.json"
        existing=read_object(s3,bucket,cp,optional=True) if execute else None
        if existing:
            blob,meta=existing;saved=json.loads(blob)
            if digest(blob)!=meta.get("sha256") or saved["plan_version"]!=version or saved["asset_id"]!=aid:raise ValueError("Checkpoint mismatch")
            verified_bytes(s3,bucket,saved["output"]);return saved,True
        first=events[0]
        if any(x[k]!=first[k] for x in events for k in ("base_output","session_manifest","eodhd")):raise ValueError("Asset pin conflict")
        m=read(first["session_manifest"]);raw=indexed(verified_frame(s3,bucket,{"key":m["source_data_key"],"sha256":m["source_data_sha256"]}))
        f=indexed(verified_frame(s3,bucket,first["base_output"]))
        if not raw.asset_id.eq(aid).all() or ("asset_id" in f and not f.asset_id.eq(aid).all()):raise ValueError("Asset identity mismatch")
        src=read(first["eodhd"]);responses={k:json.loads(v["raw_json"]) for k,v in src["responses"].items()};e=pd.DataFrame(responses["eod"])
        if not e.empty:e=e.set_index("date").sort_index()
        if not e.index.is_unique:raise ValueError("Duplicate independent provider session")
        reports=[];changed=False;chain=None;chain_reason=None;segment=None;segment_reason=None
        if first["symbol"]=="SCCO":
            f,chain,chain_reason=scco_chain(f,raw,e,responses,plan["scco_issuer_chain"]);changed=chain is not None
        if first["symbol"]=="GGBR4.SA":
            x=next(x for x in events if x["date"]=="2003-05-02")
            f,segment,segment_reason=ggbr_segment(f,raw,e,x);changed=segment is not None
        for x in sorted(events,key=lambda z:z["date"]):
            day=x["date"];route=x["final_route"]
            report={"date":day,"route":route,"prior_reason":x["disposition_execution"]["reason"]}
            if route=="exact_scco_chain" and chain:
                report.update(status="issuer_chain_candidate_reconstructed",evidence=chain)
            elif route=="ggbr_segment_reconstruction" and day=="2003-05-02" and segment:
                report.update(status="historical_segment_candidate_reconstructed",evidence=segment)
            elif route=="corroborate_price_basis" and corroborate(f,raw,e,x,responses):
                report.update(status="corroborated_price_basis_candidate",source=x["additional_share_evidence"])
            elif route=="adjacent_distribution_check" and adjacent_distribution(f,e,x,responses):
                report.update(status="adjacent_distribution_price_basis_candidate")
            else:
                materialized=hold(f,day);changed|=materialized
                report.update(status="documented_boundary_hold_candidate" if materialized else "documented_hold_missing_row",reason=chain_reason or segment_reason or report["prior_reason"])
            reports.append(report)
        if changed:f=rebuild(f)
        frame=f.reset_index();_,_,bad,_=arithmetic_audit(frame)
        if bad or f.production_eligible.any():raise ValueError(f"Candidate audit failure {aid}: {sorted(bad)}")
        out=first["base_output"]
        if changed and execute:
            blob=parquet_bytes(frame);out=put_immutable(s3,bucket,f"{root}/assets/{token}/prices-{digest(blob)}.parquet",blob,content_type="application/vnd.apache.parquet",scope=OUTPUT)
        result={"asset_id":aid,"symbol":first["symbol"],"plan_version":version,"base_output":first["base_output"],"output":out,"events":reports,"arithmetic_validation_pass":True}
        if execute:write(cp,result)
        return result,False
    assets=[];resumed=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(a,reused) in enumerate(pool.map(process,sorted(groups.items())),1):
            assets.append(a);resumed+=int(reused)
            if i%10==0 or i==len(groups):print(f"[AEA94 final exceptions] {i}/{len(groups)}; resumed={resumed}",flush=True)
    events=[r for a in assets for r in a["events"]]
    if len(events)!=149:raise ValueError("Incomplete report")
    doc={"schema":"alpha_edge_aea94_final_exception_candidate_v1","plan_version":version,"assets":assets,"statistics":dict(Counter(r["status"] for r in events)),"production_eligible":False,"quarantine_released":False,"financial_validation_complete":False}
    ref=write(f"{root}/manifest.json",doc) if execute else None
    return {"statistics":doc["statistics"],"assets":len(assets),"output":ref}


def main():
    import boto3
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--bucket",default="alpha-edge-algo");p.add_argument("--region",default="eu-west-1");p.add_argument("--queue-version",required=True);p.add_argument("--run-id",required=True);p.add_argument("--workers",type=int,default=4);p.add_argument("--execute",action="store_true");a=p.parse_args()
    print(json.dumps(run(boto3.client("s3",region_name=a.region),a.bucket,a.queue_version,a.run_id,a.workers,a.execute),indent=2,allow_nan=False))


if __name__=="__main__":main()
