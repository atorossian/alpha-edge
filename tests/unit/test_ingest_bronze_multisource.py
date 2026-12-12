import sys

import pytest

from alpha_edge.market import ingest_bronze_multisource as job


@pytest.mark.parametrize("use_active", [False, True])
def test_multisource_preflights_every_provider_before_executing(monkeypatch, use_active):
    calls = []

    def yahoo(s3, bucket, **kwargs):
        assert kwargs["detect_revisions"]
        assert kwargs["fingerprint"] == "assets"
        assert kwargs["watermark_registry_sha256"] == "calendars"
        calls.append(("yahoo", kwargs["execute"], kwargs["workers"]))
        return {"failed": 0, "state": "complete" if kwargs["execute"] else "dry_run"}

    def provider(s3, bucket, **kwargs):
        assert kwargs["start"] == "2026-11-07"
        assert kwargs["fingerprint"] == ("assets" if kwargs["provider"] == "eodhd" else "references")
        calls.append((kwargs["provider"], kwargs["execute"], kwargs["workers"]))
        return {"failed": 0, "state": "complete" if kwargs["execute"] else "dry_run"}

    monkeypatch.setattr(job.boto3, "client", lambda *args, **kwargs: object())
    monkeypatch.setattr(
        job,
        "load_active",
        lambda *_: (
            {"source_fingerprint": "assets"},
            {"source_fingerprint": "assets", "registry_sha256": "calendars"},
        ),
    )
    monkeypatch.setattr(job.yahoo_job, "ingest", yahoo)
    monkeypatch.setattr(job.provider_job, "ingest", provider)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bronze",
            "--run-id",
            "test-run",
            *(
                ["--active-universe", "--providers", "yahoo", "ecb"]
                if use_active
                else ["--source-fingerprint", "assets", "--watermark-registry-sha256", "calendars"]
            ),
            "--reference-registry-version",
            "references",
            "--eodhd-mapping-version",
            "mapping",
            "--yahoo-parent-run-id",
            "yahoo-parent",
            "--start",
            "2026-11-07",
            "--end",
            "2026-12-08",
            "--execute",
        ],
    )
    job.main()
    providers = ("yahoo", "ecb") if use_active else ("yahoo", "eodhd", "fred", "ecb", "bcb", "banxico")
    assert calls == [(name, execute, 4) for execute in (False, True) for name in providers]


def test_asset_failures_and_provider_errors_leave_other_sources_running():
    calls = []

    def run(provider, execute):
        calls.append((provider, execute))
        if provider == "eodhd" and not execute:
            raise RuntimeError("sensitive provider error")
        if provider == "fred" and execute:
            raise OSError("sensitive transport error")
        return {"state": "dry_run" if not execute else "complete", "failed": int(provider == "yahoo")}

    result = job._run_sources(("yahoo", "eodhd", "fred", "ecb"), run, execute=True)
    assert calls == [
        ("yahoo", False),
        ("eodhd", False),
        ("fred", False),
        ("ecb", False),
        ("yahoo", True),
        ("fred", True),
        ("ecb", True),
    ]
    assert result["eodhd"] == {"state": "provider_error", "phase": "preflight", "error_type": "RuntimeError"}
    assert result["fred"] == {"state": "provider_error", "phase": "execute", "error_type": "OSError"}
    assert result["yahoo"]["failed"] == 1
    assert result["ecb"]["state"] == "complete"
