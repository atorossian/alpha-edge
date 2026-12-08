import sys

from alpha_edge.market import ingest_bronze_multisource as job


def test_multisource_preflights_every_provider_before_executing(monkeypatch):
    calls = []

    def yahoo(s3, bucket, **kwargs):
        assert kwargs["detect_revisions"]
        calls.append(("yahoo", kwargs["execute"], kwargs["workers"]))
        return {"failed": 0}

    def provider(s3, bucket, **kwargs):
        assert kwargs["start"] == "2026-11-07"
        assert kwargs["fingerprint"] == ("assets" if kwargs["provider"] == "eodhd" else "references")
        calls.append((kwargs["provider"], kwargs["execute"], kwargs["workers"]))
        return {"failed": 0}

    monkeypatch.setattr(job.boto3, "client", lambda *args, **kwargs: object())
    monkeypatch.setattr(job.yahoo_job, "ingest", yahoo)
    monkeypatch.setattr(job.provider_job, "ingest", provider)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bronze",
            "--run-id",
            "test-run",
            "--source-fingerprint",
            "assets",
            "--reference-registry-version",
            "references",
            "--eodhd-mapping-version",
            "mapping",
            "--yahoo-parent-run-id",
            "yahoo-parent",
            "--watermark-registry-sha256",
            "calendars",
            "--start",
            "2026-11-07",
            "--end",
            "2026-12-08",
            "--execute",
        ],
    )
    job.main()
    providers = ("yahoo", "eodhd", "fred", "ecb", "bcb", "banxico")
    assert calls == [(name, execute, 4) for execute in (False, True) for name in providers]
