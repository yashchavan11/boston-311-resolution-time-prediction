"""Deployment checks for the managed API. No browser inputs or remote I/O."""
from __future__ import annotations

from datetime import datetime, timezone
import re

from b311.ops import source_evidence
from b311.serving.identity import data_origin

REVISION = re.compile(r"[0-9a-f]{40}")
RELEASES = {"staging-data": "staging-state", "service-data": "service-state"}
PROVIDER_FIELDS = ("RENDER", "RENDER_SERVICE_ID", "RENDER_GIT_COMMIT")
FORBIDDEN = ("B311_BUNDLE_URL", "B311_BUNDLE_DIR", "B311_BUNDLE_FOLDER", "B311_BUNDLE_SHA256",
             "B311_PUBLIC_TOKEN", "B311_STATE_TOKEN", "B311_MATCH_SALT", "B311_STORE_KEY",
             "B311_PROJECT_READ_TOKEN", "B311_PING_KEY")
REQUIRED = ("B311_STATE_READ_TOKEN", "B311_BUNDLE_KEY", "B311_ADMIN_TOKEN")


def hosted(config):
    """On the managed platform even a missing opt-in must fail closed."""
    return bool(any(k in config for k in PROVIDER_FIELDS) or "B311_REQUIRE_PRIVATE_RELEASE" in config)


def require_configuration(config):
    """Match the operator-approved commit and choose a private, read-only source."""
    try:
        revision = config["B311_APPROVED_PRODUCT_SHA"]
        roles = [config[k] for k in REQUIRED]
        ok = (
            config["B311_REQUIRE_PRIVATE_RELEASE"] == "1"
            and REVISION.fullmatch(revision) and revision == config["RENDER_GIT_COMMIT"]
            and config["B311_STATE_REPO"] == "yashchavan11/boston-311-state"
            and RELEASES[config["B311_BUNDLE_RELEASE"]] == config["B311_STATE_RELEASE"]
            and len(set(roles)) == len(roles) and all(type(value) is str and value.strip() for value in roles)
            and not any(config.get(k) for k in FORBIDDEN)
            and config.get("B311_OPEN_REQUESTS", "off") == config.get("B311_LOOKUP", "off") == "off"
            and config.get("B311_CLIENT_ADDRESS_HEADER") == "cf-connecting-ip"
            and config.get("B311_TRUSTED_PROXY_HOPS") == "1"
            and config.get("B311_FRESHNESS_HOURS", "36") == "36"
            and config.get("B311_RATE_LIMIT", "60") == "60"
        )
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        raise RuntimeError("Hosted serving requires the reviewed revision and private reader configuration")


def verify_source(bundle, *, now_utc=None):
    """Called after the signed release and policy checks, before activation."""
    try:
        if data_origin(bundle) != "city":
            return False
        proof = source_evidence.from_manifest(bundle.manifest, bundle.manifest_sha256,
                                              now_utc=now_utc or datetime.now(timezone.utc))
        return (proof.cutoff == bundle.data_cutoff and proof.manifest_sha256 == bundle.manifest_sha256
                and proof.published_utc <= proof.retrieved_utc <= proof.created_utc)
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError, RuntimeError):
        return False


def active(predictor, confirmed, refresher, rolled_back):
    """Only a positively verified current pointer authorizes a hosted answer.

    A signed fallback may load for inspection but cannot establish which
    restrictions a missing newer model would impose.
    """
    if predictor is None or refresher is None or rolled_back is not None or not confirmed:
        return False
    status = refresher.last_result
    return (predictor.bundle.manifest_sha256 == confirmed and status.get("on_fallback", True) is None
            and status.get("last_error", True) is None)
