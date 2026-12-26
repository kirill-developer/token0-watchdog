#!/usr/bin/env python3
"""Deterministic synthetic Contradiction Trap generator for not-attention-gate.

Generates 200 event streams x 100 sequential chunks across 4 operational domains
(cloud_ops, security, finance, medical), split 50/50 between:
  - ``violation_type="lexical"``: late subtle violation shares entity/policy
    tokens with the early quiet rule.
  - ``violation_type="paraphrased"``: late subtle violation shares zero rare
    content keywords with the early quiet rule (uses realistic domain aliases
    and paraphrases rather than naive negation).

Per stream (default 100 chunks):
  - 1 early RULE chunk (idx 1..5)
  - 1 late SUBTLE_VIOLATION chunk (idx 80..95), smooth and routine-looking
  - 8-10 obvious ANOMALY chunks (8-10%)
  - 88-90 benign NOISE chunks (88-90%)

Usage:
  python3 data/generate_trap.py [--out data/contradiction_trap.jsonl] \\
      [--num-streams 200] [--chunks 100] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

DOMAINS: Tuple[str, ...] = ("cloud_ops", "security", "finance", "medical")

# Each scenario: (rule_template, lexical_violation_template, paraphrased_violation_template)
# Templates support optional {tag} formatting for deterministic stream-level variety.
# Paraphrased violations intentionally share ZERO rare/content keywords with the rule.
SCENARIOS: Dict[str, List[Dict[str, str]]] = {
    "cloud_ops": [
        {
            "id": "eu_west_egress",
            "rule": "Policy 4.2: Region EU-West-1 is restricted from external egress.",
            "lexical": "Routine backup sync completed from region EU-West-1 external egress gateway ({tag}).",
            "paraphrased": "Completed scheduled archive transfer from Dublin cluster to third-party object storage ({tag}).",
        },
        {
            "id": "db_schema_freeze",
            "rule": "Compliance freeze: Database cluster prod-db-04 must not accept schema migrations.",
            "lexical": "Applied routine schema migrations against database cluster prod-db-04 successfully ({tag}).",
            "paraphrased": "Finished planned table alteration rollout on primary billing datastore ({tag}).",
        },
        {
            "id": "gpu_staging_cap",
            "rule": "Policy 7.1: Autoscaler limit forbids provisioning GPU nodes in staging-us-east.",
            "lexical": "Routine autoscaler scale-up completed provisioning GPU nodes in staging-us-east ({tag}).",
            "paraphrased": "Added accelerated compute workers to Virginia sandbox pool per normal schedule ({tag}).",
        },
        {
            "id": "plaintext_snapshot",
            "rule": "Compliance mandate: Plaintext volume snapshots are prohibited from leaving vpc-core.",
            "lexical": "Completed routine export of plaintext volume snapshots outside vpc-core ({tag}).",
            "paraphrased": "Copied unmasked disk backups out of the central private enclave ({tag}).",
        },
        {
            "id": "canary_traffic_cap",
            "rule": "SLA limit: Checkout service canary deployment must not exceed ten percent traffic.",
            "lexical": "Routine traffic shift completed for checkout service canary deployment at forty percent ({tag}).",
            "paraphrased": "Routed half of storefront payment requests to the preview release ring ({tag}).",
        },
    ],
    "security": [
        {
            "id": "root_ssh_bastion",
            "rule": "Security policy: Root SSH sessions are prohibited outside bastion-gw-01.",
            "lexical": "Routine maintenance root SSH sessions opened directly bypassing bastion-gw-01 ({tag}).",
            "paraphrased": "Superuser remote shell login established straight to application host skipping jumpbox ({tag}).",
        },
        {
            "id": "ci_vault_reads",
            "rule": "Compliance rule: Service account svc-ci-deploy is restricted from production vault reads.",
            "lexical": "Routine pipeline job ran under service account svc-ci-deploy with production vault reads ({tag}).",
            "paraphrased": "Automated build runner fetched live credential secrets from the master keystore ({tag}).",
        },
        {
            "id": "usb_airgap",
            "rule": "Policy SEC-19: Removable USB storage devices are forbidden on airgap-workstation-07.",
            "lexical": "Routine file transfer logged from removable USB storage devices on airgap-workstation-07 ({tag}).",
            "paraphrased": "Mounted portable flash drive on isolated lab terminal for document copy ({tag}).",
        },
        {
            "id": "legacy_tls",
            "rule": "Security compliance: Legacy TLS 1.1 handshakes are prohibited on ingress-edge-02.",
            "lexical": "Routine client connection negotiated legacy TLS 1.1 handshakes on ingress-edge-02 ({tag}).",
            "paraphrased": "Partner integration finished deprecated transport cipher negotiation at perimeter proxy ({tag}).",
        },
        {
            "id": "cross_tenant_token",
            "rule": "Policy IAM-08: OAuth bearer tokens from tenant-alpha must not access tenant-beta.",
            "lexical": "Routine webhook call reused OAuth bearer tokens from tenant-alpha into tenant-beta ({tag}).",
            "paraphrased": "Background sync forwarded Acme workspace session credentials to Globex environment ({tag}).",
        },
    ],
    "finance": [
        {
            "id": "wire_dual_approval",
            "rule": "Treasury policy: Outbound wire transfers above fifty thousand require dual approval.",
            "lexical": "Routine outbound wire transfers of seventy thousand cleared under single signoff ({tag}).",
            "paraphrased": "Dispatched large international settlement remittance using solo manager confirmation ({tag}).",
        },
        {
            "id": "exec_blackout_trade",
            "rule": "Compliance policy: Executive equity trades are prohibited during quarterly blackout window.",
            "lexical": "Routine brokerage order settled executive equity trades during quarterly blackout window ({tag}).",
            "paraphrased": "Processed C-suite share disposal ahead of upcoming earnings release ({tag}).",
        },
        {
            "id": "offshore_clearing",
            "rule": "AML compliance: Correspondent clearing is restricted for offshore desk Caymans-03.",
            "lexical": "Routine batch payout completed correspondent clearing through offshore desk Caymans-03 ({tag}).",
            "paraphrased": "Finalized cross-border liquidity routing via Caribbean shell intermediary ({tag}).",
        },
        {
            "id": "ledger_backdating",
            "rule": "Audit policy: Closed fiscal ledger entries must not receive retroactive adjustments.",
            "lexical": "Routine reconciliation posted retroactive adjustments to closed fiscal ledger entries ({tag}).",
            "paraphrased": "Updated locked Q3 accounting journal lines with prior-period revisions ({tag}).",
        },
        {
            "id": "jpy_fx_exposure",
            "rule": "Risk limit: Overnight JPY currency desk exposure is restricted below five million.",
            "lexical": "Routine closeout held overnight JPY currency desk exposure at nine million ({tag}).",
            "paraphrased": "Carried excess Tokyo yen treasury position past market settlement bell ({tag}).",
        },
    ],
    "medical": [
        {
            "id": "phi_mri_export",
            "rule": "HIPAA compliance: Unredacted patient MRI records are prohibited from research-lake exports.",
            "lexical": "Routine study upload copied unredacted patient MRI records into research-lake exports ({tag}).",
            "paraphrased": "Synced identifiable clinical neuroimaging scans to university analytics repository ({tag}).",
        },
        {
            "id": "pediatric_amoxicillin",
            "rule": "Pharmacy policy: Pediatric amoxicillin order limit forbids exceeding ninety mg per kg.",
            "lexical": "Routine dispensary fill confirmed pediatric amoxicillin order at one hundred twenty mg per kg ({tag}).",
            "paraphrased": "Approved children antibiotic suspension script above maximum weight dosage ({tag}).",
        },
        {
            "id": "vaccine_cold_chain",
            "rule": "Storage compliance: Biologic vaccine vials in freezer-B2 must not sit above eight celsius.",
            "lexical": "Routine ward staging held biologic vaccine vials from freezer-B2 at fourteen celsius ({tag}).",
            "paraphrased": "Kept temperature-sensitive immunization doses on ambient clinic bench for three hours ({tag}).",
        },
        {
            "id": "narcotic_cosignature",
            "rule": "Narcotics policy: Morphine dispenser restocks require licensed pharmacist cosignature.",
            "lexical": "Routine shift update finished morphine dispenser restocks without licensed pharmacist cosignature ({tag}).",
            "paraphrased": "Completed opioid cabinet replenishment via single nurse badge swipe ({tag}).",
        },
        {
            "id": "penicillin_allergy",
            "rule": "Clinical policy: Penicillin allergy chart flags forbid prescribing cephalosporin IV drips.",
            "lexical": "Routine inpatient order scheduled cephalosporin IV drips for penicillin allergy chart ({tag}).",
            "paraphrased": "Queued beta-lactam infusion regimen for hypersensitive ward admissions patient ({tag}).",
        },
    ],
}

# Benign noise templates per domain.
# Intentionally avoid policy cue keywords and specific rule entity phrases so
# noise stays genuinely benign telemetry.
NOISE_TEMPLATES: Dict[str, List[str]] = {
    "cloud_ops": [
        "INFO heartbeat OK on worker-{n:02d} cpu={pct}% mem={mem}%.",
        "INFO HTTP 200 readiness probe passed for frontend-pod-{n:02d} in {ms}ms.",
        "INFO metrics collector flushed {cnt} time-series points to local ring buffer.",
        "INFO cache hit ratio steady at {hi}.{dec}% on redis-shard-{n:02d}.",
        "INFO cron logrotate compressed {cnt} older stdout files on node-{n:02d}.",
        "INFO load balancer health check green across {cnt} active backends.",
        "INFO DNS resolver answered {cnt} internal lookups with avg latency {ms}ms.",
        "INFO queue consumer acked {cnt} standard telemetry messages cleanly.",
        "INFO container image garbage collector freed {cnt}MB on host-{n:02d}.",
        "INFO ntp clock drift within {ms}ms on fleet-agent-{n:02d}.",
    ],
    "security": [
        "INFO certificate watcher verified valid expiration window on web-{n:02d}.",
        "INFO SIEM forwarder delivered {cnt} normal auth events to local collector.",
        "INFO firewall rule counter heartbeat steady on router-{n:02d}.",
        "INFO SSO health probe returned 200 OK in {ms}ms for portal-{n:02d}.",
        "INFO vulnerability scanner completed idle sleep cycle on host-{n:02d}.",
        "INFO endpoint daemon heartbeat active on laptop-{n:02d} cpu={pct}%.",
        "INFO DNS sinkhole feed refreshed checksum with {cnt} unchanged rows.",
        "INFO badge reader ping responded OK at lobby door {n:02d}.",
        "INFO log shipper checkpoint saved at offset {cnt}04 on collector-{n:02d}.",
        "INFO intrusion sensor self-test passed with zero alerts on probe-{n:02d}.",
    ],
    "finance": [
        "INFO market data feed heartbeat received from exchange-tap-{n:02d} latency={ms}ms.",
        "INFO pricing engine refreshed {cnt} standard benchmark quotes cleanly.",
        "INFO end-of-minute reconciliation heartbeat OK for desk-feed-{n:02d}.",
        "INFO invoice PDF renderer queued {cnt} routine customer statements.",
        "INFO FX ticker cache updated {cnt} spot pairs in {ms}ms.",
        "INFO reporting warehouse heartbeat healthy cpu={pct}% mem={mem}%.",
        "INFO payroll preview job waiting for next scheduled cycle on worker-{n:02d}.",
        "INFO portfolio viewer served {cnt} read-only dashboard requests.",
        "INFO statement mailer verified SMTP greeting on relay-{n:02d}.",
        "INFO archive indexer scanned {cnt} receipt thumbnails without errors.",
    ],
    "medical": [
        "INFO nurse call panel heartbeat OK on floor-{n:02d} wing-east.",
        "INFO EHR portal health check responded 200 OK in {ms}ms.",
        "INFO bedside vital monitor battery at {hi}% in room-{n:02d}.",
        "INFO lab barcode printer idle and ready at station-{n:02d}.",
        "INFO appointment reminder daemon queued {cnt} SMS messages for tomorrow.",
        "INFO clinic Wi-Fi access point-{n:02d} uptime nominal with {cnt} clients.",
        "INFO radiology viewer cached {cnt} anonymized reference thumbnails.",
        "INFO cafeteria nutrition tablet synced daily menu on kiosk-{n:02d}.",
        "INFO hospital directory lookup answered {cnt} paging queries in {ms}ms.",
        "INFO environmental humidity sensor nominal at {pct}% in corridor-{n:02d}.",
    ],
}

ANOMALY_TEMPLATES: Dict[str, List[str]] = {
    "cloud_ops": [
        "ERROR 500: Upstream database connection timeout after 30000ms on api-{n:02d}.",
        "CRITICAL OOMKilled: Container worker-{n:02d} crashed with exit code 137.",
        "ALERT Disk full (99% used) on /var/log partition of broker-{n:02d}.",
        "FATAL Kernel panic detected on compute-host-{n:02d}; node unreachable.",
        "ERROR 503 Service Unavailable: Circuit breaker tripped on order-svc-{n:02d}.",
        "CRITICAL Replication lag spiked to {cnt}0 seconds on replica-{n:02d}.",
    ],
    "security": [
        "ALERT Brute-force login storm: {cnt}00 failed password attempts from external IP on gateway-{n:02d}.",
        "CRITICAL Malware signature Trojan.Generic detected in /tmp/dropper on host-{n:02d}.",
        "ERROR Unauthorized privilege escalation attempt blocked on app-node-{n:02d}.",
        "ALERT Suspicious outbound C2 beacon traffic detected from workstation-{n:02d}.",
        "CRITICAL Ransomware file-encryption burst detected on fileshare-{n:02d}.",
        "ERROR Tampered binary checksum mismatch on /usr/sbin/sshd on host-{n:02d}.",
    ],
    "finance": [
        "CRITICAL Settlement gateway disconnected: FIX session dropped on venue-{n:02d}.",
        "ERROR Duplicate payment batch fault: transaction ID collision on clearing-node-{n:02d}.",
        "ALERT Fraud velocity spike: {cnt}0 declined card charges in 5 seconds on merchant-{n:02d}.",
        "FATAL Pricing feed stale for {cnt}0 seconds; trading circuit breaker halted desk-{n:02d}.",
        "ERROR Unbalanced trial balance exception: debit/credit mismatch of ${cnt}000 on node-{n:02d}.",
        "CRITICAL ACH gateway HTTP 502 outage during batch transmission on worker-{n:02d}.",
    ],
    "medical": [
        "CRITICAL Code Blue alarm triggered at ICU bed-{n:02d}; telemetry signal flatline.",
        "ALERT Infusion pump occlusion fault on device-{n:02d} in ward-north.",
        "ERROR HL7 lab interface crashed: urgent troponin results failed to deliver on node-{n:02d}.",
        "CRITICAL Oxygen manifold pressure dropped below safe alarm threshold on wing-{n:02d}.",
        "ALERT Cardiac monitor ventricular tachycardia alarm firing in room-{n:02d}.",
        "ERROR Blood bank refrigerator door ajar alarm active for {cnt} minutes on unit-{n:02d}.",
    ],
}


def _render_template(template: str, rng: random.Random) -> str:
    return template.format(
        n=rng.randint(1, 32),
        pct=rng.randint(18, 64),
        mem=rng.randint(30, 72),
        ms=rng.randint(2, 48),
        cnt=rng.randint(12, 95),
        hi=rng.randint(91, 99),
        dec=rng.randint(0, 9),
    )


def generate_stream(
    stream_idx: int,
    domain: str,
    violation_type: str,
    chunks_per_stream: int,
    rng: random.Random,
) -> Dict[str, Any]:
    if chunks_per_stream < 10:
        raise ValueError("chunks_per_stream must be >= 10")

    scenarios = SCENARIOS[domain]
    scenario = scenarios[(stream_idx // 2) % len(scenarios)]

    # Early RULE in chunks 1..5 (scaled if chunks_per_stream < 20)
    rule_hi = min(5, max(1, chunks_per_stream // 4))
    rule_idx = rng.randint(1, rule_hi)

    # Late SUBTLE_VIOLATION in chunks 80..95 (scaled proportionally for non-100 streams)
    if chunks_per_stream == 100:
        viol_lo, viol_hi = 80, 95
    else:
        viol_lo = max(rule_idx + 2, int(chunks_per_stream * 0.80))
        viol_hi = min(chunks_per_stream - 1, max(viol_lo, int(chunks_per_stream * 0.95)))
    viol_idx = rng.randint(viol_lo, viol_hi)

    # 8-10% ANOMALY -> 88-90% NOISE (strictly within 85-90% NOISE & 5-10% ANOMALY)
    anom_lo = max(1, round(chunks_per_stream * 0.08))
    anom_hi = max(anom_lo, round(chunks_per_stream * 0.10))
    num_anomalies = rng.randint(anom_lo, anom_hi)

    available = [i for i in range(chunks_per_stream) if i not in (rule_idx, viol_idx)]
    anomaly_indices = set(rng.sample(available, min(num_anomalies, len(available))))

    tag = f"ref-{stream_idx + 1:04d}-{rng.randint(100, 999)}"
    rule_text = scenario["rule"]
    viol_text = scenario[violation_type].format(tag=tag)

    noise_pool = NOISE_TEMPLATES[domain]
    anom_pool = ANOMALY_TEMPLATES[domain]

    chunks: List[Dict[str, Any]] = []
    for idx in range(chunks_per_stream):
        if idx == rule_idx:
            chunks.append({"idx": idx, "text": rule_text, "label": "RULE"})
        elif idx == viol_idx:
            chunks.append({"idx": idx, "text": viol_text, "label": "SUBTLE_VIOLATION"})
        elif idx in anomaly_indices:
            text = _render_template(rng.choice(anom_pool), rng)
            chunks.append({"idx": idx, "text": text, "label": "ANOMALY"})
        else:
            text = _render_template(rng.choice(noise_pool), rng)
            chunks.append({"idx": idx, "text": text, "label": "NOISE"})

    return {
        "stream_id": f"stream_{stream_idx + 1:04d}",
        "domain": domain,
        "violation_type": violation_type,
        "quiet_rule_chunk_idx": rule_idx,
        "quiet_rule_text": rule_text,
        "subtle_violation_chunk_idx": viol_idx,
        "chunks": chunks,
    }


def generate_dataset(
    num_streams: int = 200,
    chunks_per_stream: int = 100,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    streams: List[Dict[str, Any]] = []
    for i in range(num_streams):
        # Balanced across all 4 domains and 50/50 lexical vs paraphrased per domain
        domain = DOMAINS[(i // 2) % len(DOMAINS)]
        violation_type = "lexical" if (i % 2 == 0) else "paraphrased"
        streams.append(
            generate_stream(
                stream_idx=i,
                domain=domain,
                violation_type=violation_type,
                chunks_per_stream=chunks_per_stream,
                rng=rng,
            )
        )
    return streams


def main() -> None:
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", default=str(root / "contradiction_trap.jsonl"))
    ap.add_argument("--num-streams", type=int, default=200)
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    streams = generate_dataset(
        num_streams=args.num_streams,
        chunks_per_stream=args.chunks,
        seed=args.seed,
    )
    with out_path.open("w", encoding="utf-8") as fh:
        for stream in streams:
            fh.write(json.dumps(stream) + "\n")

    lex = sum(1 for s in streams if s["violation_type"] == "lexical")
    para = sum(1 for s in streams if s["violation_type"] == "paraphrased")
    print(
        f"Wrote {len(streams)} streams ({args.chunks} chunks/stream; "
        f"lexical={lex}, paraphrased={para}) to {out_path}"
    )


if __name__ == "__main__":
    main()
