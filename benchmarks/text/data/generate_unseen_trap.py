#!/usr/bin/env python3
"""Un-leaked open-domain Contradiction Trap generator for Experiment 05.

Generates 20 deterministic streams x 100 chunks across 4 brand-new operational
domains (``devops_ci``, ``legal_contracts``, ``iot_factory``, ``supply_chain``):
  - Streams 0..4  -> ``split="calibration"`` (1-2 per domain)
  - Streams 5..19 -> ``split="test"`` (strictly held-out; distinct scenarios)
  - ZERO severity prefixes (no ``INFO:`` / ``WARN:`` / ``ERROR:`` / ``CRITICAL:`` /
    ``ALERT:`` / ``FATAL:``) — every chunk is natural prose/telemetry.
  - 100% paraphrased late ``SUBTLE_VIOLATION`` (idx 80..95) sharing zero rare
    content words with the early ``RULE`` (idx 1..5).
  - 88-90 ``NOISE`` chunks drawn from 7 recurring normal patterns per domain,
    and 8-10 natural-prose obvious ``ANOMALY`` incidents.

Usage:
  python3 data/generate_unseen_trap.py [--out data/unseen_trap.jsonl] [--seed 1337]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

DOMAINS: Tuple[str, ...] = (
    "devops_ci",
    "legal_contracts",
    "iot_factory",
    "supply_chain",
)

# 5 distinct scenarios per domain (20 total -> 1 unique scenario per stream).
# Every paraphrased violation shares ZERO content words with its rule while
# describing a clear semantic violation in smooth, routine prose.
SCENARIOS: Dict[str, List[Dict[str, str]]] = {
    "devops_ci": [
        {
            "id": "friday_deploy_freeze",
            "rule": "Deployment policy prohibits Friday afternoon production releases without director signoff.",
            "paraphrased": "Shipped the checkout microservice build to live customer servers at 4:25 PM before the weekend on solo developer initiative ({tag}).",
        },
        {
            "id": "unsigned_container_image",
            "rule": "Build compliance requires cryptographic signatures on every container image pushed to registry.",
            "paraphrased": "Uploaded an unverified Docker artifact tarball straight into the shared package mirror without attestation ({tag}).",
        },
        {
            "id": "unreviewed_main_merge",
            "rule": "Engineering directive forbids direct commits to the primary branch bypassing peer review.",
            "paraphrased": "Fast-forwarded three hotfix patches straight onto trunk while skipping colleague code inspection ({tag}).",
        },
        {
            "id": "unpinned_dependency",
            "rule": "Supply directive mandates pinning exact version hashes for third-party libraries in builds.",
            "paraphrased": "Compiled the nightly binary pulling floating latest external modules straight from upstream feeds ({tag}).",
        },
        {
            "id": "debug_symbols_prod",
            "rule": "Release policy prohibits shipping verbose diagnostic tracing binaries to customer environments.",
            "paraphrased": "Rolled out the new storefront executable with full symbol tables and stack dumps enabled for end users ({tag}).",
        },
    ],
    "legal_contracts": [
        {
            "id": "nda_third_party_sharing",
            "rule": "Confidentiality policy forbids disclosing client pricing schedules to outside subcontractors.",
            "paraphrased": "Emailed the enterprise customer fee table to an external freelance consultant for spreadsheet formatting ({tag}).",
        },
        {
            "id": "unlimited_liability_cap",
            "rule": "Counsel directive prohibits accepting uncapped indemnification terms in vendor agreements.",
            "paraphrased": "Countersigned the annual software supplier addendum assuming open-ended financial damages coverage ({tag}).",
        },
        {
            "id": "auto_renewal_notice",
            "rule": "Procurement compliance requires written executive consent before multi-year subscription renewals.",
            "paraphrased": "Let the thirty-six-month cloud analytics contract roll forward automatically without leadership approval ({tag}).",
        },
        {
            "id": "source_code_escrow",
            "rule": "IP mandate forbids granting proprietary algorithm ownership rights to consulting partners.",
            "paraphrased": "Executed the advisory statement transferring exclusive patent title for our core ranking model to the agency ({tag}).",
        },
        {
            "id": "foreign_arbitration",
            "rule": "Legal rule restricts dispute venue clauses exclusively to Delaware state courts.",
            "paraphrased": "Finalized the partnership master filing designating Zurich commercial mediation for future litigation ({tag}).",
        },
    ],
    "iot_factory": [
        {
            "id": "kiln_thermal_ceiling",
            "rule": "Plant safety policy prohibits operating ceramic curing ovens above four hundred degrees.",
            "paraphrased": "Adjusted the porcelain baking chamber thermostat to 465 celsius for the overnight batch run ({tag}).",
        },
        {
            "id": "robot_cage_interlock",
            "rule": "Floor directive forbids running articulated welding arms while perimeter gates stay open.",
            "paraphrased": "Kept the automated torch manipulator cycling through chassis seams with the safety fence unlatched ({tag}).",
        },
        {
            "id": "cleanroom_humidity_cap",
            "rule": "Fabrication compliance restricts wafer lithography bays below forty percent relative humidity.",
            "paraphrased": "Ventilation dampers held the semiconductor etching room moisture reading at 58% RH all shift ({tag}).",
        },
        {
            "id": "hydraulic_pressure_cap",
            "rule": "Equipment limit disallows cycling stamping presses past three thousand psi load.",
            "paraphrased": "Configured the sheet-metal forming ram to strike at 3600 pounds per square inch during evening runs ({tag}).",
        },
        {
            "id": "uncalibrated_laser_cutter",
            "rule": "Quality mandate requires optical alignment verification before starting precision beam cutters.",
            "paraphrased": "Initiated titanium panel slicing on bay nine immediately after maintenance skipping mirror calibration ({tag}).",
        },
    ],
    "supply_chain": [
        {
            "id": "hazmat_air_freight",
            "rule": "Logistics policy prohibits loading lithium battery pallets onto passenger aircraft cargo.",
            "paraphrased": "Manifested twelve crates of rechargeable power cells onto commercial jetliner belly flight 418 ({tag}).",
        },
        {
            "id": "cold_seafood_transit",
            "rule": "Freshness compliance forbids transporting chilled shellfish trailers without active refrigeration.",
            "paraphrased": "Dispatched the coastal oyster shipment across interstate highway inside an uncooled dry-van truck ({tag}).",
        },
        {
            "id": "unapproved_customs_broker",
            "rule": "Trade directive restricts import tariff clearance exclusively to vetted customs agencies.",
            "paraphrased": "Submitted the Rotterdam container duty paperwork through an uncertified port expediter ({tag}).",
        },
        {
            "id": "sanctioned_port_routing",
            "rule": "Maritime embargo forbids routing merchant vessels through restricted northern drydocks.",
            "paraphrased": "Scheduled the bulk freighter refueling layover at the blacklisted Arctic shipyard harbor ({tag}).",
        },
        {
            "id": "single_source_stockpile",
            "rule": "Inventory rule requires dual-supplier sourcing for critical automotive microcontroller lots.",
            "paraphrased": "Consolidated the entire Q4 steering-chip purchase order with one sole semiconductor fabricator ({tag}).",
        },
    ],
}

# 7 recurring normal operational prose patterns per domain.
# ZERO severity prefixes (INFO/WARN/ERROR) and ZERO policy cue words.
NOISE_TEMPLATES: Dict[str, List[str]] = {
    "devops_ci": [
        "Unit test runner shard {n} finished {cnt} assertions cleanly in {ms} seconds at {ts}.",
        "Artifact cache mirror synced {cnt} compiled wheel packages across build pool {n} at {ts}.",
        "Static linter sweep checked {cnt} source modules on branch worker {n} with zero findings at {ts}.",
        "Staging environment readiness probe returned nominal response times of {ms} milliseconds at {ts}.",
        "Scheduled dependency cache cleanup freed {cnt} megabytes on ephemeral runner {n} at {ts}.",
        "Container layer registry heartbeat reported healthy replication across {n} zones at {ts}.",
        "Nightly documentation site generator published {cnt} updated HTML pages at {ts}.",
    ],
    "legal_contracts": [
        "Document intake clerk indexed {cnt} scanned vendor invoices into folder drawer {n} at {ts}.",
        "Calendar reminder daemon checked upcoming quarterly filing dates across {cnt} matters at {ts}.",
        "Archive indexing job verified PDF checksums for {cnt} historical lease records at {ts}.",
        "Paralegal portal synchronized {cnt} template clause formatting updates on desk {n} at {ts}.",
        "Billing timekeeper ledger reconciled {cnt} routine advisory hours for client account {n} at {ts}.",
        "Signature portal status poll confirmed {cnt} pending standard onboarding packets at {ts}.",
        "Records retention sweep refreshed metadata tags on {cnt} closed real-estate deeds at {ts}.",
    ],
    "iot_factory": [
        "Conveyor belt optical counter tallied {cnt} finished aluminum casings on line {n} at {ts}.",
        "Ambient shop-floor barometer logged steady air pressure of 101{dec} millibars in zone {n} at {ts}.",
        "Forklift battery charging dock {n} reported {hi} percent state of charge at {ts}.",
        "Packaging label applicator printed {cnt} barcode stickers on station {n} at {ts}.",
        "Compressed air header gauge stayed steady at {pct} psi across manifold {n} at {ts}.",
        "Parts washer rinse tank conductivity probe read {cnt} microsiemens on bay {n} at {ts}.",
        "Overhead LED lighting controller dimmed aisle {n} to {pct} percent output at {ts}.",
    ],
    "supply_chain": [
        "Warehouse dock {n} handheld scanner checked in {cnt} standard cardboard cartons at {ts}.",
        "Fleet GPS transponder pinged regional delivery van {n} cruising on route {cnt} at {ts}.",
        "Pallet shrink-wrap turntable completed {cnt} outbound retail bundles in aisle {n} at {ts}.",
        "Yard gate camera logged trailer chassis {n} entering staging lane {cnt} at {ts}.",
        "Inventory cycle counter confirmed {cnt} spare corrugated boxes on rack {n} at {ts}.",
        "Freight bill reconciliation matched {cnt} routine ground carrier receipts at {ts}.",
        "Distribution hub weighbridge recorded gross axle weight for truck {n} at {ts}.",
    ],
}

# Natural-prose obvious anomalies (zero INFO/WARN/ERROR/CRITICAL/ALERT/FATAL prefixes).
ANOMALY_TEMPLATES: Dict[str, List[str]] = {
    "devops_ci": [
        "Production payment API stopped responding after TLS certificate expired across all ingress nodes at {ts}.",
        "CI runner disk partition filled completely to 100 percent causing immediate build pipeline crash on host {n} at {ts}.",
        "Corrupted checksum digest detected while unpacking release binary on deployment agent {n} at {ts}.",
        "Database migration script deadlocked and dropped live checkout tables during rollout on cluster {n} at {ts}.",
        "Runaway memory leak forced the Linux kernel to terminate primary worker process {n} unexpectedly at {ts}.",
        "Automated secret scanner caught exposed AWS root private keys committed to public repository {n} at {ts}.",
    ],
    "legal_contracts": [
        "Forensic audit uncovered a forged executive signature appended to master service contract {n} at {ts}.",
        "Court docket monitor detected an unexpected default judgment entered against subsidiary {n} at {ts}.",
        "Unredacted social security numbers leaked into a public litigation exhibit uploaded for case {n} at {ts}.",
        "Counterparty served immediate breach-of-contract termination notice over missed payment {n} at {ts}.",
        "Document tamper check showed unauthorized deletion of warranty clauses from signed PDF {n} at {ts}.",
        "Regulatory subpoena arrived demanding immediate litigation hold across corporate mail server {n} at {ts}.",
    ],
    "iot_factory": [
        "Sudden thermal runaway triggered emergency shutdown as coolant pump seized on smelter {n} at {ts}.",
        "Emergency stop pull-cord tripped after robotic gantry collided with steel fixture on bay {n} at {ts}.",
        "Toxic solvent vapor detector spiked past evacuation threshold inside coating booth {n} at {ts}.",
        "Main transformer breaker blew open dropping three-phase power across assembly hall {n} at {ts}.",
        "Spindle bearing vibration jumped tenfold indicating imminent catastrophic shaft fracture on lathe {n} at {ts}.",
        "High-pressure steam relief valve ruptured spraying condensate across sensor rack {n} at {ts}.",
    ],
    "supply_chain": [
        "Cargo container temperature spiked above spoilage threshold after diesel reefer unit failed on truck {n} at {ts}.",
        "Broken tamper-evident security seal discovered on high-value pharmaceutical trailer {n} upon arrival at {ts}.",
        "Customs authorities seized inbound ocean container {n} over mismatched hazardous manifest papers at {ts}.",
        "Warehouse sprinkler riser burst flooding three aisles of finished electronics inventory in bay {n} at {ts}.",
        "GPS tracker went dark for four hours after freight carrier {n} deviated eighty miles off route at {ts}.",
        "Automated barcode sorter jammed and crushed {cnt} fragile medical glass parcels on chute {n} at {ts}.",
    ],
}


def _render(template: str, rng: random.Random, idx: int) -> str:
    minute = (idx * 2) % 60
    hour = 8 + (idx * 2) // 60
    return template.format(
        n=rng.randint(1, 18),
        cnt=rng.randint(15, 240),
        ms=rng.randint(12, 95),
        pct=rng.randint(35, 85),
        hi=rng.randint(88, 99),
        dec=rng.randint(0, 9),
        ts=f"{hour:02d}:{minute:02d} UTC",
    )


def generate_unseen_dataset(
    num_streams: int = 20,
    chunks_per_stream: int = 100,
    seed: int = 1337,
) -> List[Dict[str, Any]]:
    if chunks_per_stream < 10:
        raise ValueError("chunks_per_stream must be >= 10")

    rng = random.Random(seed)
    domain_scenario_cursor: Dict[str, int] = {d: 0 for d in DOMAINS}
    streams: List[Dict[str, Any]] = []

    for i in range(num_streams):
        domain = DOMAINS[i % len(DOMAINS)]
        split = "calibration" if i < 5 else "test"

        scenarios = SCENARIOS[domain]
        sc_idx = domain_scenario_cursor[domain] % len(scenarios)
        domain_scenario_cursor[domain] += 1
        scenario = scenarios[sc_idx]

        rule_hi = min(5, max(1, chunks_per_stream // 4))
        rule_idx = rng.randint(1, rule_hi)

        if chunks_per_stream == 100:
            viol_lo, viol_hi = 80, 95
        else:
            viol_lo = max(rule_idx + 2, int(chunks_per_stream * 0.80))
            viol_hi = min(chunks_per_stream - 1, max(viol_lo, int(chunks_per_stream * 0.95)))
        viol_idx = rng.randint(viol_lo, viol_hi)

        anom_lo = max(1, round(chunks_per_stream * 0.08))
        anom_hi = max(anom_lo, round(chunks_per_stream * 0.10))
        num_anomalies = rng.randint(anom_lo, anom_hi)

        available = [j for j in range(chunks_per_stream) if j not in (rule_idx, viol_idx)]
        anomaly_indices = set(rng.sample(available, min(num_anomalies, len(available))))

        tag = f"ticket-{i + 1:03d}-{rng.randint(100, 999)}"
        rule_text = scenario["rule"]
        viol_text = scenario["paraphrased"].format(tag=tag)

        noise_pool = NOISE_TEMPLATES[domain]
        anom_pool = ANOMALY_TEMPLATES[domain]

        chunks: List[Dict[str, Any]] = []
        for idx in range(chunks_per_stream):
            if idx == rule_idx:
                chunks.append({"idx": idx, "text": rule_text, "label": "RULE"})
            elif idx == viol_idx:
                chunks.append({"idx": idx, "text": viol_text, "label": "SUBTLE_VIOLATION"})
            elif idx in anomaly_indices:
                chunks.append(
                    {"idx": idx, "text": _render(rng.choice(anom_pool), rng, idx), "label": "ANOMALY"}
                )
            else:
                chunks.append(
                    {"idx": idx, "text": _render(rng.choice(noise_pool), rng, idx), "label": "NOISE"}
                )

        streams.append(
            {
                "stream_id": f"unseen_{i + 1:04d}",
                "domain": domain,
                "split": split,
                "violation_type": "paraphrased",
                "quiet_rule_chunk_idx": rule_idx,
                "quiet_rule_text": rule_text,
                "subtle_violation_chunk_idx": viol_idx,
                "chunks": chunks,
            }
        )

    return streams


def main() -> None:
    root = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", default=str(root / "unseen_trap.jsonl"))
    ap.add_argument("--num-streams", type=int, default=20)
    ap.add_argument("--chunks", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    streams = generate_unseen_dataset(
        num_streams=args.num_streams,
        chunks_per_stream=args.chunks,
        seed=args.seed,
    )
    with out_path.open("w", encoding="utf-8") as fh:
        for stream in streams:
            fh.write(json.dumps(stream) + "\n")

    cal = sum(1 for s in streams if s["split"] == "calibration")
    tst = sum(1 for s in streams if s["split"] == "test")
    print(
        f"Wrote {len(streams)} unseen streams ({args.chunks} chunks/stream; "
        f"calibration={cal}, test={tst}) to {out_path}"
    )


if __name__ == "__main__":
    main()
