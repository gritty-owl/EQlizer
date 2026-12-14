"""End-to-End Tests for Dynamic Multi-Phase Scenarios & Offline Animated Web Cockpit."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from demo.dynamic_scenarios import (
    DYNAMIC_SCENARIOS,
    get_scenario,
    synthesize_dynamic_scenario_audio,
)
from demo.web_server import create_server
from outbox_relay import OutboxRelayWorker, RelayResult
from runtime.audio_dsp import SR_8K
from runtime.audit_store import DPDPAuditStore
from runtime.dispatcher import ActionDispatcher
from runtime.loader import load_runtime_gate_config
from runtime.policy_engine import SafetyGate
from runtime.schemas import GateContext, STATE_NAMES, WindowObservation


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url=url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def test_dynamic_cached_traces_all_five_scenarios_and_audio_stitcher(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    dyn_p = root / "demo" / "dynamic_cached_traces.json"
    assert dyn_p.exists(), "Run python -m demo.dynamic_scenarios --export-cached"
    bundle = json.loads(dyn_p.read_text(encoding="utf-8"))
    assert len(bundle) == 5

    gate_cfg = load_runtime_gate_config(
        root / "models",
        fallback_sweep_json=root / "eval" / "operating_point_sweep.json",
    )

    store = DPDPAuditStore(tmp_path / "dyn.db")
    disp = ActionDispatcher(store)

    def _run_trace(sid: str, call_id: str, token: str, dpd: int):
        g = SafetyGate(cfg=gate_cfg)
        ctx = GateContext(call_id=call_id, borrower_token=token, dpd_bucket=dpd)
        decs = []
        for r in bundle[sid]["trace"]:
            probs = tuple(float(r[s]) for s in STATE_NAMES)
            obs = WindowObservation(
                t_sec=float(r["t_sec"]),
                voiced_ratio=float(r["voiced_ratio"]),
                pause_ratio=float(r["pause_ratio"]),
                snr_db=float(r["snr_db"]),
                arousal=float(r["arousal"]),
                valence=float(r["valence"]),
                probs=probs,
                distress_prob=float(r["distress_prob"]),
            )
            dec = g.decide(obs, ctx)
            store.log_decision(ctx, dec, legal_hold=dec.account_locked_sqlite)
            decs.append((int(r["phase_idx"]), dec))
        return ctx, decs

    # 1. Same words calm -> sudden breakdown -> SOFT_BOT_SUPPRESSION -> CONFIRMED_HARD_COOLOFF
    ctx1, decs1 = _run_trace("same_words_sudden_breakdown", "DYN-1", "BOR-D1", 45)
    assert all(not d.latched_in_call for p, d in decs1 if p in (1, 2))
    assert decs1[-1][1].reason_codes == ("R-DISTRESS",)
    assert store.get_active_lock("BOR-D1")["lock_mode"] == "SOFT_BOT_SUPPRESSION"  # type: ignore[index]
    ev1 = disp.confirm_crm_action(ctx1, decs1[-1][1], agent_id="AGT-1")
    assert ev1["crm_stage_code"] == "STAGE_COOLING_OFF_AND_HARDSHIP_TICKET"
    assert store.get_active_lock("BOR-D1")["lock_mode"] == "CONFIRMED_HARD_COOLOFF"  # type: ignore[index]

    # 2. Calm -> Angry -> R-DEESCALATION-FAILED (zero false distress locks!)
    _, decs2 = _run_trace("calm_to_angry_deescalation", "DYN-2", "BOR-D2", 45)
    assert any(d.reason_codes == ("R-ELEVATED",) for _, d in decs2)
    assert decs2[-1][1].reason_codes == ("R-DEESCALATION-FAILED",)
    assert decs2[-1][1].account_locked_sqlite is False
    assert store.is_account_locked("BOR-D2") is False

    # 3. Angry -> Supervisor Latch (Confirm #1) -> Distress Promotion (Confirm #2 supersedes #1)
    g3 = SafetyGate(cfg=gate_cfg)
    ctx3 = GateContext(call_id="DYN-3", borrower_token="BOR-D3", dpd_bucket=85)
    ev3_1 = None
    last_d3 = None
    for r in bundle["angry_to_distress_promotion"]["trace"]:
        probs = tuple(float(r[s]) for s in STATE_NAMES)
        obs = WindowObservation(
            float(r["t_sec"]),
            float(r["voiced_ratio"]),
            float(r["pause_ratio"]),
            float(r["snr_db"]),
            float(r["arousal"]),
            float(r["valence"]),
            probs,
            distress_prob=float(r["distress_prob"]),
        )
        d3 = g3.decide(obs, ctx3)
        store.log_decision(ctx3, d3, legal_hold=d3.account_locked_sqlite)
        if int(r["phase_idx"]) == 2 and d3.reason_codes == ("R-DEESCALATION-FAILED",) and ev3_1 is None:
            ev3_1 = disp.confirm_crm_action(ctx3, d3, agent_id="AGT-3")
        last_d3 = d3
    assert ev3_1 is not None and last_d3 is not None
    assert last_d3.reason_codes == ("R-DISTRESS", "R-DEESCALATION-FAILED")
    assert last_d3.crm_spec is not None and last_d3.crm_spec.code == "STAGE_PRIORITY_HARDSHIP_CALLBACK"
    ev3_2 = disp.confirm_crm_action(ctx3, last_d3, agent_id="AGT-3")
    assert ev3_2["supersedes_event_id"] == ev3_1["id"]

    sent_hdrs: list[dict[str, str]] = []

    class _MockTr:
        def send(self, event: dict, headers: dict[str, str]) -> RelayResult:
            sent_hdrs.append(headers)
            return RelayResult(ok=True, external_crm_ref=f"EXT-{event['id']}")

    relay_stats = OutboxRelayWorker(store, _MockTr()).poll_once()
    assert relay_stats["delivered"] == 3
    assert any(h.get("X-Supersedes-Event-Id") == str(ev3_1["id"]) for h in sent_hdrs)

    # 4. Contradiction Trap: Phase 1 calm stays R-NORMAL, Phase 3 trembling latches R-DISTRESS
    _, decs4 = _run_trace("contradiction_trap_bilingual", "DYN-4", "BOR-D4", 45)
    assert all(d.reason_codes == ("R-NORMAL",) for p, d in decs4 if p == 1)
    assert decs4[-1][1].reason_codes == ("R-DISTRESS",)

    # 5. Noisy 2G -> R-PERSISTENT-UNCERTAINTY -> clear distress promotion at DPD=90
    g5 = SafetyGate(cfg=gate_cfg)
    ctx5 = GateContext(call_id="DYN-5", borrower_token="BOR-D5", dpd_bucket=90)
    ev5_1 = None
    last_d5 = None
    for r in bundle["noisy_2g_to_distress_promotion"]["trace"]:
        probs = tuple(float(r[s]) for s in STATE_NAMES)
        obs = WindowObservation(
            float(r["t_sec"]),
            float(r["voiced_ratio"]),
            float(r["pause_ratio"]),
            float(r["snr_db"]),
            float(r["arousal"]),
            float(r["valence"]),
            probs,
            distress_prob=float(r["distress_prob"]),
        )
        d5 = g5.decide(obs, ctx5)
        store.log_decision(ctx5, d5, legal_hold=d5.account_locked_sqlite)
        if int(r["phase_idx"]) == 1 and d5.reason_codes == ("R-PERSISTENT-UNCERTAINTY",) and ev5_1 is None:
            assert d5.account_locked_sqlite is False
            ev5_1 = disp.confirm_crm_action(ctx5, d5, agent_id="AGT-5")
        last_d5 = d5
    assert ev5_1 is not None and last_d5 is not None
    assert last_d5.reason_codes == ("R-DISTRESS", "R-PERSISTENT-UNCERTAINTY")
    assert last_d5.crm_spec is not None and last_d5.crm_spec.code == "STAGE_SAME_DAY_HARDSHIP_SPECIALIST_REVIEW"
    ev5_2 = disp.confirm_crm_action(ctx5, last_d5, agent_id="AGT-5")
    assert ev5_2["supersedes_event_id"] == ev5_1["id"]

    store.close()

    # Audio stitcher yields finite 8 kHz PCM for all 5 scenarios without requiring local_audio/
    for sc in DYNAMIC_SCENARIOS:
        pcm, prov, _ = synthesize_dynamic_scenario_audio(sc, root, codec_mode="G.711 A-law 8 kHz")
        assert len(pcm) == sc.total_sec * SR_8K
        assert pcm.dtype == np.float32
        assert bool(np.all(np.isfinite(pcm)))
        assert isinstance(prov, str) and len(prov) > 0


def test_dynamic_web_server_http_end_to_end_and_zero_cdn(tmp_path: Path) -> None:
    db_path = tmp_path / "web_e2e.db"
    srv, app = create_server(host="127.0.0.1", port=0, db_path=db_path, cached_only=True)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. Static zero-CDN checks
        for sub in ("/", "/static/styles.css", "/static/app.js"):
            with urllib.request.urlopen(f"{base}{sub}", timeout=5.0) as resp:
                assert resp.status == 200
                text = resp.read().decode("utf-8")
                assert "http://" not in text and "https://" not in text

        # 2. Bootstrap & WAV audio endpoint
        st_b, boot = _http_json(f"{base}/api/bootstrap")
        assert st_b == 200 and len(boot["scenarios"]) == 5
        with urllib.request.urlopen(f"{base}/api/scenarios/same_words_sudden_breakdown/audio", timeout=5.0) as aresp:
            assert aresp.status == 200
            wav_bytes = aresp.read()
            assert wav_bytes[:4] == b"RIFF"

        # 3. Scenario 3 Phase-by-Phase HTTP Flow: Confirm #1 -> Promote -> Confirm #2 -> Outbox -> Consent Flush -> Erase
        st_s, s_res = _http_json(
            f"{base}/api/sessions/start",
            method="POST",
            body={
                "scenario_id": "angry_to_distress_promotion",
                "borrower_token": "WEB_BOR_3",
                "dpd_bucket": 85,
                "force_cached": True,
            },
        )
        assert st_s == 200
        sid = s_res["session_id"]

        # Phase 1 -> R-NORMAL
        _, p1 = _http_json(f"{base}/api/sessions/{sid}/step", method="POST", body={"until_phase_end": True})
        assert p1["latest"]["decision"]["reason_codes"] == ["R-NORMAL"]
        assert p1["next_phase"]["phase_idx"] == 2

        # Phase 2 -> R-DEESCALATION-FAILED -> Confirm Event #1
        _, p2 = _http_json(f"{base}/api/sessions/{sid}/step", method="POST", body={"until_phase_end": True})
        assert p2["latest"]["decision"]["reason_codes"] == ["R-DEESCALATION-FAILED"]
        st_c1, c1 = _http_json(f"{base}/api/sessions/{sid}/confirm", method="POST", body={"agent_id": "AGT-W1"})
        assert st_c1 == 200 and c1["event"]["crm_stage_code"] == "STAGE_SUPERVISOR_WARM_TRANSFER"

        # Phase 3 -> Live 2-Axis Promotion to R-DISTRESS -> Confirm Event #2 (supersedes=#1)
        _, p3 = _http_json(f"{base}/api/sessions/{sid}/step", method="POST", body={"until_phase_end": True})
        assert p3["done"] is True
        assert p3["latest"]["decision"]["reason_codes"] == ["R-DISTRESS", "R-DEESCALATION-FAILED"]
        assert p3["active_lock"]["lock_mode"] == "SOFT_BOT_SUPPRESSION"

        # Drift guard HTTP 400
        st_drift, err_drift = _http_json(
            f"{base}/api/sessions/{sid}/confirm",
            method="POST",
            body={"agent_id": "AGT-W1", "override_dpd": 105},
        )
        assert st_drift == 400 and "Context drift detected" in err_drift["error"]

        st_c2, c2 = _http_json(f"{base}/api/sessions/{sid}/confirm", method="POST", body={"agent_id": "AGT-W1"})
        assert st_c2 == 200
        assert c2["event"]["supersedes_event_id"] == c1["event"]["id"]
        assert c2["active_lock"]["lock_mode"] == "CONFIRMED_PRIORITY_CALLBACK"

        # Outbox relay dispatch across firewall -> 2 delivered with X-Supersedes-Event-Id
        st_rel, rel = _http_json(
            f"{base}/api/outbox/dispatch",
            method="POST",
            body={"transport_mode": "ok", "borrower_token": "WEB_BOR_3"},
        )
        assert st_rel == 200
        assert rel["relay_stats"]["delivered"] == 2
        assert rel["dispatched_requests"][1]["headers"]["X-Supersedes-Event-Id"] == str(c1["event"]["id"])

        # Withdraw consent -> RAM flush verified + preserved post-latch handoff
        st_wc, wc = _http_json(f"{base}/api/sessions/{sid}/withdraw_consent", method="POST", body={})
        assert st_wc == 200
        assert wc["latest"]["decision"]["action"] == "NO_INFERENCE_HUMAN_QUEUE"
        assert wc["latest"]["decision"]["reason_codes"] == ["R-CONSENT", "R-DISTRESS", "R-DEESCALATION-FAILED"]
        assert wc["ram_flush"]["ring_filled"] == 0 and wc["ram_flush"]["ema_cleared"] is True

        # Supervisor resolve -> DPO release hold -> DPDP /erase
        _, rsv = _http_json(f"{base}/api/locks/resolve", method="POST", body={"borrower_token": "WEB_BOR_3"})
        assert rsv["resolved"] is True
        _, rhl = _http_json(f"{base}/api/dpdp/release_hold", method="POST", body={"call_id": s_res["call_id"]})
        assert rhl["released_count"] >= 1
        _, ers = _http_json(f"{base}/api/dpdp/erase", method="POST", body={"call_id": s_res["call_id"]})
        assert ers["erase_result"]["retained_legal_hold"] == 0
        assert ers["erase_result"]["deleted_rows"] >= 1

        # 4. Live Mic PCM chunk streaming test
        st_m, m_res = _http_json(
            f"{base}/api/sessions/start",
            method="POST",
            body={"borrower_token": "WEB_MIC_1", "dpd_bucket": 45},
        )
        assert st_m == 200
        pcm_1s = (0.12 * np.sin(2.0 * np.pi * 450.0 * np.linspace(0, 1.0, SR_8K))).tolist()
        st_ck, ck = _http_json(
            f"{base}/api/sessions/{m_res['session_id']}/chunk",
            method="POST",
            body={"pcm_f32": pcm_1s},
        )
        assert st_ck == 200 and len(ck["frames"]) == 1
    finally:
        srv.shutdown()
        srv.server_close()
        app.close()
