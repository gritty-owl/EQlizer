(function () {
  "use strict";

  const STATE_NAMES = ["calm_cooperative", "stressed", "angry", "resigned", "distressed"];
  const STATE_LABELS = {
    calm_cooperative: "Calm / Coop",
    stressed: "Stressed",
    angry: "Angry",
    resigned: "Resigned",
    distressed: "Distressed"
  };

  const state = {
    bootstrap: null,
    mode: "scenarios", // 'scenarios' | 'mic'
    selectedScenarioId: "same_words_sudden_breakdown",
    selectedDpd: 45,
    sessionId: null,
    callId: null,
    frames: [],
    activeCard: null,
    latest: null,
    nextPhase: null,
    done: false,
    playing: false,
    paused: false,
    playTimer: null,
    scrubIdx: null,
    prevLatched: false,
    prevPromoted: false,
    audioCtx: null,
    analyser: null,
    audioSource: null,
    micStream: null,
    micProcessor: null,
    micBuffer: [],
    micBusy: false,
    wfRaf: null
  };

  const $ = (id) => document.getElementById(id);

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {})
    });
    const data = await res.json();
    if (!res.ok) {
      const err = new Error(data.error || `HTTP ${res.status}`);
      err.errorType = data.error_type || "Error";
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function getSelectedScenario() {
    if (!state.bootstrap) return null;
    return state.bootstrap.scenarios.find((s) => s.scenario_id === state.selectedScenarioId) || state.bootstrap.scenarios[0];
  }

  function getContextPayload() {
    return {
      borrower_token: $("ctx-token").value,
      loan_type: $("ctx-loan").value,
      ist_hour: parseFloat($("ctx-hour").value),
      dpd_bucket: state.selectedDpd,
      hardship_eligible: $("ctx-eligible").checked,
      consent_affect: $("ctx-consent").checked,
      npa_cliff: parseInt($("cfg-cliff").value || "80", 10),
      cooloff_days: parseInt($("cfg-cooloff").value || "7", 10),
      retain_crm_hold: $("cfg-retain-hold").checked
    };
  }

  function pulseConveyor(activeStages, mode) {
    for (let i = 1; i <= 6; i++) {
      const el = $(`conv-${i}`);
      el.classList.remove("active", "hot", "ok");
      if (activeStages.includes(i)) {
        el.classList.add(mode || "active");
      }
    }
    for (let i = 1; i <= 4; i++) {
      const lk = $(`link-${i}`);
      if (activeStages.includes(i)) {
        lk.classList.remove("flowing");
        void lk.offsetWidth;
        lk.classList.add("flowing");
      }
    }
    if (activeStages.includes(6)) {
      const fw = $("firewall-bridge");
      fw.classList.remove("sending");
      void fw.offsetWidth;
      fw.classList.add("sending");
    }
  }

  function showToast(elId, msg, kind) {
    const el = $(elId);
    el.textContent = msg;
    el.className = `toast ${kind || "ok"}`;
    el.classList.remove("hidden");
  }

  function hideToast(elId) {
    $(elId).classList.add("hidden");
  }

  function renderScenarioList() {
    const list = $("scenario-list");
    list.innerHTML = "";
    for (const sc of state.bootstrap.scenarios) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `scenario-item ${sc.scenario_id === state.selectedScenarioId ? "selected" : ""}`;
      btn.innerHTML = `
        <div class="sc-top">
          <span>${sc.title}</span>
          <span class="status-pill pill-mono">${sc.total_sec}s · DPD ${sc.recommended_dpd}</span>
        </div>
        <div class="sc-sub">${sc.subtitle}</div>
      `;
      btn.addEventListener("click", () => {
        state.selectedScenarioId = sc.scenario_id;
        setDpd(sc.recommended_dpd);
        $("sel-codec").value = sc.default_codec;
        renderScenarioList();
        renderPhaseStrip(sc, 0);
        previewScenarioPhase(sc, 1);
      });
      list.appendChild(btn);
    }
  }

  function setDpd(dpd) {
    state.selectedDpd = dpd;
    $("ctx-dpd-val").textContent = `${dpd} DPD`;
    document.querySelectorAll(".dpd-btn").forEach((b) => {
      b.classList.toggle("active", parseInt(b.dataset.dpd, 10) === dpd);
    });
  }

  function renderPhaseStrip(sc, curSec) {
    const strip = $("phase-strip");
    if (!sc) {
      strip.innerHTML = `<div class="tiny-note">Live Mic / WAV mode active — append multiple turns seamlessly inside the active call session.</div>`;
      return;
    }
    strip.innerHTML = "";
    for (const ph of sc.phases) {
      const span = ph.end_sec - ph.start_sec + 1;
      let pct = 0;
      let cls = "phase-card";
      if (curSec >= ph.end_sec) {
        pct = 100;
        cls += " done";
      } else if (curSec >= ph.start_sec) {
        pct = Math.round(((curSec - ph.start_sec + 1) / span) * 100);
        cls += " active";
      }
      const div = document.createElement("div");
      div.className = cls;
      div.innerHTML = `
        <div class="phase-name">P${ph.phase_idx}: ${ph.name}</div>
        <div class="phase-span">${ph.start_sec}s – ${ph.end_sec}s (${ph.speaker_role})</div>
        <div class="phase-fill" style="width: ${pct}%"></div>
      `;
      strip.appendChild(div);
    }
  }

  function previewScenarioPhase(sc, tSec) {
    if (!sc) return;
    let ph = sc.phases[sc.phases.length - 1];
    for (const p of sc.phases) {
      if (tSec >= p.start_sec && tSec <= p.end_sec) {
        ph = p;
        break;
      }
    }
    $("cap-role-badge").textContent = `Phase ${ph.phase_idx}: ${ph.name}`;
    $("cap-vocal-cue").textContent = ph.vocal_cue;
    $("cap-en").textContent = ph.script_en;
    $("cap-hi").textContent = ph.script_hi;
    $("cap-expected").textContent = `Expected Gate -> ${ph.expected_gate}`;
  }

  function renderHeroAndGauges(frame, cardFrame) {
    if (!frame) return;
    const obs = frame.observation;
    const dec = frame.decision;
    const cardDec = (cardFrame || frame).decision;
    const reasons = dec.reason_codes || [];

    $("hdr-latency").textContent = `${obs.latency_ms.toFixed(1)} ms`;
    $("kpi-tsec").textContent = `${Math.round(obs.t_sec)}s`;
    const tau = state.bootstrap.engine.gate_cfg.tau_distress;
    $("kpi-pdis").textContent = `${obs.distress_prob.toFixed(2)} / ${tau.toFixed(2)}`;
    $("kpi-snr").textContent = `${obs.snr_db.toFixed(1)} dB`;
    $("kpi-lock").textContent = dec.account_locked_sqlite ? "LOCKED" : "OPEN";

    const hero = $("hero-card");
    hero.classList.remove("aura-idle", "aura-normal", "aura-silence", "aura-uncertain", "aura-elevated", "aura-candidate", "aura-latched", "latch-bang");
    const chip = $("hero-state-chip");

    if (dec.latched_in_call || dec.action === "BLOCK_OUTSIDE_CALLING_WINDOW" || dec.action === "NO_INFERENCE_HUMAN_QUEUE") {
      hero.classList.add("aura-latched");
      chip.textContent = dec.latched_in_call ? "PROTECTED MODE LATCHED" : "HARD BLOCKED";
      if (!state.prevLatched && dec.latched_in_call) {
        void hero.offsetWidth;
        hero.classList.add("latch-bang");
      }
    } else if (reasons.includes("R-DISTRESS-CANDIDATE")) {
      hero.classList.add("aura-candidate");
      chip.textContent = "DISTRESS CANDIDATE";
    } else if (reasons.includes("R-ELEVATED")) {
      hero.classList.add("aura-elevated");
      chip.textContent = `DE-ESCALATING (${dec.deescalation_windows_active}/25)`;
    } else if (reasons.includes("R-UNCERTAIN-AUDIO")) {
      hero.classList.add("aura-uncertain");
      chip.textContent = "LOW AUDIO CLARITY";
    } else if (reasons.includes("R-SILENCE-WAIT")) {
      hero.classList.add("aura-silence");
      chip.textContent = "SILENCE / PAUSE";
    } else {
      hero.classList.add("aura-normal");
      chip.textContent = "NORMAL";
    }
    state.prevLatched = Boolean(dec.latched_in_call);

    if (dec.lock_transition_triggered && reasons.length >= 2) {
      $("promo-flash-banner").classList.remove("hidden");
      $("promo-flash-text").textContent = `Promoted ${reasons[1]} -> ${reasons[0]} (New Soft Lock Created & Supersession Armed)`;
      state.prevPromoted = true;
    } else if (!state.prevPromoted) {
      $("promo-flash-banner").classList.add("hidden");
    }

    $("hero-action").textContent = dec.action;
    $("hero-reasons").innerHTML = reasons.map((r) => `<span class="reason-pill">${r}</span>`).join("");
    $("hero-cue").textContent = dec.clarification_cue || (dec.latched_in_call ? "Irreversible call latch active — proceed with human handoff." : "Acoustic perception active — monitoring 1 Hz vocal prosody.");

    if (frame.phase) {
      previewScenarioPhase(getSelectedScenario(), obs.t_sec);
      renderPhaseStrip(getSelectedScenario(), obs.t_sec);
    }

    // LED Persistence Strip (last 7 voiced/active ticks)
    const ledStrip = $("led-strip");
    const tail = state.frames.slice(0, state.scrubIdx !== null ? state.scrubIdx + 1 : state.frames.length).slice(-7);
    let hits = 0;
    ledStrip.innerHTML = "";
    for (let i = 0; i < 7; i++) {
      const dot = document.createElement("div");
      if (i < tail.length) {
        const dp = tail[i].observation.distress_prob;
        const isHit = dp >= tau && tail[i].observation.voiced_ratio >= 0.15;
        if (isHit) hits++;
        dot.className = `led-dot ${isHit ? "hit" : "miss"}`;
        dot.title = `t=${tail[i].observation.t_sec}s p=${dp.toFixed(2)}`;
      } else {
        dot.className = "led-dot";
      }
      ledStrip.appendChild(dot);
    }
    $("led-caption").textContent = `${hits} / ${state.bootstrap.engine.gate_cfg.k_hits} hits inside 7s window`;

    // De-Escalation Ring (M=25)
    const dw = dec.deescalation_windows_active || (reasons.includes("R-DEESCALATION-FAILED") ? 25 : 0);
    const circ = 201.06;
    $("deesc-ring-arc").style.strokeDashoffset = String(circ * (1 - Math.min(dw, 25) / 25));
    $("deesc-ring-val").textContent = `${dw}/25`;
    $("deesc-caption").textContent = dw > 0 ? (dw >= 25 ? "Escalated to Supervisor (0 borrower locks)" : "Tracking anger/stress without borrower freeze") : "0% false freeze on anger";

    // 5-Class Equalizer
    const pb = $("prob-bars");
    pb.innerHTML = "";
    for (const name of STATE_NAMES) {
      const val = obs.probs[name] || 0;
      const pct = Math.round(val * 100);
      const fillCls = name === "angry" ? "prob-fill angry" : (name === "distressed" ? "prob-fill distressed" : "prob-fill");
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span>${STATE_LABELS[name]}</span>
        <div class="prob-track"><div class="${fillCls}" style="width: ${pct}%"></div></div>
        <span class="mono">${pct}%</span>
      `;
      pb.appendChild(row);
    }

    // CRM Staging Card (uses activeCard so latched/peak stays actionable)
    const crmDec = cardDec;
    if (crmDec.crm_staged_action && crmDec.crm_spec) {
      const spec = crmDec.crm_spec;
      const pkt = (cardFrame || frame).handoff_packet;
      $("crm-empty").classList.add("hidden");
      $("crm-details").classList.remove("hidden");
      $("crm-tier-badge").textContent = spec.queue_tier;
      $("crm-code").textContent = spec.code;
      $("crm-endpoint").textContent = spec.endpoint;
      $("crm-dpd-pol").textContent = `DPD ${spec.dpd_days} · ${spec.policy_version}`;
      const lockInfo = frame.active_lock ? frame.active_lock.lock_mode : "NONE (Call-Scoped)";
      const upg = spec.confirmed_lock_mode ? ` -> ${spec.confirmed_lock_mode}` : "";
      $("crm-lock-upgrade").textContent = `${lockInfo}${upg}`;
      $("crm-opener").textContent = pkt ? pkt.suggested_opener : "";
      $("btn-dispute-latch").disabled = !crmDec.latched_in_call;
    } else {
      $("crm-empty").classList.remove("hidden");
      $("crm-details").classList.add("hidden");
      $("crm-tier-badge").textContent = "NONE";
    }

    // Conveyor pulse
    const stages = [1, 2, 3];
    if (dec.crm_staged_action) stages.push(4);
    if (dec.latched_in_call || dec.crm_staged_action) stages.push(5);
    pulseConveyor(stages, dec.latched_in_call ? "hot" : "active");
  }

  function renderStoreSnapshot(snap) {
    if (!snap) return;
    const al = snap.active_lock_for_token;
    if (al) {
      $("ctx-lock-badge").textContent = al.lock_mode;
      $("ctx-lock-badge").className = "status-pill pill-danger";
      $("active-lock-banner").classList.remove("hidden");
      $("active-lock-text").innerHTML = `<strong>SQLite Lock ACTIVE (${al.borrower_token}):</strong> <code>${al.reason_code}</code> | <code>${al.lock_mode}</code>`;
    } else {
      $("ctx-lock-badge").textContent = "ACCOUNT OPEN";
      $("ctx-lock-badge").className = "status-pill pill-ok";
      $("active-lock-banner").classList.add("hidden");
    }

    $("outbox-pending-pill").textContent = `${snap.pending_outbox_count} PENDING`;
    $("conv-6-sub").textContent = `Pending: ${snap.pending_outbox_count}`;
    $("cb-state-pill").textContent = snap.circuit_open ? "OPEN" : "CLOSED";
    $("cb-state-pill").className = `cb-pill ${snap.circuit_open ? "open" : ""}`;

    // Outbox Events tab
    $("mtab-events").innerHTML = snap.confirmed_crm_events.length
      ? snap.confirmed_crm_events
          .map(
            (e) => `<div class="db-row">
              <div><strong>#${e.id} ${e.crm_stage_code || e.staged_action}</strong> <span class="status-pill ${e.delivery_state === "DELIVERED" ? "pill-ok" : e.delivery_state === "DEAD_LETTER" ? "pill-danger" : "pill-warn"}">${e.delivery_state}</span></div>
              <div class="mono tiny-note">call=${e.call_id} · tok=${e.borrower_token} · by=${e.confirmed_by}${e.supersedes_event_id ? ` · supersedes=#${e.supersedes_event_id}` : ""}</div>
              <div class="mono tiny-note">${e.endpoint} ${e.external_crm_ref ? `-> ${e.external_crm_ref}` : ""}</div>
            </div>`
          )
          .join("")
      : `<div class="tiny-note">No CRM actions confirmed yet.</div>`;

    // Legal Holds & /erase selector
    $("holds-list").innerHTML = snap.active_legal_holds.length
      ? snap.active_legal_holds
          .map(
            (h) => `<div class="db-row">
              <div><strong>${h.call_id}</strong> (${h.borrower_token})</div>
              <div class="mono tiny-note">reason=${h.hold_reason}</div>
            </div>`
          )
          .join("")
      : `<div class="tiny-note">No active legal holds.</div>`;

    const callChoices = Array.from(
      new Set([
        ...(state.callId ? [state.callId] : []),
        ...snap.active_legal_holds.map((h) => h.call_id),
        ...snap.audit_logs.map((l) => l.call_id)
      ])
    );
    const selErase = $("sel-erase-call");
    const prevSel = selErase.value;
    selErase.innerHTML = callChoices.map((c) => `<option value="${c}">${c}</option>`).join("");
    if (prevSel && callChoices.includes(prevSel)) selErase.value = prevSel;

    // Audit Logs tab
    $("mtab-logs").innerHTML = snap.audit_logs.length
      ? snap.audit_logs
          .map(
            (l) => `<div class="db-row">
              <div><strong>${l.call_id}</strong> · <code>${l.action}</code></div>
              <div class="mono tiny-note">reasons=${JSON.stringify(l.reason_codes)} · tier=${l.queue_tier} · hold=${l.legal_hold}</div>
            </div>`
          )
          .join("")
      : `<div class="tiny-note">No audit rows logged yet.</div>`;

    // Disputes tab
    $("mtab-disputes").innerHTML = snap.disputes.length
      ? snap.disputes
          .map(
            (d) => `<div class="db-row">
              <div><strong>${d.call_id}</strong> · <code>${d.disputed_reason || ""}</code></div>
              <div class="tiny-note">${d.dispute_reason} (by ${d.disputed_by || "?"})</div>
            </div>`
          )
          .join("")
      : `<div class="tiny-note">No QA disputes logged yet.</div>`;
  }

  function drawOscilloscope() {
    const canvas = $("oscilloscope-canvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue("--surface-2").trim() || "#18233a";
    const border = cs.getPropertyValue("--border").trim() || "rgba(148,163,184,0.2)";
    const muted = cs.getPropertyValue("--muted").trim() || "#94a3b8";

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    const padL = 36;
    const padR = 14;
    const padT = 14;
    const padB = 22;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Grid lines (0.0, 0.5, 1.0)
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
      const y = padT + (1 - v) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
    });

    // Threshold tau_distress = 0.55
    const tau = state.bootstrap ? state.bootstrap.engine.gate_cfg.tau_distress : 0.55;
    const yTau = padT + (1 - tau) * plotH;
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(padL, yTau);
    ctx.lineTo(w - padR, yTau);
    ctx.stroke();
    ctx.fillStyle = "#ef4444";
    ctx.font = "12px monospace";
    ctx.fillText(`tau=${tau}`, padL + 4, yTau - 4);
    ctx.restore();

    const n = state.frames.length;
    if (n === 0) {
      ctx.fillStyle = muted;
      ctx.font = "12px sans-serif";
      ctx.fillText("Stream a scenario or microphone turn to populate 1 Hz telemetry...", padL + 16, padT + plotH / 2);
      return;
    }

    const totalSlots = Math.max(n, getSelectedScenario() && state.mode === "scenarios" ? getSelectedScenario().total_sec : n);
    const xAt = (idx) => padL + (totalSlots <= 1 ? 0 : (idx / (totalSlots - 1)) * plotW);

    // Phase boundary markers
    let lastPh = null;
    for (let i = 0; i < n; i++) {
      const ph = state.frames[i].phase ? state.frames[i].phase.phase_idx : null;
      if (ph !== null && ph !== lastPh && i > 0) {
        const x = xAt(i);
        ctx.strokeStyle = "rgba(56,189,248,0.45)";
        ctx.beginPath();
        ctx.moveTo(x, padT);
        ctx.lineTo(x, padT + plotH);
        ctx.stroke();
      }
      lastPh = ph;
    }

    function plotLine(extractor, color, width) {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const val = Math.max(0, Math.min(1, extractor(state.frames[i])));
        const x = xAt(i);
        const y = padT + (1 - val) * plotH;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    plotLine((f) => (f.observation.valence + 1) / 2, "#22c55e", 1.5);
    plotLine((f) => (f.observation.arousal + 1) / 2, "#38bdf8", 1.8);
    plotLine((f) => f.observation.probs.angry || 0, "#fb923c", 2.0);
    plotLine((f) => f.observation.distress_prob, "#ef4444", 2.8);

    // Scrub marker
    const curIdx = state.scrubIdx !== null ? state.scrubIdx : n - 1;
    const sx = xAt(curIdx);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(sx, padT);
    ctx.lineTo(sx, padT + plotH);
    ctx.stroke();

    // Legend
    ctx.font = "12px monospace";
    ctx.fillStyle = "#ef4444"; ctx.fillText("p_distress", w - 310, h - 5);
    ctx.fillStyle = "#fb923c"; ctx.fillText("p_angry", w - 220, h - 5);
    ctx.fillStyle = "#38bdf8"; ctx.fillText("arousal", w - 150, h - 5);
    ctx.fillStyle = "#22c55e"; ctx.fillText("valence", w - 80, h - 5);
  }

  function startWaveformLoop() {
    if (state.wfRaf) cancelAnimationFrame(state.wfRaf);
    const canvas = $("waveform-canvas");
    const ctx = canvas.getContext("2d");
    let phase = 0;

    function tick() {
      const w = canvas.width;
      const h = canvas.height;
      const cs = getComputedStyle(document.documentElement);
      const bg = cs.getPropertyValue("--surface-2").trim() || "#18233a";
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      ctx.lineWidth = 2;
      ctx.strokeStyle = state.latest && state.latest.decision.latched_in_call ? "#ef4444" : "#38bdf8";
      ctx.beginPath();

      if (state.analyser) {
        const buf = new Uint8Array(state.analyser.fftSize);
        state.analyser.getByteTimeDomainData(buf);
        const step = buf.length / w;
        for (let x = 0; x < w; x++) {
          const v = (buf[Math.floor(x * step)] - 128) / 128.0;
          const y = h / 2 + v * (h * 0.42);
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
      } else {
        const amp = state.playing && state.latest ? Math.max(0.06, state.latest.observation.voiced_ratio * 0.4) : 0.04;
        phase += state.playing ? 0.14 : 0.03;
        for (let x = 0; x < w; x++) {
          const v = amp * Math.sin(x * 0.045 + phase) * Math.cos(x * 0.012 - phase * 0.5);
          const y = h / 2 + v * h;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
      state.wfRaf = requestAnimationFrame(tick);
    }
    state.wfRaf = requestAnimationFrame(tick);
  }

  function stopScenarioAudio() {
    if (state.playTimer) {
      clearTimeout(state.playTimer);
      state.playTimer = null;
    }
    if (state.audioSource) {
      try { state.audioSource.stop(); } catch (_) {}
      state.audioSource.disconnect();
      state.audioSource = null;
    }
    state.analyser = null;
    state.playing = false;
    $("btn-pause-scenario").disabled = true;
    $("btn-pause-scenario").textContent = "Pause";
  }

  async function playWebAudioUrl(url) {
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      if (!state.audioCtx) state.audioCtx = new AC();
      if (state.audioCtx.state === "suspended") await state.audioCtx.resume();
      const resp = await fetch(url);
      const ab = await resp.arrayBuffer();
      const decoded = await state.audioCtx.decodeAudioData(ab);
      const src = state.audioCtx.createBufferSource();
      const analyser = state.audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      src.buffer = decoded;
      src.connect(analyser);
      analyser.connect(state.audioCtx.destination);
      src.start(0);
      state.audioSource = src;
      state.analyser = analyser;
    } catch (_) {
      // Fallback to envelope animation if browser blocks autoplay
    }
  }

  function applyStepPayload(payload) {
    if (payload.frames && payload.frames.length) {
      state.frames.push(...payload.frames);
    }
    state.activeCard = payload.active_card || state.activeCard;
    state.latest = payload.latest || state.latest;
    state.nextPhase = payload.next_phase || null;
    state.done = Boolean(payload.done);
    state.scrubIdx = null;
    $("scrub-badge").classList.add("hidden");
    $("btn-return-live").classList.add("hidden");

    if (state.latest) {
      renderHeroAndGauges(state.latest, state.activeCard);
    }
    if (payload.store_snapshot) {
      renderStoreSnapshot(payload.store_snapshot);
    }
    drawOscilloscope();

    const flowMode = $("sel-flow").value;
    if (flowMode === "phase" && state.nextPhase && !state.done) {
      $("btn-next-phase").textContent = `Stream Next Phase -> P${state.nextPhase.phase_idx}: ${state.nextPhase.name}`;
      $("btn-next-phase").classList.remove("hidden");
    } else {
      $("btn-next-phase").classList.add("hidden");
    }
  }

  async function runScenarioLoop(untilPhaseEnd) {
    const delayMs = parseInt($("sel-speed").value, 10);
    if (delayMs === 0) {
      const data = await apiPost(`/api/sessions/${state.sessionId}/step`, {
        all: !untilPhaseEnd,
        until_phase_end: Boolean(untilPhaseEnd)
      });
      applyStepPayload(data);
      state.playing = false;
      $("btn-pause-scenario").disabled = true;
      return;
    }

    state.playing = true;
    state.paused = false;
    $("btn-pause-scenario").disabled = false;

    const targetEnd = untilPhaseEnd && state.nextPhase ? state.nextPhase.end_sec : getSelectedScenario().total_sec;

    async function stepNext() {
      if (!state.playing || state.paused || state.done || state.frames.length >= targetEnd) {
        state.playing = false;
        $("btn-pause-scenario").disabled = true;
        return;
      }
      const t0 = performance.now();
      try {
        const data = await apiPost(`/api/sessions/${state.sessionId}/step`, { count: 1 });
        applyStepPayload(data);
        if (data.done || state.frames.length >= targetEnd) {
          state.playing = false;
          $("btn-pause-scenario").disabled = true;
          return;
        }
        const wait = Math.max(20, delayMs - (performance.now() - t0));
        state.playTimer = setTimeout(stepNext, wait);
      } catch (err) {
        state.playing = false;
        showToast("crm-confirm-toast", err.message, "err");
      }
    }
    await stepNext();
  }

  async function startScenarioCall() {
    stopScenarioAudio();
    hideToast("crm-confirm-toast");
    hideToast("relay-toast");
    hideToast("dpdp-toast");
    $("ram-flush-banner").classList.add("hidden");
    $("promo-flash-banner").classList.add("hidden");
    state.frames = [];
    state.activeCard = null;
    state.latest = null;
    state.prevLatched = false;
    state.prevPromoted = false;
    state.scrubIdx = null;

    const sc = getSelectedScenario();
    const codec = $("sel-codec").value;
    const ctxBody = {
      ...getContextPayload(),
      scenario_id: sc.scenario_id,
      codec_mode: codec,
      force_cached: $("chk-force-cached").checked
    };
    const startRes = await apiPost("/api/sessions/start", ctxBody);
    state.sessionId = startRes.session_id;
    state.callId = startRes.call_id;
    state.nextPhase = sc.phases[0];
    state.done = false;
    $("hero-call-id").textContent = startRes.call_id;
    $("hdr-policy-pill").textContent = startRes.policy_version;
    $("btn-withdraw-consent").disabled = false;
    $("audio-prov-note").textContent = `Engine: ${startRes.use_cached_trace ? "Real-Profile Trace -> Live SafetyGate" : "LIVE v7.0 ONNX Inference"} | Audio: ${startRes.audio_provenance}`;
    renderStoreSnapshot(startRes.store_snapshot);
    renderPhaseStrip(sc, 0);

    const delayMs = parseInt($("sel-speed").value, 10);
    const flowMode = $("sel-flow").value;
    if (delayMs === 1000) {
      const phParam = flowMode === "phase" ? "&phase_idx=1" : "";
      await playWebAudioUrl(`/api/scenarios/${sc.scenario_id}/audio?codec=${encodeURIComponent(codec)}${phParam}`);
    }
    await runScenarioLoop(flowMode === "phase");
  }

  async function streamNextPhase() {
    if (!state.sessionId || !state.nextPhase) return;
    const sc = getSelectedScenario();
    const codec = $("sel-codec").value;
    const delayMs = parseInt($("sel-speed").value, 10);
    if (delayMs === 1000) {
      await playWebAudioUrl(`/api/scenarios/${sc.scenario_id}/audio?codec=${encodeURIComponent(codec)}&phase_idx=${state.nextPhase.phase_idx}`);
    }
    await runScenarioLoop(true);
  }

  function resampleLinear(samples, srcRate, dstRate) {
    if (srcRate === dstRate) return Array.from(samples);
    const ratio = srcRate / dstRate;
    const outLen = Math.floor(samples.length / ratio);
    const out = new Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const idx = i * ratio;
      const lo = Math.floor(idx);
      const hi = Math.min(lo + 1, samples.length - 1);
      const frac = idx - lo;
      out[i] = samples[lo] * (1 - frac) + samples[hi] * frac;
    }
    return out;
  }

  async function startLiveMic() {
    stopScenarioAudio();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert("Browser microphone API requires localhost or HTTPS.");
      return;
    }
    const startRes = await apiPost("/api/sessions/start", getContextPayload());
    state.sessionId = startRes.session_id;
    state.callId = startRes.call_id;
    state.frames = [];
    state.activeCard = null;
    state.latest = null;
    state.prevLatched = false;
    state.prevPromoted = false;
    $("hero-call-id").textContent = `${startRes.call_id} (LIVE MIC)`;
    $("btn-withdraw-consent").disabled = false;
    $("btn-append-wav").disabled = false;
    renderStoreSnapshot(startRes.store_snapshot);
    renderPhaseStrip(null, 0);

    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AC = window.AudioContext || window.webkitAudioContext;
    const actx = new AC();
    const src = actx.createMediaStreamSource(stream);
    const analyser = actx.createAnalyser();
    analyser.fftSize = 1024;
    const proc = actx.createScriptProcessor(4096, 1, 1);

    src.connect(analyser);
    analyser.connect(proc);
    proc.connect(actx.destination);

    state.audioCtx = actx;
    state.analyser = analyser;
    state.micStream = stream;
    state.micProcessor = proc;
    state.micBuffer = [];
    state.playing = true;
    $("btn-mic-start").disabled = true;
    $("btn-mic-stop").disabled = false;

    proc.onaudioprocess = async (e) => {
      const ch = e.inputBuffer.getChannelData(0);
      const ds = resampleLinear(ch, actx.sampleRate, 8000);
      state.micBuffer.push(...ds);
      if (state.micBuffer.length >= 8000 && !state.micBusy && state.sessionId) {
        const chunk = state.micBuffer.splice(0, 8000);
        state.micBusy = true;
        try {
          const data = await apiPost(`/api/sessions/${state.sessionId}/chunk`, { pcm_f32: chunk });
          applyStepPayload(data);
        } catch (err) {
          console.error(err);
        } finally {
          state.micBusy = false;
        }
      }
    };
  }

  function stopLiveMic() {
    if (state.micProcessor) {
      state.micProcessor.disconnect();
      state.micProcessor = null;
    }
    if (state.micStream) {
      state.micStream.getTracks().forEach((t) => t.stop());
      state.micStream = null;
    }
    state.analyser = null;
    state.playing = false;
    $("btn-mic-start").disabled = false;
    $("btn-mic-stop").disabled = true;
  }

  async function appendWavFile() {
    const fileInput = $("inp-wav-file");
    if (!fileInput.files || !fileInput.files[0]) return;
    if (!state.sessionId) {
      const startRes = await apiPost("/api/sessions/start", getContextPayload());
      state.sessionId = startRes.session_id;
      state.callId = startRes.call_id;
      state.frames = [];
      $("hero-call-id").textContent = `${startRes.call_id} (WAV STREAM)`;
      $("btn-withdraw-consent").disabled = false;
      renderPhaseStrip(null, 0);
    }
    const buf = await fileInput.files[0].arrayBuffer();
    const bytes = new Uint8Array(buf);
    let bin = "";
    for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
    const data = await apiPost(`/api/sessions/${state.sessionId}/chunk`, {
      wav_b64: btoa(bin),
      codec_mode: $("sel-codec").value
    });
    applyStepPayload(data);
  }

  async function updateRoi() {
    const body = {
      r_prevent: parseFloat($("roi-rprev").value),
      recall: parseFloat($("roi-rec").value),
      call_far: parseFloat($("roi-far").value),
      slippage_inr: parseFloat($("roi-slip").value)
    };
    $("roi-rprev-v").textContent = body.r_prevent.toFixed(2);
    $("roi-rec-v").textContent = body.recall.toFixed(2);
    $("roi-far-v").textContent = body.call_far.toFixed(2);
    $("roi-slip-v").textContent = String(Math.round(body.slippage_inr));

    const r = await apiPost("/api/roi/compute", body);
    $("roi-kpis").innerHTML = `
      <div class="kpi-box"><span>Alert Precision</span><strong class="mono">${r.alert_precision_pct.toFixed(2)}%</strong></div>
      <div class="kpi-box"><span>True Catches / False</span><strong class="mono">${Math.round(r.true_catches)} / ${Math.round(r.false_handoffs)}</strong></div>
      <div class="kpi-box"><span>Phase 2/3 Routing ROI</span><strong class="mono">₹${Math.round(r.phase2_3_distress_routing_net_value_inr).toLocaleString("en-IN")}</strong></div>
      <div class="kpi-box"><span>Combined w/ Phase 1 QA</span><strong class="mono">₹${Math.round(r.combined_net_value_with_phase1_qa_inr).toLocaleString("en-IN")}</strong></div>
    `;
  }

  function bindEvents() {
    $("btn-theme-toggle").addEventListener("click", () => {
      const root = document.documentElement;
      const cur = root.getAttribute("data-theme") || "dark";
      const nxt = cur === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", nxt);
      $("btn-theme-toggle").textContent = nxt === "dark" ? "Light Mode" : "Dark Mode";
      drawOscilloscope();
    });

    $("mode-btn-scenarios").addEventListener("click", () => {
      state.mode = "scenarios";
      $("mode-btn-scenarios").classList.add("active");
      $("mode-btn-mic").classList.remove("active");
      $("panel-scenarios").classList.remove("hidden");
      $("panel-mic").classList.add("hidden");
    });

    $("mode-btn-mic").addEventListener("click", () => {
      state.mode = "mic";
      $("mode-btn-mic").classList.add("active");
      $("mode-btn-scenarios").classList.remove("active");
      $("panel-mic").classList.remove("hidden");
      $("panel-scenarios").classList.add("hidden");
    });

    $("ctx-hour").addEventListener("input", () => {
      $("ctx-hour-val").textContent = `${parseFloat($("ctx-hour").value).toFixed(1)} IST`;
    });

    document.querySelectorAll(".dpd-btn").forEach((btn) => {
      btn.addEventListener("click", () => setDpd(parseInt(btn.dataset.dpd, 10)));
    });

    $("ctx-token").addEventListener("change", async () => {
      const snap = await apiGet(`/api/store/snapshot?borrower_token=${encodeURIComponent($("ctx-token").value)}`);
      renderStoreSnapshot(snap);
    });

    $("btn-play-scenario").addEventListener("click", startScenarioCall);
    $("btn-next-phase").addEventListener("click", streamNextPhase);
    $("btn-pause-scenario").addEventListener("click", () => {
      state.paused = !state.paused;
      $("btn-pause-scenario").textContent = state.paused ? "Resume" : "Pause";
      if (!state.paused) runScenarioLoop($("sel-flow").value === "phase");
    });

    $("btn-mic-start").addEventListener("click", startLiveMic);
    $("btn-mic-stop").addEventListener("click", stopLiveMic);
    $("inp-wav-file").addEventListener("change", () => {
      $("btn-append-wav").disabled = !$("inp-wav-file").files.length;
    });
    $("btn-append-wav").addEventListener("click", appendWavFile);

    $("btn-confirm-crm").addEventListener("click", async () => {
      if (!state.sessionId) return;
      try {
        const res = await apiPost(`/api/sessions/${state.sessionId}/confirm`, { agent_id: "AGT-COPILOT-01" });
        const ev = res.event;
        const sup = ev.supersedes_event_id !== null && ev.supersedes_event_id !== undefined ? ` | supersedes=#${ev.supersedes_event_id}` : "";
        showToast("crm-confirm-toast", `Persisted (${ev.delivery_state}, replayed=${ev.replayed}${sup}) -> ${ev.endpoint} | Key: ${ev.headers["Idempotency-Key"]}`, "ok");
        renderStoreSnapshot(res.store_snapshot);
        pulseConveyor([4, 5], "ok");
      } catch (err) {
        showToast("crm-confirm-toast", `Blocked (${err.errorType}): ${err.message}`, "err");
      }
    });

    $("btn-test-drift").addEventListener("click", async () => {
      if (!state.sessionId) return;
      try {
        await apiPost(`/api/sessions/${state.sessionId}/confirm`, {
          agent_id: "AGT-COPILOT-01",
          override_dpd: state.selectedDpd + 20
        });
      } catch (err) {
        showToast("crm-confirm-toast", `Drift Guard Blocked Confirm: ${err.message}`, "warn");
      }
    });

    $("btn-dispute-latch").addEventListener("click", async () => {
      if (!state.sessionId) return;
      const res = await apiPost(`/api/sessions/${state.sessionId}/dispute`, {
        dispute_reason: "Agent verified borrower calm",
        agent_id: "AGT-COPILOT-01"
      });
      const d = res.dispute;
      showToast("crm-confirm-toast", `Logged ${d.logged_code} | Latch immutable: ${d.in_call_latch_immutable} | Bot lock intact: ${d.automated_bot_lock_intact}`, "warn");
      renderStoreSnapshot(res.store_snapshot);
    });

    $("btn-withdraw-consent").addEventListener("click", async () => {
      if (!state.sessionId) return;
      stopScenarioAudio();
      const res = await apiPost(`/api/sessions/${state.sessionId}/withdraw_consent`, {});
      applyStepPayload(res);
      const rf = res.ram_flush;
      $("ram-flush-banner").classList.remove("hidden");
      $("ram-flush-text").textContent = `DPDP §6(4) RAM Flush: ring=${rf.ring_filled}, norm_steps=${rf.normaliser_voiced_steps}, cb_cnt=${rf.cb_count}, ema_cleared=${rf.ema_cleared}`;
    });

    $("btn-sup-resolve").addEventListener("click", async () => {
      const tok = $("ctx-token").value;
      const res = await apiPost("/api/locks/resolve", { borrower_token: tok, supervisor_id: "SUP-DEMO-01" });
      renderStoreSnapshot(res.store_snapshot);
      showToast("crm-confirm-toast", `Supervisor resolved lock for ${tok} via UPDATE (late confirm will now raise LockStateConflictError).`, "warn");
    });

    $("btn-dispatch-outbox").addEventListener("click", async () => {
      const res = await apiPost("/api/outbox/dispatch", {
        transport_mode: $("sel-relay-mode").value,
        borrower_token: $("ctx-token").value
      });
      const s = res.relay_stats;
      showToast(
        "relay-toast",
        `Outbox Relay: claimed=${s.claimed}, delivered=${s.delivered}, retried=${s.retried}, dlq=${s.dead_lettered}, circuit_open=${s.circuit_open}`,
        s.delivered > 0 ? "ok" : "warn"
      );
      if (res.dispatched_requests && res.dispatched_requests.length) {
        $("relay-headers-pre").textContent = JSON.stringify(res.dispatched_requests, null, 2);
        $("relay-headers-pre").classList.remove("hidden");
      }
      renderStoreSnapshot(res.store_snapshot);
      pulseConveyor([5, 6], s.delivered > 0 ? "ok" : "hot");
    });

    document.querySelectorAll(".mini-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        document.querySelectorAll(".mini-tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const k = tab.dataset.mtab;
        ["events", "holds", "logs", "disputes"].forEach((p) => {
          $(`mtab-${p}`).classList.toggle("hidden", p !== k);
        });
      });
    });

    $("btn-dpo-release").addEventListener("click", async () => {
      const callId = $("sel-erase-call").value;
      if (!callId) return;
      const res = await apiPost("/api/dpdp/release_hold", { call_id: callId, borrower_token: $("ctx-token").value });
      showToast("dpdp-toast", `DPO released ${res.released_count} legal hold(s) for ${callId}.`, "warn");
      renderStoreSnapshot(res.store_snapshot);
    });

    $("btn-dpdp-erase").addEventListener("click", async () => {
      const callId = $("sel-erase-call").value;
      if (!callId) return;
      const res = await apiPost("/api/dpdp/erase", { call_id: callId, borrower_token: $("ctx-token").value });
      const er = res.erase_result;
      showToast("dpdp-toast", `DPDP /erase (${callId}): deleted_rows=${er.deleted_rows}, retained_legal_hold=${er.retained_legal_hold}`, er.retained_legal_hold > 0 ? "warn" : "ok");
      renderStoreSnapshot(res.store_snapshot);
    });

    // Oscilloscope click-to-scrub
    $("oscilloscope-canvas").addEventListener("click", (ev) => {
      if (!state.frames.length) return;
      const rect = ev.target.getBoundingClientRect();
      const xCss = ev.clientX - rect.left;
      const scaleX = ev.target.width / rect.width;
      const x = xCss * scaleX;
      const padL = 36;
      const padR = 14;
      const plotW = ev.target.width - padL - padR;
      const totalSlots = Math.max(state.frames.length, getSelectedScenario() && state.mode === "scenarios" ? getSelectedScenario().total_sec : state.frames.length);
      const idx = Math.max(0, Math.min(state.frames.length - 1, Math.round(((x - padL) / plotW) * (totalSlots - 1))));
      state.scrubIdx = idx;
      $("scrub-badge").textContent = `Inspecting t=${Math.round(state.frames[idx].observation.t_sec)}s`;
      $("scrub-badge").classList.remove("hidden");
      $("btn-return-live").classList.remove("hidden");
      renderHeroAndGauges(state.frames[idx], state.activeCard);
      drawOscilloscope();
    });

    $("btn-return-live").addEventListener("click", () => {
      state.scrubIdx = null;
      $("scrub-badge").classList.add("hidden");
      $("btn-return-live").classList.add("hidden");
      if (state.latest) renderHeroAndGauges(state.latest, state.activeCard);
      drawOscilloscope();
    });

    // ROI modal
    $("btn-open-roi").addEventListener("click", () => {
      $("roi-modal").classList.remove("hidden");
      updateRoi();
    });
    $("btn-close-roi").addEventListener("click", () => $("roi-modal").classList.add("hidden"));
    ["roi-rprev", "roi-rec", "roi-far", "roi-slip"].forEach((id) => {
      $(id).addEventListener("input", updateRoi);
    });
    document.querySelectorAll(".roi-preset").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("roi-rec").value = btn.dataset.rec;
        $("roi-far").value = btn.dataset.far;
        $("roi-slip").value = btn.dataset.slip;
        updateRoi();
      });
    });
  }

  async function init() {
    const data = await apiGet("/api/bootstrap");
    state.bootstrap = data;
    $("hdr-engine-pill").textContent = data.engine.live_onnx_available ? "LIVE v7.0 ONNX" : "CACHED v7.0 TRACE -> LIVE GATE";
    $("hdr-policy-pill").textContent = data.engine.policy_version;
    const g = data.engine.gate_cfg;
    $("conv-3-sub").textContent = `tau=${g.tau_distress} | k=${g.k_hits}/${g.n_window}`;

    renderScenarioList();
    const sc = getSelectedScenario();
    setDpd(sc.recommended_dpd);
    $("sel-codec").value = sc.default_codec;
    renderPhaseStrip(sc, 0);
    previewScenarioPhase(sc, 1);
    renderStoreSnapshot(data.store_snapshot);
    bindEvents();
    drawOscilloscope();
    startWaveformLoop();
  }

  init().catch((err) => {
    console.error("Bootstrap error:", err);
  });
})();
