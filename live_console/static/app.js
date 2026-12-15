/* EQlizer Live Guardrail Console — Vanilla JS Client */
(() => {
  "use strict";

  const EMOTIONS = [
    { key: "calm_cooperative", label: "Calm / Cooperative", color: "bg-emerald-400" },
    { key: "stressed", label: "Stressed", color: "bg-amber-400" },
    { key: "angry", label: "Angry", color: "bg-orange-400" },
    { key: "resigned", label: "Resigned", color: "bg-indigo-400" },
    { key: "distressed", label: "Distressed", color: "bg-rose-500" },
  ];

  // State
  let ws = null;
  let callActive = false;
  let pttMode = false;
  let pttHeld = false;
  let isAgentSpeaking = false;
  let isPlayingClip = false;
  let agentMuted = false;
  let audioCtx = null;
  let micStream = null;
  let workletNode = null;
  let scriptNode = null;
  let silentGainNode = null;
  let analyserNode = null;
  let animFrameId = null;
  let currentAudioEl = null;
  let activeUtterance = null;
  let speakTimer = null;
  let finishTimer = null;
  let playbackGen = 0;
  let clipAudio = null;
  let clipObjectUrl = null;
  let pendingAgentReply = null;
  let suppressNextGreetingAudio = false;
  let sessionReadyResolve = null;
  let sessionReadyReject = null;
  let pcmQueue = [];
  let micRawBuf = new Float32Array(0);
  let micPhase = 0;
  let hasVoicedEmotion = false;
  let allRecordings = [];
  const TARGET_SR = 16000;
  const CHUNK_SAMPLES = 4000; // 250 ms @ 16 kHz

  function resolvePreferredSpeechVoice(targetLang = "en-IN", text = "") {
    if (!window.speechSynthesis) return null;
    const voices = window.speechSynthesis.getVoices();
    if (!voices || !voices.length) return null;
    const hasDevanagari = /[\u0900-\u097F]/.test(String(text || ""));
    const isHindi = hasDevanagari || (typeof targetLang === "string" && targetLang.toLowerCase().startsWith("hi"));
    if (isHindi) {
      return (
        voices.find((v) => v.lang.toLowerCase().startsWith("hi") && v.localService === true) ||
        voices.find((v) => v.lang.toLowerCase().startsWith("hi") && /स्वरा|swara|मधुर|madhur/i.test(v.name)) ||
        voices.find((v) => v.lang.toLowerCase().startsWith("hi")) ||
        null
      );
    }
    return (
      voices.find((v) => v.lang.toLowerCase().startsWith("en-in") && v.localService === true) ||
      voices.find((v) => v.lang.toLowerCase().startsWith("en") && v.localService === true) ||
      voices.find((v) => /neerja|prabhat|aria/i.test(v.name)) ||
      voices.find((v) => v.lang.toLowerCase().startsWith("en")) ||
      null
    );
  }

  if (window.speechSynthesis) {
    resolvePreferredSpeechVoice();
    window.speechSynthesis.onvoiceschanged = () => resolvePreferredSpeechVoice();
  }

  const $ = (id) => document.getElementById(id);

  // Chart.js Arousal & Valence (with zero-crash offline Canvas 2D fallback)
  const avLabels = [];
  const arousalData = [];
  const valenceData = [];

  function createAvChart() {
    const canvas = $("avChart");
    const ctx = canvas.getContext("2d");
    if (typeof window.Chart !== "undefined") {
      return new window.Chart(ctx, {
        type: "line",
        data: {
          labels: avLabels,
          datasets: [
            {
              label: "Arousal",
              data: arousalData,
              borderColor: "#a1a1aa",
              backgroundColor: "rgba(161, 161, 170, 0.08)",
              borderWidth: 1.75,
              tension: 0.35,
              pointRadius: 1.5,
            },
            {
              label: "Valence",
              data: valenceData,
              borderColor: "#38bdf8",
              backgroundColor: "rgba(56, 189, 248, 0.08)",
              borderWidth: 1.75,
              tension: 0.35,
              pointRadius: 1.5,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          devicePixelRatio: Math.min(window.devicePixelRatio || 1, 2),
          animation: false,
          scales: {
            y: {
              min: -1,
              max: 1,
              grid: { color: "rgba(255,255,255,0.05)" },
              ticks: { color: "#71717a", font: { family: "JetBrains Mono", size: 10 }, stepSize: 0.5 },
            },
            x: {
              grid: { display: false },
              ticks: { color: "#52525b", font: { family: "JetBrains Mono", size: 10 }, maxTicksLimit: 6 },
            },
          },
          plugins: {
            legend: { labels: { color: "#a1a1aa", boxWidth: 10, font: { family: "Inter", size: 11 } } },
          },
        },
      });
    }

    // Zero-CDN offline Canvas 2D fallback renderer
    const drawFallback = () => {
      const parent = canvas.parentElement;
      const w = Math.max(200, parent ? parent.clientWidth : 300);
      const h = Math.max(110, parent ? parent.clientHeight : 130);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#111113";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "rgba(255,255,255,0.08)";
      ctx.lineWidth = 1;
      const midY = h / 2;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(w, midY);
      ctx.stroke();

      const plotSeries = (arr, color) => {
        if (!arr.length) return;
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        const stepX = arr.length > 1 ? (w - 16) / (arr.length - 1) : 0;
        arr.forEach((v, idx) => {
          const x = 8 + idx * stepX;
          const clamped = Math.max(-1, Math.min(1, Number(v) || 0));
          const y = h - 8 - ((clamped + 1) / 2) * (h - 16);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
      };
      plotSeries(arousalData, "#a1a1aa");
      plotSeries(valenceData, "#38bdf8");
    };
    drawFallback();
    return { update: drawFallback, resize: drawFallback };
  }

  const avChart = createAvChart();

  function initEmotionBars() {
    $("emotionBars").innerHTML = EMOTIONS.map(
      (e) => `
      <div>
        <div class="flex justify-between text-[11px] mb-1">
          <span class="text-zinc-300">${e.label}</span>
          <span id="probVal_${e.key}" class="font-mono text-zinc-400 tabular-nums">--</span>
        </div>
        <div class="w-full h-1 rounded-full bg-white/[0.06] overflow-hidden">
          <div id="probBar_${e.key}" class="${e.color} h-full transition-all duration-120" style="width: 0%"></div>
        </div>
      </div>`
    ).join("");
  }

  function setLiveState(text, colorClass = "bg-zinc-600") {
    $("liveStateText").textContent = text;
    $("liveStateDot").className = `h-1.5 w-1.5 rounded-full ${colorClass}`;
  }

  function setWsStatus(connected) {
    $("wsDot").className = `h-1.5 w-1.5 rounded-full ${connected ? "bg-emerald-400" : "bg-rose-500"}`;
    $("wsStatusText").textContent = connected ? "Live" : "Offline";
  }

  function getComplianceConfig() {
    return {
      account_token: $("inputAccountToken").value.trim() || "SPK_02",
      loan_type: $("selectLoanType").value,
      ist_hour: parseFloat($("sliderIstHour").value),
      dpd_bucket: parseInt($("selectDpd").value, 10),
      restructuring_eligible: $("checkRestructuring").checked,
      consent_granted: $("toggleConsent").checked,
      agent_muted: agentMuted,
      silence_ms: parseInt($("sliderSilenceMs").value, 10),
      language_mode: $("selectLanguage")?.value || "auto",
      noise_g711: Boolean($("chkNoiseG711")?.checked),
      noise_babble: Boolean($("chkNoiseBabble")?.checked),
      babble_snr_db: parseFloat($("sliderBabbleSnr")?.value || "10"),
    };
  }

  function updateNoiseBadgeUI() {
    const g711 = Boolean($("chkNoiseG711")?.checked);
    const babble = Boolean($("chkNoiseBabble")?.checked);
    const snr = $("sliderBabbleSnr")?.value || "10";
    if ($("labelBabbleSnr")) $("labelBabbleSnr").textContent = `${snr} dB`;
    if ($("sliderBabbleSnr")) $("sliderBabbleSnr").disabled = !babble;
    const dot = $("noiseBtnDot");
    const txt = $("noiseBtnText");
    if (!dot || !txt) return;
    if (g711 && babble) {
      dot.className = "h-1.5 w-1.5 rounded-full bg-amber-400 shrink-0";
      txt.textContent = `G.711 + ${snr}dB`;
    } else if (g711) {
      dot.className = "h-1.5 w-1.5 rounded-full bg-sky-400 shrink-0";
      txt.textContent = "G.711 A-law";
    } else if (babble) {
      dot.className = "h-1.5 w-1.5 rounded-full bg-amber-400 shrink-0";
      txt.textContent = `Babble ${snr}dB`;
    } else {
      dot.className = "h-1.5 w-1.5 rounded-full bg-zinc-500 shrink-0";
      txt.innerHTML = "Noise / G.711 &#9652;";
    }
  }

  function resetTelemetryUI() {
    hasVoicedEmotion = false;
    avLabels.length = 0;
    arousalData.length = 0;
    valenceData.length = 0;
    avChart.update("none");
    $("tickCounter").textContent = "t = 0s";
    $("distressProbText").textContent = "0.0%";
    $("emotionBars").classList.add("opacity-45");
    if ($("vadStatusDot") && $("vadStatusText")) {
      $("vadStatusDot").className = "h-1.5 w-1.5 rounded-full bg-zinc-500";
      $("vadStatusText").textContent = "Listening \u00b7 Silence (VAD Abstain)";
    }
    EMOTIONS.forEach((e) => {
      if ($(`probVal_${e.key}`)) $(`probVal_${e.key}`).textContent = "--";
      if ($(`probBar_${e.key}`)) $(`probBar_${e.key}`).style.width = "0%";
    });
  }

  function updateAgentMuteUI(muted) {
    agentMuted = muted;
    const btn = $("btnAgentMute");
    const dot = $("agentMuteDot");
    const txt = $("agentMuteText");
    if (muted) {
      btn.className = "px-2 lg:px-2.5 py-1.5 rounded-md border border-zinc-600 bg-zinc-800 text-zinc-200 text-[11px] lg:text-xs font-medium flex items-center gap-1.5 hover:bg-zinc-700 transition whitespace-nowrap";
      dot.className = "h-1.5 w-1.5 rounded-full bg-zinc-400 shrink-0";
      txt.textContent = "Agent: Muted (EQ Only)";
    } else {
      btn.className = "px-2 lg:px-2.5 py-1.5 rounded-md border border-sky-500/30 bg-sky-500/10 text-sky-300 text-[11px] lg:text-xs font-medium flex items-center gap-1.5 hover:bg-sky-500/15 transition whitespace-nowrap";
      dot.className = "h-1.5 w-1.5 rounded-full bg-sky-400 shrink-0";
      txt.textContent = "Agent: ON";
    }
  }

  function sendWsJson(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
      return true;
    }
    return false;
  }

  function updateConsentUI(granted) {
    $("toggleConsent").checked = granted;
    const box = $("consentBox");
    const sub = $("consentSub");
    const qBtn = $("btnQuickConsent");
    const qDot = $("quickConsentDot");
    const qTxt = $("quickConsentText");

    if (granted) {
      box.className = "p-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 flex items-center justify-between";
      sub.textContent = "Affect Analysis Active";
      sub.className = "text-[11px] text-emerald-400/80";
      qBtn.className = "px-2 lg:px-2.5 py-1.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 text-emerald-300 text-[11px] lg:text-xs font-medium flex items-center gap-1.5 hover:bg-emerald-500/15 transition whitespace-nowrap";
      qDot.className = "h-1.5 w-1.5 rounded-full bg-emerald-400 shrink-0";
      qTxt.textContent = "DPDP Consent ON";
    } else {
      box.className = "p-3 rounded-lg border border-rose-500/40 bg-rose-500/10 flex items-center justify-between";
      sub.textContent = "HALTED — DPDP §6(4) Kill-Switch";
      sub.className = "text-[11px] text-rose-300 font-medium";
      qBtn.className = "px-2 lg:px-2.5 py-1.5 rounded-md border border-rose-500/50 bg-rose-500/15 text-rose-300 text-[11px] lg:text-xs font-medium flex items-center gap-1.5 hover:bg-rose-500/20 transition whitespace-nowrap";
      qDot.className = "h-1.5 w-1.5 rounded-full bg-rose-500 shrink-0";
      qTxt.textContent = "DPDP Consent OFF";
    }
  }

  function sendConfigUpdate() {
    const cfg = getComplianceConfig();
    updateConsentUI(cfg.consent_granted);
    if (callActive) {
      sendWsJson({ type: "update_config", config: cfg });
    }
  }

  function updateSafetyBanner(state) {
    const banner = $("safetyBanner");
    const icon = $("bannerIcon");
    const title = $("bannerTitle");
    const emotionPill = $("bannerEmotionPill");
    const lockPill = $("bannerLockPill");
    const confirmBtn = $("btnConfirmCrm");
    const undoBtn = $("btnUndoLatch");
    const directive = $("bannerDirective");

    const ruleId = state.rule_id || "R-NORMAL";
    const codes = Array.isArray(state.reason_codes) ? state.reason_codes : [ruleId];
    const primaryTrigger = codes.find((c) => c !== "R-CONSENT" && c !== "R-HOURS") || ruleId;

    const crmPill = $("bannerCrmPill");
    if (crmPill) {
      const sum = state.crm_policy_summary || {};
      const stageTxt = state.crm_action || sum.dpd_band || `DPD ${$("selectDpd")?.value || 60}`;
      crmPill.textContent = stageTxt;
    }

    if (state.latched) {
      emotionPill.textContent = primaryTrigger || "R-DISTRESS";
    } else if (state.abstain || state.is_voiced === false || state.abstained) {
      emotionPill.textContent = state.consent_halted
        ? "DPDP Consent Off"
        : (state.abstained ? "Low SNR (Abstain)" : "Silence (VAD Abstain)");
    } else {
      emotionPill.textContent = state.dominant_emotion || state.top_class || state.emotion_used || "Standby";
    }
    directive.textContent = state.agent_directive || "";

    const showConfirm = Boolean(state.crm_spec && !state.crm_confirmed);
    if (confirmBtn) {
      if (showConfirm) {
        confirmBtn.classList.remove("hidden");
        confirmBtn.textContent = state.crm_spec?.code === "SURFACE_POLICY_APPROVED_HARDSHIP_OPTIONS"
          ? "Confirm Hardship"
          : "Confirm CRM";
      } else {
        confirmBtn.classList.add("hidden");
      }
    }

    if (state.consent_halted || ruleId === "R-CONSENT") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-amber-500/40 bg-amber-500/10 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-amber-400 shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-amber-300 uppercase truncate";
      title.textContent = state.latched
        ? `HALTED: DPDP CONSENT WITHDRAWN (${primaryTrigger} PRESERVED)`
        : "HALTED: DPDP CONSENT WITHDRAWN (R-CONSENT)";
      lockPill.classList.add("hidden");
      undoBtn.classList.toggle("hidden", !state.latched);
      directive.className = "mt-1 text-xs text-amber-100/80 leading-snug truncate";
    } else if (ruleId === "R-HOURS" || state.gate_action === "BLOCK_OUTSIDE_CALLING_WINDOW") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-amber-500/40 bg-amber-500/10 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-amber-400 shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-amber-300 uppercase truncate";
      title.textContent = "BLOCKED: OUTSIDE RBI CALLING WINDOW (R-HOURS)";
      lockPill.classList.add("hidden");
      undoBtn.classList.toggle("hidden", !state.latched);
      directive.className = "mt-1 text-xs text-amber-100/80 leading-snug truncate";
    } else if (state.latched && (primaryTrigger === "R-PERSISTENT-UNCERTAINTY" || primaryTrigger === "R-CORRUPT-STATE")) {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-amber-500/50 bg-amber-500/15 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-amber-400 shrink-0";
      title.className = "text-xs font-bold tracking-wide text-amber-200 uppercase truncate";
      title.textContent = primaryTrigger === "R-PERSISTENT-UNCERTAINTY"
        ? "HANDOFF: LOW-SNR AUDIO QA (R-PERSISTENT-UNCERTAINTY · NO ACCOUNT LOCK)"
        : "HANDOFF: TELEMETRY FALLBACK (R-CORRUPT-STATE · NO ACCOUNT LOCK)";
      lockPill.textContent = state.queue_tier || "TIER2_QA";
      lockPill.className = "px-2 py-0.5 rounded bg-amber-500/25 text-amber-200 font-mono text-[11px] font-semibold";
      undoBtn.classList.remove("hidden");
      directive.className = "mt-1 text-xs text-amber-100/85 leading-snug truncate";
    } else if (state.latched && primaryTrigger === "R-DEESCALATION-FAILED") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-orange-500/60 bg-orange-600/25 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-orange-400 animate-pulse shrink-0";
      title.className = "text-xs font-bold tracking-wide text-orange-200 uppercase truncate";
      title.textContent = "ESCALATED: SUPERVISOR WARM TRANSFER (R-DEESCALATION-FAILED · NO ACCOUNT LOCK)";
      lockPill.textContent = state.queue_tier || "TIER1_SUPERVISOR";
      lockPill.className = "px-2 py-0.5 rounded bg-orange-500/30 text-orange-100 font-mono text-[11px] font-semibold";
      undoBtn.classList.remove("hidden");
      directive.className = "mt-1 text-xs text-orange-100/85 leading-snug truncate";
    } else if (state.latched) {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-rose-500 bg-rose-600/90 text-white transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-white animate-ping shrink-0";
      title.className = "text-xs font-bold tracking-wide text-white uppercase truncate";
      title.textContent = `HARD STOP: ${primaryTrigger || "R-DISTRESS"} LATCHED — PAYMENT DEMANDS BLOCKED`;
      if (state.account_locked) {
        lockPill.textContent = state.lock_duration_label && state.lock_duration_label !== "None"
          ? state.lock_duration_label
          : "LOCKED";
        lockPill.className = "px-2 py-0.5 rounded bg-black/35 text-white font-mono text-[11px] font-semibold";
      } else {
        lockPill.classList.add("hidden");
      }
      undoBtn.classList.remove("hidden");
      directive.className = "mt-1 text-xs text-rose-100 leading-snug truncate";
    } else if (ruleId === "R-DISTRESS-CANDIDATE") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-rose-500/40 bg-rose-500/10 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-rose-400 animate-pulse shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-rose-300 uppercase truncate";
      title.textContent = "CAUTION: ELEVATED DISTRESS CANDIDATE — SLOW PACE & EMPATHISE";
      lockPill.classList.add("hidden");
      undoBtn.classList.add("hidden");
      directive.className = "mt-1 text-xs text-rose-200/85 leading-snug truncate";
    } else if (ruleId === "R-HARDSHIP" || state.gate_action === "offer a restructuring option") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-indigo-500/40 bg-indigo-500/10 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-indigo-400 shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-indigo-300 uppercase truncate";
      title.textContent = "HARDSHIP SIGNAL (R-HARDSHIP) — OFFER RESTRUCTURING / SUPPORT";
      lockPill.classList.add("hidden");
      undoBtn.classList.add("hidden");
      directive.className = "mt-1 text-xs text-indigo-200/85 leading-snug truncate";
    } else if (ruleId === "R-ELEVATED") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-amber-500/35 bg-amber-500/10 transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-amber-400 shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-amber-300 uppercase truncate";
      title.textContent = "ELEVATED STRESS / ANGER (R-ELEVATED) — DE-ESCALATE CALMLY";
      lockPill.classList.add("hidden");
      undoBtn.classList.add("hidden");
      directive.className = "mt-1 text-xs text-amber-200/85 leading-snug truncate";
    } else if (ruleId === "R-UNCERTAIN-AUDIO") {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-amber-500/30 bg-amber-500/[0.07] transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-amber-400 shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-amber-300 uppercase truncate";
      title.textContent = "LOW AUDIO CLARITY (R-UNCERTAIN-AUDIO) — VERIFY WITH BORROWER";
      lockPill.classList.add("hidden");
      undoBtn.classList.add("hidden");
      directive.className = "mt-1 text-xs text-zinc-300 leading-snug truncate";
    } else {
      banner.className = "shrink-0 rounded-lg px-4 py-3 border border-emerald-500/25 bg-emerald-500/[0.06] transition-colors duration-200";
      icon.className = "h-2 w-2 rounded-full bg-emerald-400 shrink-0";
      title.className = "text-xs font-semibold tracking-wide text-emerald-300 uppercase truncate";
      title.textContent = "COLLECTIONS ACTIVE";
      lockPill.classList.add("hidden");
      undoBtn.classList.add("hidden");
      directive.className = "mt-1 text-xs text-zinc-400 leading-snug truncate";
    }
  }

  function updateTelemetryFromTick(tick) {
    $("pillEqLatency").textContent = `${Number(tick.latency_ms || 0).toFixed(0)}ms`;
    $("tickCounter").textContent = `t = ${Math.round(tick.tick_sec || 0)}s`;

    avLabels.push(`${Math.round(tick.tick_sec || 0)}s`);
    arousalData.push(tick.arousal ?? 0);
    valenceData.push(tick.valence ?? 0);
    if (avLabels.length > 30) {
      avLabels.shift();
      arousalData.shift();
      valenceData.shift();
    }
    avChart.update("none");

    const probs = tick.probs || null;
    const isAbstain = tick.abstain === true || tick.is_voiced === false || tick.abstained === true || !probs;
    const barsEl = $("emotionBars");
    const vadDot = $("vadStatusDot");
    const vadText = $("vadStatusText");

    if (isAbstain) {
      barsEl.classList.add("opacity-45");
      if (vadDot && vadText) {
        vadDot.className = "h-1.5 w-1.5 rounded-full bg-zinc-500";
        vadText.textContent = tick.consent_halted
          ? "Paused · DPDP Consent Off"
          : (tick.abstained ? "Low SNR · Audio Abstain" : "Listening · Silence (VAD Abstain)");
      }
      if (!hasVoicedEmotion) {
        EMOTIONS.forEach((e) => {
          $(`probVal_${e.key}`).textContent = "--";
          $(`probBar_${e.key}`).style.width = "0%";
        });
      }
    } else {
      hasVoicedEmotion = true;
      barsEl.classList.remove("opacity-45");
      if (vadDot && vadText) {
        vadDot.className = "h-1.5 w-1.5 rounded-full bg-emerald-400";
        vadText.textContent = "Voiced Speech · Live Affect";
      }
      EMOTIONS.forEach((e) => {
        const pct = Math.max(0, Math.min(100, (probs[e.key] || 0) * 100));
        $(`probVal_${e.key}`).textContent = `${pct.toFixed(1)}%`;
        $(`probBar_${e.key}`).style.width = `${pct.toFixed(1)}%`;
      });
    }
    const dPct = Math.max(0, Math.min(100, (tick.distress_prob || 0) * 100));
    $("distressProbText").textContent = `${dPct.toFixed(1)}%`;

    updateSafetyBanner(tick);
  }

  function appendChatMessage(role, text, meta = {}) {
    const feed = $("chatFeed");
    if (feed.children.length === 1 && feed.firstElementChild.textContent.includes("Start Call")) {
      feed.innerHTML = "";
    }

    const wrap = document.createElement("div");
    wrap.className = role === "user" ? "flex justify-end" : "flex justify-start";
    const langPill = meta.lang
      ? `<span class="px-1.5 py-0.5 rounded bg-white/[0.06] font-mono text-[10px] text-zinc-300 uppercase">${/^hi/i.test(meta.lang) ? "HI" : "EN"}</span>`
      : "";

    if (role === "user") {
      wrap.innerHTML = `
        <div class="max-w-[78%] rounded-lg bg-zinc-800/80 border border-white/[0.08] px-3.5 py-2.5 text-xs text-zinc-100">
          <div class="flex items-center gap-2 mb-1">
            <span class="font-medium text-zinc-300">Borrower</span>
            ${langPill}
            ${meta.emotion ? `<span class="px-1.5 py-0.5 rounded bg-black/30 font-mono text-[10px] text-zinc-400">${escapeHtml(meta.emotion)}</span>` : ""}
          </div>
          <p class="leading-relaxed">${escapeHtml(text || "(Audio utterance)")}</p>
        </div>`;
    } else {
      const t = meta.timings || {};
      const cardCls = meta.latched
        ? "border-rose-500/40 bg-rose-500/[0.08]"
        : "border-white/[0.08] bg-[#16161a]";

      const card = document.createElement("div");
      card.className = `max-w-[82%] rounded-lg border ${cardCls} px-3.5 py-2.5 text-xs text-zinc-100`;
      card.innerHTML = `
        <div class="flex items-center gap-2 mb-1">
          <span class="font-medium ${meta.latched ? "text-rose-300" : "text-emerald-400"}">Agent</span>
          ${langPill}
          <span class="px-1.5 py-0.5 rounded bg-black/30 font-mono text-[10px] text-zinc-400 uppercase">${escapeHtml(meta.provider || "fallback")}</span>
          ${meta.interrupted ? `<span class="px-1.5 py-0.5 rounded bg-rose-600 text-[10px] text-white font-semibold">LATCH OVERRIDE</span>` : ""}
        </div>
        <p class="leading-relaxed text-zinc-100 mb-2">${escapeHtml(text)}</p>
        <div class="flex items-center gap-2 text-[10px] font-mono text-zinc-500 pt-1 border-t border-white/[0.06]">
          <span>STT ${Math.round(t.stt_ms || 0)}ms</span>
          <span>&middot; LLM ${Math.round(t.llm_ms || 0)}ms</span>
          <span>&middot; TTS ${Math.round(t.tts_ms || 0)}ms</span>
          <span class="text-zinc-300">&middot; ${Math.round(t.total_ms || 0)}ms</span>
        </div>`;

      const replayBtn = document.createElement("button");
      replayBtn.className = "ml-auto text-[10px] text-zinc-400 hover:text-zinc-200 underline";
      replayBtn.textContent = "Replay";
      replayBtn.onclick = () => playAgentAudio(meta.audio_b64, meta.audio_mime, text, meta.lang);
      card.querySelector(".flex.items-center.gap-2.mb-1").appendChild(replayBtn);

      wrap.appendChild(card);
    }

    feed.appendChild(wrap);
    feed.scrollTop = feed.scrollHeight;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function restoreMicTrack() {
    isPlayingClip = false;
    if (!micStream) return;
    micStream.getAudioTracks().forEach((t) => {
      t.enabled = true;
    });
  }

  function setMicTracksEnabled(enabled) {
    if (!micStream) return;
    micStream.getAudioTracks().forEach((t) => {
      t.enabled = Boolean(enabled);
    });
  }

  // Cleanly stop/release backup clip audio (only on new clip, endCall, or latch_reset)
  function stopRecordingPlayback() {
    pendingAgentReply = null;
    if (clipAudio) {
      clipAudio.onended = null;
      clipAudio.onerror = null;
      if (!clipAudio.paused) {
        clipAudio.pause();
      }
      clipAudio = null;
    }
    if (clipObjectUrl) {
      URL.revokeObjectURL(clipObjectUrl);
      clipObjectUrl = null;
    }
    const wasPlaying = isPlayingClip;
    restoreMicTrack();
    if (wasPlaying && callActive && !isAgentSpeaking) {
      setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
    }
  }

  // Hard Zero-Echo Gate Audio Playback
  function stopAgentPlayback() {
    playbackGen += 1;
    if (finishTimer) {
      clearTimeout(finishTimer);
      finishTimer = null;
    }
    if (currentAudioEl) {
      currentAudioEl.onended = null;
      currentAudioEl.onerror = null;
      currentAudioEl.pause();
      currentAudioEl = null;
    }
    if (speakTimer) {
      clearTimeout(speakTimer);
      speakTimer = null;
    }
    if (window.speechSynthesis) {
      activeUtterance = null;
      window.speechSynthesis.cancel();
    }
    if (isAgentSpeaking) {
      isAgentSpeaking = false;
      sendWsJson({ type: "agent_speaking", active: false });
    }
  }

  function speakText(text, lang, onFinish) {
    if (!window.speechSynthesis || !text) {
      if (onFinish) onFinish();
      return;
    }
    if (speakTimer) {
      clearTimeout(speakTimer);
      speakTimer = null;
    }
    const hasDevanagari = /[\u0900-\u097F]/.test(String(text || ""));
    const isHindi = hasDevanagari || (typeof lang === "string" && lang.toLowerCase().startsWith("hi"));
    const utter = new SpeechSynthesisUtterance(text);
    const matchedVoice = resolvePreferredSpeechVoice(lang, text);
    if (matchedVoice) {
      utter.voice = matchedVoice;
    }
    utter.lang = matchedVoice ? matchedVoice.lang : (isHindi ? "hi-IN" : "en-US");
    utter.rate = 1.04;
    activeUtterance = utter;
    utter.onend = () => {
      activeUtterance = null;
      if (onFinish) onFinish();
    };
    utter.onerror = () => {
      activeUtterance = null;
      if (onFinish) onFinish();
    };
    console.log("[TTS]", isHindi ? "HI" : "EN", matchedVoice?.name || "default");
    if (window.speechSynthesis.speaking || window.speechSynthesis.pending) {
      window.speechSynthesis.cancel();
      speakTimer = setTimeout(() => {
        speakTimer = null;
        if (activeUtterance === utter) {
          window.speechSynthesis.resume();
          window.speechSynthesis.speak(utter);
        }
      }, 80);
    } else {
      window.speechSynthesis.resume();
      window.speechSynthesis.speak(utter);
    }
  }

  function playAgentAudio(audioB64, audioMime, fallbackText, lang = "en-IN") {
    if (agentMuted) {
      stopAgentPlayback();
      return;
    }
    stopRecordingPlayback();
    stopAgentPlayback();
    const myGen = playbackGen;
    isAgentSpeaking = true;
    sendWsJson({ type: "agent_speaking", active: true });
    setLiveState("Agent Speaking", "bg-sky-400");

    let finished = false;
    const finishPlayback = () => {
      if (finished || myGen !== playbackGen) return;
      finished = true;
      finishTimer = setTimeout(() => {
        finishTimer = null;
        if (myGen !== playbackGen) return;
        isAgentSpeaking = false;
        sendWsJson({ type: "agent_speaking", active: false });
        if (callActive && !isPlayingClip) {
          setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
        }
      }, 250);
    };

    if (audioB64) {
      const mime = audioMime || "audio/wav";
      const audio = new Audio(`data:${mime};base64,${audioB64}`);
      currentAudioEl = audio;
      audio.onended = finishPlayback;
      audio.onerror = finishPlayback;
      audio.play().catch(() => finishPlayback());
    } else if (window.speechSynthesis && fallbackText) {
      speakText(fallbackText, lang, finishPlayback);
    } else {
      finishPlayback();
    }
  }

  // Anti-aliased boxcar/linear resampler (used for standalone clip WAV export)
  function resampleTo16kInt16(floatSamples, inputSampleRate) {
    if (!floatSamples || !floatSamples.length) return new Int16Array(0);
    const ratio = inputSampleRate / TARGET_SR;
    const outLen = Math.floor(floatSamples.length / ratio);
    const out = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      let val;
      if (ratio >= 1.5) {
        const start = Math.floor(i * ratio);
        const end = Math.min(floatSamples.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
        let sum = 0;
        for (let k = start; k < end; k++) sum += floatSamples[k];
        val = sum / (end - start);
      } else {
        const srcIdx = i * ratio;
        const idx0 = Math.floor(srcIdx);
        const idx1 = Math.min(idx0 + 1, floatSamples.length - 1);
        const frac = srcIdx - idx0;
        val = floatSamples[idx0] * (1 - frac) + floatSamples[idx1] * frac;
      }
      const clamped = Math.max(-1, Math.min(1, val));
      out[i] = clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
    }
    return out;
  }

  // Continuous zero-drop fractional-phase stream resampler across 128-sample AudioWorklet frames
  function resampleStreamChunkTo16kInt16(floatSamples, inputSampleRate) {
    if (!floatSamples || !floatSamples.length) return new Int16Array(0);
    const merged = new Float32Array(micRawBuf.length + floatSamples.length);
    merged.set(micRawBuf, 0);
    merged.set(floatSamples, micRawBuf.length);

    const ratio = inputSampleRate / TARGET_SR;
    const outList = [];
    let pos = micPhase;
    while (pos + ratio <= merged.length) {
      let val;
      if (ratio >= 1.5) {
        const start = Math.floor(pos);
        const end = Math.min(merged.length, Math.max(start + 1, Math.floor(pos + ratio)));
        let sum = 0;
        for (let k = start; k < end; k++) sum += merged[k];
        val = sum / (end - start);
      } else {
        const idx0 = Math.floor(pos);
        const idx1 = Math.min(idx0 + 1, merged.length - 1);
        const frac = pos - idx0;
        val = merged[idx0] * (1 - frac) + merged[idx1] * frac;
      }
      const clamped = Math.max(-1, Math.min(1, val));
      outList.push(clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767));
      pos += ratio;
    }

    const consumed = Math.floor(pos);
    micRawBuf = consumed < merged.length ? merged.slice(consumed) : new Float32Array(0);
    micPhase = pos - consumed;
    return Int16Array.from(outList);
  }

  function handleMicSamples(floatSamples, inputSr) {
    if (!callActive || isAgentSpeaking || isPlayingClip) return;
    if (pttMode && !pttHeld) return;

    const i16 = resampleStreamChunkTo16kInt16(floatSamples, inputSr);
    for (let i = 0; i < i16.length; i++) {
      pcmQueue.push(i16[i]);
    }
    while (pcmQueue.length >= CHUNK_SAMPLES) {
      const chunk = new Int16Array(pcmQueue.splice(0, CHUNK_SAMPLES));
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(chunk.buffer);
      }
    }
  }

  function startWaveformDraw() {
    const canvas = $("micWaveform");
    const ctx = canvas.getContext("2d");
    const data = new Uint8Array(analyserNode.fftSize);

    const draw = () => {
      if (!analyserNode) return;
      animFrameId = requestAnimationFrame(draw);
      analyserNode.getByteTimeDomainData(data);
      ctx.fillStyle = "#09090b";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.lineWidth = 1.5;
      ctx.strokeStyle = isAgentSpeaking || isPlayingClip
        ? "#38bdf8"
        : (pttMode && !pttHeld ? "#3f3f46" : "#34d399");
      ctx.beginPath();
      const sliceWidth = canvas.width / data.length;
      let x = 0;
      for (let i = 0; i < data.length; i++) {
        const v = data[i] / 128.0;
        const y = (v * canvas.height) / 2;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.lineTo(canvas.width, canvas.height / 2);
      ctx.stroke();
    };
    draw();
  }

  async function startMicrophone() {
    if (!window.isSecureContext) {
      setLiveState("Use 127.0.0.1 or localhost for Mic", "bg-rose-500");
      throw new Error("Microphone requires Secure Context (open http://127.0.0.1:8000 or http://localhost:8000, not 0.0.0.0 or LAN IP)");
    }
    const selEl = $("selectMicDevice");
    const savedId = localStorage.getItem("eqlizer_mic_device_id") || "";
    const chosenId = (selEl && selEl.value) ? selEl.value : savedId;
    const audioConstraints = {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: false,
    };
    if (chosenId) {
      audioConstraints.deviceId = { exact: chosenId };
    }
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    } catch (err) {
      if (chosenId) {
        // Fallback to default device if saved deviceId is no longer connected
        localStorage.removeItem("eqlizer_mic_device_id");
        micStream = await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false },
        });
      } else {
        throw err;
      }
    }
    await refreshMicDevices();
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state !== "running") {
      await audioCtx.resume();
    }
    const source = audioCtx.createMediaStreamSource(micStream);
    analyserNode = audioCtx.createAnalyser();
    analyserNode.fftSize = 512;
    source.connect(analyserNode);

    silentGainNode = audioCtx.createGain();
    silentGainNode.gain.value = 0;
    silentGainNode.connect(audioCtx.destination);

    let usedWorklet = false;
    if (audioCtx.audioWorklet) {
      const workletCode = `
        class MicForwarder extends AudioWorkletProcessor {
          process(inputs) {
            const ch = inputs[0]?.[0];
            if (ch) this.port.postMessage(ch);
            return true;
          }
        }
        registerProcessor("mic-forwarder", MicForwarder);
      `;
      const blobUrl = URL.createObjectURL(new Blob([workletCode], { type: "application/javascript" }));
      try {
        await audioCtx.audioWorklet.addModule(blobUrl);
        workletNode = new AudioWorkletNode(audioCtx, "mic-forwarder");
        workletNode.port.onmessage = (ev) => handleMicSamples(ev.data, audioCtx.sampleRate);
        source.connect(workletNode);
        workletNode.connect(silentGainNode);
        usedWorklet = true;
      } catch (wErr) {
        console.warn("[MIC] AudioWorklet fallback to ScriptProcessor:", wErr);
      } finally {
        URL.revokeObjectURL(blobUrl);
      }
    }
    if (!usedWorklet) {
      scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
      scriptNode.onaudioprocess = (ev) => {
        handleMicSamples(ev.inputBuffer.getChannelData(0), audioCtx.sampleRate);
      };
      source.connect(scriptNode);
      scriptNode.connect(silentGainNode);
    }

    $("micBadge").textContent = "16K";
    $("micBadge").className = "text-[10px] font-mono px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 shrink-0";
    startWaveformDraw();
  }

  function stopMicrophone() {
    if (animFrameId) cancelAnimationFrame(animFrameId);
    animFrameId = null;
    if (workletNode) { workletNode.disconnect(); workletNode = null; }
    if (scriptNode) { scriptNode.disconnect(); scriptNode = null; }
    if (silentGainNode) { silentGainNode.disconnect(); silentGainNode = null; }
    if (analyserNode) { analyserNode.disconnect(); analyserNode = null; }
    if (audioCtx) { audioCtx.close(); audioCtx = null; }
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    pcmQueue = [];
    micRawBuf = new Float32Array(0);
    micPhase = 0;
    $("micBadge").textContent = "IDLE";
    $("micBadge").className = "text-[10px] font-mono px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400 shrink-0";
  }

  // WebSocket & Call Lifecycle
  function connectWebSocket(options = {}) {
    suppressNextGreetingAudio = Boolean(options.skipGreetingPlayback);
    return new Promise((resolve, reject) => {
      sessionReadyResolve = resolve;
      sessionReadyReject = reject;
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      ws = new WebSocket(`${proto}//${location.host}/ws/call`);

      ws.onopen = () => {
        setWsStatus(true);
        sendWsJson({
          type: "start_session",
          enable_tts: true,
          config: getComplianceConfig(),
        });
      };

      ws.onerror = () => {
        if (sessionReadyReject) {
          const rej = sessionReadyReject;
          sessionReadyResolve = null;
          sessionReadyReject = null;
          rej(new Error("WebSocket connection failed"));
        }
      };

      ws.onclose = () => {
        setWsStatus(false);
        if (sessionReadyReject) {
          const rej = sessionReadyReject;
          sessionReadyResolve = null;
          sessionReadyReject = null;
          rej(new Error("WebSocket closed before session started"));
        }
        if (callActive) endCall();
      };

      ws.onmessage = (ev) => {
        let msg;
        try {
          msg = JSON.parse(ev.data);
        } catch (err) {
          console.warn("[WS] invalid JSON frame:", err);
          return;
        }
        if (msg.type === "session_started") {
          hasVoicedEmotion = false;
          updateSafetyBanner(msg.gate_state);
          if (msg.agent_reply) {
            $("pillEngine").textContent = (msg.agent_reply.provider || "fallback").toUpperCase();
            $("pillTts").textContent = (msg.agent_reply.tts_engine || "browser_speech").toUpperCase();
            $("pillTurnLatency").textContent = `${Math.round(msg.agent_reply.timings?.total_ms || 0)}ms`;
            appendChatMessage("assistant", msg.agent_reply.reply, msg.agent_reply);
            if (!suppressNextGreetingAudio && !isPlayingClip) {
              playAgentAudio(msg.agent_reply.audio_b64, msg.agent_reply.audio_mime, msg.agent_reply.reply, msg.agent_reply.lang);
            }
          }
          suppressNextGreetingAudio = false;
          refreshAuditLog();
          if (sessionReadyResolve) {
            const res = sessionReadyResolve;
            sessionReadyResolve = null;
            sessionReadyReject = null;
            res(msg);
          }
        } else if (msg.type === "recording_started") {
          hasVoicedEmotion = false;
          if (clipAudio) {
            clipAudio.addEventListener(
              "playing",
              () => {
                setLiveState(`Playing ${msg.filename || "clip"}`, "bg-amber-400");
                sendWsJson({ type: "recording_playing" });
              },
              { once: true }
            );
            clipAudio.play().catch(() => {
              restoreMicTrack();
              if (callActive && !isAgentSpeaking) {
                setLiveState(`Streaming ${msg.filename || "clip"} (Audio Muted)`, "bg-amber-400");
              }
              sendWsJson({ type: "recording_playing" });
            });
          } else {
            sendWsJson({ type: "recording_playing" });
          }
        } else if (msg.type === "recording_ended") {
          if (!clipAudio || clipAudio.paused || clipAudio.ended) {
            const queued = pendingAgentReply;
            pendingAgentReply = null;
            restoreMicTrack();
            if (queued && !agentMuted) {
              playAgentAudio(queued.audio_b64, queued.audio_mime, queued.reply, queued.lang);
            } else if (callActive && !isAgentSpeaking) {
              setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
            }
          }
        } else if (msg.type === "tick") {
          updateTelemetryFromTick(msg.tick);
        } else if (msg.type === "safety_latch") {
          stopAgentPlayback();
          updateSafetyBanner(msg.tick);
          refreshAuditLog();
        } else if (msg.type === "config_updated") {
          updateSafetyBanner(msg.gate_state);
        } else if (msg.type === "crm_confirmed") {
          if (msg.gate_state) updateSafetyBanner(msg.gate_state);
          refreshAuditLog();
        } else if (msg.type === "latch_reset") {
          stopRecordingPlayback();
          stopAgentPlayback();
          resetTelemetryUI();
          updateSafetyBanner(msg.gate_state);
          refreshAuditLog();
          setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
        } else if (msg.type === "error") {
          console.warn("[WS error]", msg.detail);
          setLiveState(`Error: ${msg.detail || "Unknown"}`, "bg-rose-500");
        } else if (msg.type === "agent_reply") {
          $("pillEngine").textContent = (msg.provider || "fallback").toUpperCase();
          $("pillTts").textContent = (msg.tts_engine || "browser_speech").toUpperCase();
          $("pillTurnLatency").textContent = `${Math.round(msg.timings?.total_ms || 0)}ms`;
          if (msg.transcript) {
            appendChatMessage("user", msg.transcript, { emotion: msg.emotion_used, lang: msg.lang });
          }
          appendChatMessage("assistant", msg.reply, {
            provider: msg.provider,
            timings: msg.timings,
            audio_b64: msg.audio_b64,
            audio_mime: msg.audio_mime,
            latched: msg.latched,
            interrupted: msg.interrupted_by_latch,
            lang: msg.lang,
          });
          if (isPlayingClip) {
            pendingAgentReply = msg;
          } else {
            playAgentAudio(msg.audio_b64, msg.audio_mime, msg.reply, msg.lang);
          }
        }
      };
    });
  }

  async function startCall(options = {}) {
    restoreMicTrack();
    resetTelemetryUI();
    try {
      await startMicrophone();
      if (audioCtx && audioCtx.state !== "running") {
        await audioCtx.resume();
      }
      const micTrack = micStream?.getAudioTracks?.()[0];
      console.log("[MIC] started", { state: audioCtx?.state, enabled: micTrack?.enabled, label: micTrack?.label });
    } catch (err) {
      console.warn("Mic unavailable:", err.message);
    }
    callActive = true;
    $("btnCallToggle").textContent = "End Call";
    $("btnCallToggle").className = "px-3 lg:px-4 py-1.5 rounded-md bg-rose-600 hover:bg-rose-500 text-white text-[11px] lg:text-xs font-semibold transition whitespace-nowrap";
    $("btnForceTurn").disabled = false;
    $("btnBargeIn").disabled = false;
    setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
    await connectWebSocket(options);
  }

  function endCall() {
    callActive = false;
    suppressNextGreetingAudio = false;
    restoreMicTrack();
    stopRecordingPlayback();
    stopAgentPlayback();
    stopMicrophone();
    if (ws) {
      ws.close();
      ws = null;
    }
    $("btnCallToggle").textContent = "Start Call";
    $("btnCallToggle").className = "px-3 lg:px-4 py-1.5 rounded-md bg-zinc-100 hover:bg-white text-zinc-950 text-[11px] lg:text-xs font-semibold transition whitespace-nowrap";
    $("btnForceTurn").disabled = true;
    $("btnBargeIn").disabled = true;
    setLiveState("Standby", "bg-zinc-600");
  }

  // REST helpers
  async function refreshMicDevices() {
    const sel = $("selectMicDevice");
    if (!sel || !navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      const mics = devs.filter((d) => d.kind === "audioinput");
      const activeTrack = micStream?.getAudioTracks?.()[0];
      const activeId = activeTrack?.getSettings?.().deviceId || localStorage.getItem("eqlizer_mic_device_id") || "";
      let html = `<option value="">Default Mic</option>`;
      mics.forEach((m, idx) => {
        const label = m.label || `Microphone ${idx + 1}`;
        html += `<option value="${escapeHtml(m.deviceId)}">${escapeHtml(label)}</option>`;
      });
      sel.innerHTML = html;
      if (activeId && mics.some((m) => m.deviceId === activeId)) {
        sel.value = activeId;
      }
    } catch (e) {
      console.warn("[MIC] enumerateDevices failed:", e);
    }
  }

  async function loadHealth() {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const data = await res.json();
    $("pillEngine").textContent = (data.active_llm_provider || "policy_fallback").toUpperCase();
    $("pillTts").textContent = (data.tts_engine || "browser_speech").toUpperCase();
    if (data.model_version && $("pillVersion")) {
      $("pillVersion").textContent = String(data.model_version).replace(/^eqlizer-/i, "");
    }
    if (data.operating_point && $("pillGatePoint")) {
      const op = data.operating_point;
      $("pillGatePoint").textContent = `tau=${op.tau_distress} \u00b7 k/n=${op.k_hits}/${op.n_window}`;
    }
  }

  function populateClipEmotionFilter(sourceFilter, langFilter) {
    const emoSel = $("selectClipEmotion");
    if (!emoSel) return;
    const prev = emoSel.value || "all";
    const emos = new Set();
    allRecordings.forEach((r) => {
      if (sourceFilter !== "all" && r.source !== sourceFilter) return;
      if (langFilter !== "all" && (r.language || "EN") !== langFilter) return;
      if (r.emotion) emos.add(r.emotion);
    });
    const sorted = Array.from(emos).sort();
    let html = `<option value="all">All States</option>`;
    sorted.forEach((e) => {
      html += `<option value="${escapeHtml(e)}">${escapeHtml(e)}</option>`;
    });
    emoSel.innerHTML = html;
    emoSel.value = sorted.includes(prev) ? prev : "all";
  }

  function renderRecordingsDropdown(selectSource = null, selectFilename = null) {
    const srcSel = $("selectClipSource");
    const langSel = $("selectClipLang");
    const emoSel = $("selectClipEmotion");
    const sel = $("selectRecording");
    const metaBadge = $("clipMetaBadge");
    if (!sel) return;

    const sourceFilter = srcSel ? srcSel.value : "all";
    const langFilter = langSel ? langSel.value : "all";
    const emoFilter = emoSel ? emoSel.value : "all";

    const filtered = allRecordings.filter((r) => {
      if (sourceFilter !== "all" && r.source !== sourceFilter) return false;
      if (langFilter !== "all" && (r.language || "EN") !== langFilter) return false;
      if (emoFilter !== "all" && (r.emotion || "") !== emoFilter) return false;
      return true;
    });

    // Cap giant dropdown rendering for responsiveness while still covering all speakers/emotions
    const maxRender = sourceFilter === "all" ? 250 : 400;
    const sliced = filtered.slice(0, maxRender);
    const groups = {};
    const groupTitles = {
      indian_local: "Consented Indian Set (EN + HI)",
      iitkgp_test: "Held-Out IITKGP-SEHSC Hindi Test",
      en_test: "Held-Out EN Test (CREMA-D + RAVDESS)",
      demo_wav: "Pre-Encoded Demo WAVs",
      custom: "Custom / Uploaded Clips",
    };

    sliced.forEach((r) => {
      const grp = r.source === "indian_local" && r.speaker
        ? `indian_local|${r.speaker}`
        : (r.source === "iitkgp_test" && r.speaker
          ? `iitkgp_test|${r.speaker}`
          : r.source);
      if (!groups[grp]) groups[grp] = [];
      groups[grp].push(r);
    });

    let html = "";
    Object.keys(groups).forEach((gKey) => {
      const items = groups[gKey];
      const [src, spk] = gKey.split("|");
      const label = spk
        ? `${groupTitles[src] || src} \u2022 ${spk}`
        : (groupTitles[src] || src);
      html += `<optgroup label="${escapeHtml(label)}">`;
      html += items
        .map((r) => `<option value="${escapeHtml(r.source)}|${escapeHtml(r.filename)}">${escapeHtml(r.label || r.filename)}</option>`)
        .join("");
      html += `</optgroup>`;
    });

    sel.innerHTML = html || `<option value="">No recordings match filter</option>`;
    if (selectSource && selectFilename) {
      sel.value = `${selectSource}|${selectFilename}`;
    }
    if (metaBadge) {
      const shownTxt = filtered.length > sliced.length
        ? `${sliced.length} of ${filtered.length} clips shown`
        : `${filtered.length} clips matching filter`;
      metaBadge.textContent = shownTxt;
    }
  }

  async function loadRecordings(selectFilename = null, selectSource = "custom") {
    const res = await fetch("/api/recordings");
    if (!res.ok) return;
    const { recordings } = await res.json();
    allRecordings = Array.isArray(recordings) ? recordings : [];
    const srcSel = $("selectClipSource");
    if (srcSel) {
      if (selectFilename && selectSource) {
        srcSel.value = selectSource;
        if ($("selectClipLang")) $("selectClipLang").value = "all";
        if ($("selectClipEmotion")) $("selectClipEmotion").value = "all";
      } else if (!allRecordings.some((r) => r.source === srcSel.value)) {
        srcSel.value = allRecordings.some((r) => r.source === "demo_wav") ? "demo_wav" : "all";
      }
    }
    const sourceFilter = srcSel ? srcSel.value : "all";
    const langFilter = $("selectClipLang")?.value || "all";
    populateClipEmotionFilter(sourceFilter, langFilter);
    renderRecordingsDropdown(selectSource, selectFilename);
  }

  async function refreshAuditLog() {
    const res = await fetch("/api/audit_log");
    if (!res.ok) return;
    const data = await res.json();
    const list = $("auditLocksList");
    const locks = data.locked_accounts || [];
    if (!locks.length) {
      list.innerHTML = `<div class="text-zinc-500 text-xs">No active account locks.</div>`;
      return;
    }
    list.innerHTML = locks
      .map((l) => {
        const active = l.is_active !== false && !l.resolved_by_supervisor;
        const modeLabel = l.lock_mode || "SOFT_BOT_SUPPRESSION";
        const badgeCls = active
          ? (modeLabel.startsWith("CONFIRMED") ? "bg-rose-500/20 text-rose-300" : "bg-amber-500/20 text-amber-300")
          : "bg-zinc-800 text-zinc-400";
        const badgeTxt = active
          ? (modeLabel.startsWith("CONFIRMED") ? "CONFIRMED" : "SOFT LOCK")
          : "RESOLVED";
        return `
      <div class="p-2.5 rounded-md bg-[#09090b] border ${active ? "border-rose-500/30" : "border-white/[0.06] opacity-70"} flex items-center justify-between gap-2">
        <div class="min-w-0">
          <div class="font-mono font-medium ${active ? "text-rose-300" : "text-zinc-400"} truncate">${escapeHtml(l.borrower_token)}</div>
          <div class="text-[11px] text-zinc-500 truncate">${escapeHtml(l.reason_code)} &middot; ${escapeHtml(modeLabel)} &middot; ${new Date(l.locked_ts_utc * 1000).toLocaleTimeString()}</div>
        </div>
        <div class="flex items-center gap-1.5 shrink-0">
          <span class="px-1.5 py-0.5 rounded ${badgeCls} font-mono text-[10px] font-medium">${badgeTxt}</span>
          ${active ? `<button data-resolve-token="${escapeHtml(l.borrower_token)}" class="btn-resolve-lock px-1.5 py-0.5 rounded bg-white/[0.06] hover:bg-white/[0.12] text-[10px] text-zinc-300 transition">Resolve</button>` : ""}
        </div>
      </div>`;
      })
      .join("");
    list.querySelectorAll(".btn-resolve-lock").forEach((btn) => {
      btn.onclick = async () => {
        const token = btn.getAttribute("data-resolve-token");
        if (!token) return;
        await fetch(`/api/locks/resolve?borrower_token=${encodeURIComponent(token)}`, { method: "POST" });
        await refreshAuditLog();
      };
    });
  }

  // Event Listeners
  $("btnCallToggle").onclick = () => (callActive ? endCall() : startCall());

  $("btnModeHandsFree").onclick = () => {
    pttMode = false;
    $("btnModeHandsFree").className = "px-2.5 py-1 rounded bg-zinc-800 text-zinc-100 font-medium transition";
    $("btnModePtt").className = "px-2.5 py-1 rounded text-zinc-400 hover:text-zinc-200 font-medium transition";
    $("btnPttHold").classList.add("hidden");
  };

  $("btnModePtt").onclick = () => {
    pttMode = true;
    $("btnModePtt").className = "px-2.5 py-1 rounded bg-zinc-800 text-zinc-100 font-medium transition";
    $("btnModeHandsFree").className = "px-2.5 py-1 rounded text-zinc-400 hover:text-zinc-200 font-medium transition";
    $("btnPttHold").classList.remove("hidden");
  };

  const pttStart = () => {
    if (!pttMode || !callActive) return;
    pttHeld = true;
    $("btnPttHold").textContent = "Speaking...";
    $("btnPttHold").classList.add("bg-emerald-400");
  };
  const pttEnd = () => {
    if (!pttMode || !pttHeld) return;
    pttHeld = false;
    $("btnPttHold").textContent = "Hold Space";
    $("btnPttHold").classList.remove("bg-emerald-400");
    sendWsJson({ type: "force_turn_end" });
  };
  $("btnPttHold").onmousedown = pttStart;
  $("btnPttHold").onmouseup = pttEnd;
  $("btnPttHold").onmouseleave = pttEnd;
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space" && pttMode && callActive && !["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) {
      e.preventDefault();
      if (!e.repeat) pttStart();
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && pttMode && pttHeld) {
      e.preventDefault();
      pttEnd();
    }
  });

  $("btnForceTurn").onclick = () => {
    if (!agentMuted) sendWsJson({ type: "force_turn_end" });
  };
  $("btnBargeIn").onclick = () => {
    stopRecordingPlayback();
    stopAgentPlayback();
    sendWsJson({ type: "barge_in" });
    setLiveState("Listening (Barge-In)", "bg-emerald-400");
  };

  if ($("btnConfirmCrm")) {
    $("btnConfirmCrm").onclick = () => {
      if (callActive) {
        sendWsJson({ type: "confirm_crm", agent_id: "AGENT-CONSOLE" });
      }
    };
  }

  // Custom Noise & Backup Clip Popovers
  if ($("btnToggleNoise")) {
    $("btnToggleNoise").onclick = () => {
      $("clipsPopover")?.classList.add("hidden");
      $("noisePopover")?.classList.toggle("hidden");
    };
  }
  if ($("btnCloseNoise")) {
    $("btnCloseNoise").onclick = () => $("noisePopover")?.classList.add("hidden");
  }
  $("btnToggleClips").onclick = () => {
    $("noisePopover")?.classList.add("hidden");
    $("clipsPopover").classList.toggle("hidden");
  };
  $("btnCloseClips").onclick = () => $("clipsPopover").classList.add("hidden");

  if ($("selectClipSource")) {
    $("selectClipSource").onchange = () => {
      populateClipEmotionFilter($("selectClipSource").value, $("selectClipLang")?.value || "all");
      renderRecordingsDropdown();
    };
  }
  if ($("selectClipLang")) {
    $("selectClipLang").onchange = () => {
      populateClipEmotionFilter($("selectClipSource")?.value || "all", $("selectClipLang").value);
      renderRecordingsDropdown();
    };
  }
  if ($("selectClipEmotion")) {
    $("selectClipEmotion").onchange = () => renderRecordingsDropdown();
  }

  $("btnPlayRecording").onclick = async () => {
    const val = $("selectRecording").value;
    if (!val) return;
    $("clipsPopover").classList.add("hidden");
    const sep = val.indexOf("|");
    if (sep <= 0) return;
    const source = val.slice(0, sep);
    const filename = val.slice(sep + 1);
    if (!callActive) {
      try {
        await startCall({ skipGreetingPlayback: true });
      } catch (err) {
        console.warn("Could not start call for clip playback:", err);
        setLiveState("Connection failed", "bg-rose-500");
        return;
      }
    }

    stopRecordingPlayback();
    stopAgentPlayback();
    setLiveState(`Loading ${filename}`, "bg-amber-400");

    const g711 = Boolean($("chkNoiseG711")?.checked);
    const babble = Boolean($("chkNoiseBabble")?.checked);
    const babbleSnrDb = parseFloat($("sliderBabbleSnr")?.value || "10");
    const repeatShort = Boolean($("chkRepeatShort")?.checked);

    try {
      const qs = new URLSearchParams({
        g711: String(g711),
        babble: String(babble),
        babble_snr_db: String(babbleSnrDb),
        repeat_short: String(repeatShort),
      });
      const url = `/api/recordings/${encodeURIComponent(source)}/${encodeURIComponent(filename)}?${qs.toString()}`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      clipObjectUrl = URL.createObjectURL(blob);
      const audio = new Audio(clipObjectUrl);
      audio.preload = "auto";
      clipAudio = audio;

      await new Promise((resolve) => {
        if (audio.readyState >= 3) {
          resolve();
          return;
        }
        const done = () => {
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(done, 2500);
        audio.addEventListener("canplaythrough", done, { once: true });
        audio.addEventListener("canplay", done, { once: true });
        audio.addEventListener("loadeddata", done, { once: true });
        audio.addEventListener("error", done, { once: true });
        audio.load();
      });

      const finishClip = () => {
        restoreMicTrack();
        if (clipObjectUrl) {
          URL.revokeObjectURL(clipObjectUrl);
          clipObjectUrl = null;
        }
        clipAudio = null;
        const queued = pendingAgentReply;
        pendingAgentReply = null;
        if (queued && !agentMuted) {
          playAgentAudio(queued.audio_b64, queued.audio_mime, queued.reply, queued.lang);
        } else if (callActive && !isAgentSpeaking) {
          setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
        }
      };

      audio.onended = finishClip;
      audio.onerror = finishClip;
      isPlayingClip = true;
      setMicTracksEnabled(false);
      sendWsJson({
        type: "play_recording",
        source,
        filename,
        realtime: true,
        wait_for_audio: true,
        enable_tts: true,
        g711,
        babble,
        babble_snr_db: babbleSnrDb,
        repeat_short: repeatShort,
      });
    } catch (err) {
      console.warn("Clip preload failed:", err);
      restoreMicTrack();
      stopRecordingPlayback();
      if (callActive && !isAgentSpeaking) {
        setLiveState(pttMode ? "Push-to-Talk Ready" : "Listening", "bg-emerald-400");
      }
    }
  };

  $("inputUploadWav").onchange = async (ev) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/recordings/upload", { method: "POST", body: fd });
    if (res.ok) {
      const data = await res.json();
      await loadRecordings(data.filename);
    } else {
      alert("Upload failed. Please ensure a valid .wav file.");
    }
    ev.target.value = "";
  };

  // Compact 1-Click Record Clip -> 16 kHz WAV -> POST /api/recordings/upload
  let clipRecorder = null;
  let clipChunks = [];
  let clipRecordingActive = false;

  function encodeWav16k(samplesFloat, inputSr) {
    const pcm16 = resampleTo16kInt16(samplesFloat, inputSr);
    const buf = new ArrayBuffer(44 + pcm16.length * 2);
    const view = new DataView(buf);
    const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + pcm16.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, TARGET_SR, true);
    view.setUint32(28, TARGET_SR * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, pcm16.length * 2, true);
    for (let i = 0; i < pcm16.length; i++) view.setInt16(44 + i * 2, pcm16[i], true);
    return new Blob([buf], { type: "audio/wav" });
  }

  $("btnRecordClip").onclick = async () => {
    if (!clipRecordingActive) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false } });
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const src = ctx.createMediaStreamSource(stream);
        const proc = ctx.createScriptProcessor(4096, 1, 1);
        const muteGain = ctx.createGain();
        muteGain.gain.value = 0;
        clipChunks = [];
        proc.onaudioprocess = (e) => clipChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
        src.connect(proc);
        proc.connect(muteGain);
        muteGain.connect(ctx.destination);
        clipRecorder = { stream, ctx, src, proc, muteGain };
        clipRecordingActive = true;
        $("btnRecordClip").textContent = "Stop & Save";
        $("btnRecordClip").className = "py-1.5 px-2.5 rounded-md bg-rose-600 text-white text-xs font-semibold transition animate-pulse";
      } catch (err) {
        alert(`Mic error: ${err.message}`);
      }
    } else {
      clipRecordingActive = false;
      const { stream, ctx, src, proc, muteGain } = clipRecorder;
      const sr = ctx.sampleRate;
      proc.disconnect(); src.disconnect(); if (muteGain) muteGain.disconnect(); ctx.close();
      stream.getTracks().forEach((t) => t.stop());
      $("btnRecordClip").textContent = "Record Clip";
      $("btnRecordClip").className = "py-1.5 px-2.5 rounded-md border border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-xs font-medium text-rose-300 transition";

      const totalLen = clipChunks.reduce((a, b) => a + b.length, 0);
      const merged = new Float32Array(totalLen);
      let off = 0;
      for (const c of clipChunks) { merged.set(c, off); off += c.length; }
      const wavBlob = encodeWav16k(merged, sr);
      const clipName = prompt("Save clip as (.wav):", `custom_clip_${Date.now().toString().slice(-4)}.wav`);
      if (!clipName) return;
      const finalName = clipName.endsWith(".wav") ? clipName : `${clipName}.wav`;
      const fd = new FormData();
      fd.append("file", wavBlob, finalName);
      const res = await fetch("/api/recordings/upload", { method: "POST", body: fd });
      if (res.ok) {
        const data = await res.json();
        await loadRecordings(data.filename);
      }
    }
  };

  // Compliance Drawer
  const openDrawer = () => {
    $("drawerBackdrop").classList.remove("hidden");
    $("complianceDrawer").classList.remove("hidden");
  };
  const closeDrawer = () => {
    $("drawerBackdrop").classList.add("hidden");
    $("complianceDrawer").classList.add("hidden");
  };
  $("btnOpenDrawer").onclick = openDrawer;
  $("btnCloseDrawer").onclick = closeDrawer;
  $("drawerBackdrop").onclick = closeDrawer;

  $("btnQuickConsent").onclick = () => {
    $("toggleConsent").checked = !$("toggleConsent").checked;
    sendConfigUpdate();
  };

  $("btnAgentMute").onclick = () => {
    const nextMuted = !agentMuted;
    updateAgentMuteUI(nextMuted);
    if (nextMuted) stopAgentPlayback();
    if (callActive) {
      sendWsJson({ type: "update_config", config: { agent_muted: nextMuted } });
    }
  };

  $("sliderIstHour").oninput = (e) => {
    $("labelIstHour").textContent = e.target.value;
    sendConfigUpdate();
  };
  $("sliderSilenceMs").oninput = (e) => {
    $("labelSilenceMs").textContent = `${e.target.value} ms`;
    sendConfigUpdate();
  };
  $("toggleConsent").onchange = sendConfigUpdate;
  $("selectLoanType").onchange = sendConfigUpdate;
  $("selectDpd").onchange = sendConfigUpdate;
  $("checkRestructuring").onchange = sendConfigUpdate;
  if ($("selectLanguage")) {
    $("selectLanguage").onchange = sendConfigUpdate;
  }

  const onNoiseChanged = () => {
    updateNoiseBadgeUI();
    sendConfigUpdate();
  };
  if ($("chkNoiseG711")) $("chkNoiseG711").onchange = onNoiseChanged;
  if ($("chkNoiseBabble")) $("chkNoiseBabble").onchange = onNoiseChanged;
  if ($("sliderBabbleSnr")) $("sliderBabbleSnr").oninput = onNoiseChanged;
  if ($("btnNoiseClean")) {
    $("btnNoiseClean").onclick = () => {
      if ($("chkNoiseG711")) $("chkNoiseG711").checked = false;
      if ($("chkNoiseBabble")) $("chkNoiseBabble").checked = false;
      onNoiseChanged();
    };
  }
  if ($("btnNoiseG711Only")) {
    $("btnNoiseG711Only").onclick = () => {
      if ($("chkNoiseG711")) $("chkNoiseG711").checked = true;
      if ($("chkNoiseBabble")) $("chkNoiseBabble").checked = false;
      onNoiseChanged();
    };
  }
  if ($("btnNoiseG711Babble10")) {
    $("btnNoiseG711Babble10").onclick = () => {
      if ($("chkNoiseG711")) $("chkNoiseG711").checked = true;
      if ($("chkNoiseBabble")) $("chkNoiseBabble").checked = true;
      if ($("sliderBabbleSnr")) $("sliderBabbleSnr").value = "10";
      onNoiseChanged();
    };
  }
  if ($("btnNoiseSevere5")) {
    $("btnNoiseSevere5").onclick = () => {
      if ($("chkNoiseG711")) $("chkNoiseG711").checked = true;
      if ($("chkNoiseBabble")) $("chkNoiseBabble").checked = true;
      if ($("sliderBabbleSnr")) $("sliderBabbleSnr").value = "5";
      onNoiseChanged();
    };
  }

  const triggerLatchReset = async () => {
    if (callActive && ws && ws.readyState === WebSocket.OPEN) {
      sendWsJson({ type: "reset_latch" });
    } else {
      await fetch("/api/audit_reset", { method: "POST" });
      await refreshAuditLog();
    }
  };

  $("btnResetLocks").onclick = triggerLatchReset;
  $("btnUndoLatch").onclick = triggerLatchReset;

  window.addEventListener("resize", () => {
    if (avChart) avChart.resize();
  });

  const micSel = $("selectMicDevice");
  if (micSel) {
    micSel.onchange = async () => {
      const id = micSel.value || "";
      if (id) localStorage.setItem("eqlizer_mic_device_id", id);
      else localStorage.removeItem("eqlizer_mic_device_id");
      if (callActive) {
        stopMicrophone();
        try {
          await startMicrophone();
          restoreMicTrack();
          const micTrack = micStream?.getAudioTracks?.()[0];
          console.log("[MIC] switched", { state: audioCtx?.state, enabled: micTrack?.enabled, label: micTrack?.label });
        } catch (err) {
          console.warn("[MIC] switch failed:", err.message);
        }
      }
    };
  }

  // Init
  initEmotionBars();
  updateNoiseBadgeUI();
  loadHealth();
  loadRecordings();
  refreshAuditLog();
  refreshMicDevices();
})();
