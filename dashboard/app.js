(() => {
  const els = {
    brandDot: document.getElementById("brandDot"),
    serialPill: document.getElementById("serialPill"),
    wsPill: document.getElementById("wsPill"),
    pauseBtn: document.getElementById("pauseBtn"),
    connState: document.getElementById("connState"),
    connMeta: document.getElementById("connMeta"),
    rssiValue: document.getElementById("rssiValue"),
    radioMeta: document.getElementById("radioMeta"),
    rateValue: document.getElementById("rateValue"),
    packetMeta: document.getElementById("packetMeta"),
    motionState: document.getElementById("motionState"),
    motionMeta: document.getElementById("motionMeta"),
    meanAmpBadge: document.getElementById("meanAmpBadge"),
    thresholdBadge: document.getElementById("thresholdBadge"),
    calBadge: document.getElementById("calBadge"),
    calDuration: document.getElementById("calDuration"),
    calStartBtn: document.getElementById("calStartBtn"),
    calResetBtn: document.getElementById("calResetBtn"),
    calProgressBar: document.getElementById("calProgressBar"),
    calDetails: document.getElementById("calDetails"),
    sensitivitySlider: document.getElementById("sensitivitySlider"),
    sensitivityVal: document.getElementById("sensitivityVal"),
    recBadge: document.getElementById("recBadge"),
    recPreset: document.getElementById("recPreset"),
    recCustomLabel: document.getElementById("recCustomLabel"),
    recStartBtn: document.getElementById("recStartBtn"),
    recStopBtn: document.getElementById("recStopBtn"),
    recActiveMeta: document.getElementById("recActiveMeta"),
    recordingsList: document.getElementById("recordingsList"),
    eventsList: document.getElementById("eventsList"),
    subcarrierCanvas: document.getElementById("subcarrierCanvas"),
    intensityCanvas: document.getElementById("intensityCanvas"),
    linkCanvas: document.getElementById("linkCanvas"),
  };

  let paused = false;
  let lastSnapshot = null;
  let ws = null;

  function setPill(el, text, kind) {
    el.textContent = text;
    el.className = `pill ${kind || ""}`.trim();
  }

  function formatTime(unixTs) {
    const d = new Date(unixTs * 1000);
    return d.toLocaleTimeString();
  }

  function setupCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 600;
    const height = Number(canvas.getAttribute("height")) || 200;
    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height };
  }

  function drawGrid(ctx, width, height, padLeft, padBottom) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const y = ((height - padBottom) * i) / 5;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(width - 10, y);
      ctx.stroke();
    }
  }

  function drawSubcarriers(subcarriers) {
    const { ctx, width, height } = setupCanvas(els.subcarrierCanvas);
    const padL = 38;
    const padB = 22;
    drawGrid(ctx, width, height, padL, padB);

    const amps = subcarriers?.amplitudes || [];
    const mask = subcarriers?.active_mask || [];
    if (!amps.length) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "13px sans-serif";
      ctx.fillText("Waiting for genuine ESP32 CSI packets…", padL + 12, height / 2);
      return;
    }

    const maxVal = Math.max(25, ...amps);
    const plotW = width - padL - 12;
    const plotH = height - padB - 12;
    const barW = Math.max(2, plotW / amps.length - 1.5);

    for (let i = 0; i < amps.length; i++) {
      const val = amps[i];
      const h = (val / maxVal) * plotH;
      const x = padL + (i * plotW) / amps.length;
      const y = height - padB - h;
      ctx.fillStyle = mask[i] ? "#38BDF8" : "rgba(148, 163, 184, 0.25)";
      ctx.fillRect(x, y, barW, h);
    }

    ctx.fillStyle = "#94A3B8";
    ctx.font = "11px monospace";
    ctx.fillText(maxVal.toFixed(0), 6, 16);
    ctx.fillText("0", 16, height - padB);
    ctx.fillText(`Subcarriers (0..${amps.length - 1})`, padL, height - 6);
  }

  function drawIntensity(timeseries, motion) {
    const { ctx, width, height } = setupCanvas(els.intensityCanvas);
    const padL = 44;
    const padB = 22;
    drawGrid(ctx, width, height, padL, padB);

    const vals = (timeseries || []).map((p) => p.motion_intensity).filter((v) => v !== null && v !== undefined);
    if (vals.length < 2) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "13px sans-serif";
      ctx.fillText("Waiting for rolling CSI samples…", padL + 12, height / 2);
      return;
    }

    const thrP = motion?.effective_possible_threshold;
    const thrM = motion?.effective_motion_threshold;
    const maxVal = Math.max(0.08, ...vals, thrM ? thrM * 1.3 : 0);
    const plotW = width - padL - 12;
    const plotH = height - padB - 12;

    const toY = (v) => height - padB - Math.min(1, v / maxVal) * plotH;

    if (thrP) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#FBBF24";
      ctx.beginPath();
      ctx.moveTo(padL, toY(thrP));
      ctx.lineTo(width - 12, toY(thrP));
      ctx.stroke();
      ctx.restore();
    }
    if (thrM) {
      ctx.save();
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = "#EF4444";
      ctx.beginPath();
      ctx.moveTo(padL, toY(thrM));
      ctx.lineTo(width - 12, toY(thrM));
      ctx.stroke();
      ctx.restore();
    }

    ctx.strokeStyle = "#4ADE80";
    ctx.lineWidth = 2;
    ctx.beginPath();
    timeseries.forEach((p, idx) => {
      if (p.motion_intensity === null || p.motion_intensity === undefined) return;
      const x = padL + (idx / Math.max(1, timeseries.length - 1)) * plotW;
      const y = toY(p.motion_intensity);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#94A3B8";
    ctx.font = "11px monospace";
    ctx.fillText(maxVal.toFixed(3), 4, 16);
    ctx.fillText("0.000", 4, height - padB);
  }

  function drawLinkSeries(timeseries) {
    const { ctx, width, height } = setupCanvas(els.linkCanvas);
    const padL = 44;
    const padR = 44;
    const padB = 22;
    drawGrid(ctx, width, height, padL, padB);

    if (!timeseries || timeseries.length < 2) {
      ctx.fillStyle = "#94A3B8";
      ctx.font = "13px sans-serif";
      ctx.fillText("Waiting for link telemetry…", padL + 12, height / 2);
      return;
    }

    const plotW = width - padL - padR;
    const plotH = height - padB - 12;

    // RSSI (-100 to -20 dBm)
    ctx.strokeStyle = "#38BDF8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    timeseries.forEach((p, idx) => {
      if (p.rssi === null || p.rssi === undefined) return;
      const norm = Math.max(0, Math.min(1, (p.rssi + 100) / 80));
      const x = padL + (idx / Math.max(1, timeseries.length - 1)) * plotW;
      const y = height - padB - norm * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Packet rate (0 to 150 Hz)
    const maxRate = Math.max(120, ...timeseries.map((p) => p.packet_rate_hz || 0));
    ctx.strokeStyle = "#4ADE80";
    ctx.lineWidth = 1.75;
    ctx.beginPath();
    timeseries.forEach((p, idx) => {
      if (p.packet_rate_hz === null || p.packet_rate_hz === undefined) return;
      const norm = Math.max(0, Math.min(1, p.packet_rate_hz / maxRate));
      const x = padL + (idx / Math.max(1, timeseries.length - 1)) * plotW;
      const y = height - padB - norm * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = "#38BDF8";
    ctx.font = "11px monospace";
    ctx.fillText("-20dBm", 2, 16);
    ctx.fillText("-100", 8, height - padB);
    ctx.fillStyle = "#4ADE80";
    ctx.fillText(`${Math.round(maxRate)}Hz`, width - padR + 4, 16);
    ctx.fillText("0Hz", width - padR + 8, height - padB);
  }

  function renderRecordings(rec) {
    const files = rec?.files || [];
    if (!files.length) {
      els.recordingsList.innerHTML = '<div class="card-meta">No saved recordings yet.</div>';
      return;
    }
    els.recordingsList.innerHTML = files
      .map(
        (f) => `
      <div class="list-row">
        <span><code>${f.name}</code> (${(f.size_bytes / 1024).toFixed(1)} KB)</span>
        <button class="btn btn-danger" data-delete-rec="${f.name}" type="button">Delete</button>
      </div>`
      )
      .join("");
  }

  function render(snap) {
    lastSnapshot = snap;
    const conn = snap.connection || {};
    const cnt = snap.counters || {};
    const radio = snap.radio || {};
    const cal = snap.calibration || {};
    const motion = snap.motion || {};
    const rec = snap.recording || {};

    if (conn.status === "connected" && conn.has_fresh_data) {
      setPill(els.serialPill, `Serial: Live (${conn.port})`, "ok");
      els.brandDot.className = "brand-dot live";
    } else if (conn.status === "connected") {
      setPill(els.serialPill, "Serial: Connected (waiting)", "warn");
      els.brandDot.className = "brand-dot";
    } else {
      setPill(els.serialPill, `Serial: ${conn.status || "disconnected"}`, "err");
      els.brandDot.className = "brand-dot error";
    }

    els.connState.textContent = conn.status === "connected"
      ? (conn.has_fresh_data ? "Connected" : "Waiting for data")
      : "Disconnected";
    els.connMeta.textContent = conn.last_error
      ? `Error: ${conn.last_error}`
      : `${conn.port} @ ${conn.baudrate} · Uptime ${conn.uptime_s !== null ? conn.uptime_s + "s" : "—"}`;

    els.rssiValue.textContent = radio.rssi !== null ? `${radio.rssi} dBm` : "—";
    els.radioMeta.textContent = `Noise floor ${radio.noise_floor !== null ? radio.noise_floor + " dBm" : "—"} · Ch ${radio.channel ?? "—"} · ${radio.bandwidth_mhz ? radio.bandwidth_mhz + " MHz" : "—"}`;

    els.rateValue.textContent = cnt.packet_rate_hz !== null ? `${cnt.packet_rate_hz} Hz` : "—";
    els.packetMeta.textContent = `Valid ${cnt.valid_packets || 0} · Dropped ${cnt.dropped_packets || 0} · Malformed ${cnt.malformed_lines || 0}`;

    els.motionState.textContent = motion.state || "—";
    els.motionState.style.color =
      motion.state === "Motion detected" ? "#EF4444" :
      motion.state === "Possible motion" ? "#FBBF24" :
      motion.state === "Calm environment" ? "#4ADE80" : "#E2E8F0";
    els.motionMeta.textContent = `Intensity ${motion.intensity !== null ? motion.intensity : "—"} · LOCATION UNKNOWN`;

    els.meanAmpBadge.textContent = `Mean: ${radio.mean_amplitude !== null ? radio.mean_amplitude : "—"}`;
    els.thresholdBadge.textContent = motion.effective_motion_threshold
      ? `Warn ${motion.effective_possible_threshold} / Motion ${motion.effective_motion_threshold}`
      : "Uncalibrated";

    // Calibration UI
    els.calProgressBar.style.width = `${cal.active ? cal.progress_pct : (cal.calibrated ? 100 : 0)}%`;
    if (cal.active) {
      setPill(els.calBadge, `Calibrating ${cal.progress_pct}%`, "warn");
      els.calDetails.textContent = `Collecting baseline frames (${cal.sample_count} samples)… keep room empty/still.`;
    } else if (cal.calibrated) {
      setPill(els.calBadge, cal.unstable_warning ? "Calibrated (Warning)" : "Calibrated", cal.unstable_warning ? "warn" : "ok");
      els.calDetails.textContent =
        `Samples: ${cal.sample_count} · Noise median: ${cal.noise_floor_std} · MAD: ${cal.noise_floor_mad}` +
        (cal.unstable_warning ? ` · ⚠ ${cal.unstable_warning}` : "");
    } else {
      setPill(els.calBadge, "Uncalibrated", "");
      els.calDetails.textContent = cal.unstable_warning || "No baseline calibration saved.";
    }
    els.calStartBtn.disabled = Boolean(cal.active);

    // Recording UI
    if (rec.active) {
      setPill(els.recBadge, `Recording (${rec.elapsed_s}s)`, "err");
      els.recActiveMeta.textContent = `Writing ${rec.filename} · ${rec.frame_count} genuine CSI frames`;
      els.recStartBtn.disabled = true;
      els.recStopBtn.disabled = false;
    } else {
      setPill(els.recBadge, "Idle", "");
      els.recActiveMeta.textContent = "Recording stopped (disabled by default).";
      els.recStartBtn.disabled = false;
      els.recStopBtn.disabled = true;
    }
    renderRecordings(rec);

    // Events
    const events = motion.events || [];
    if (events.length) {
      els.eventsList.innerHTML = events
        .slice(0, 12)
        .map(
          (ev) => `<div class="list-row"><span>${formatTime(ev.timestamp)} — <strong>${ev.state}</strong></span><span class="badge-mono">intensity ${ev.intensity ?? "—"}</span></div>`
        )
        .join("");
    }

    if (!paused) {
      drawSubcarriers(snap.subcarriers);
      drawIntensity(snap.timeseries, motion);
      drawLinkSeries(snap.timeseries);
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${proto}//${location.host}/ws`);
    ws.onopen = () => setPill(els.wsPill, "WS: Live", "ok");
    ws.onmessage = (evt) => {
      try {
        render(JSON.parse(evt.data));
      } catch (e) {
        console.error(e);
      }
    };
    ws.onclose = () => {
      setPill(els.wsPill, "WS: Reconnecting…", "warn");
      setTimeout(connectWS, 1500);
    };
    ws.onerror = () => ws.close();
  }

  els.pauseBtn.addEventListener("click", () => {
    paused = !paused;
    els.pauseBtn.textContent = paused ? "Resume Graphs" : "Pause Graphs";
    if (!paused && lastSnapshot) render(lastSnapshot);
  });

  els.calStartBtn.addEventListener("click", async () => {
    const dur = Number(els.calDuration.value) || 12;
    await fetch("/api/calibration/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ duration_s: dur }),
    });
  });

  els.calResetBtn.addEventListener("click", async () => {
    await fetch("/api/calibration/reset", { method: "POST" });
  });

  els.sensitivitySlider.addEventListener("input", async () => {
    const val = Number(els.sensitivitySlider.value);
    els.sensitivityVal.textContent = val.toFixed(1);
    await fetch("/api/motion/sensitivity", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sensitivity: val }),
    });
  });

  els.recPreset.addEventListener("change", () => {
    els.recCustomLabel.classList.toggle("hidden", els.recPreset.value !== "custom");
  });

  els.recStartBtn.addEventListener("click", async () => {
    const label = els.recPreset.value === "custom"
      ? (els.recCustomLabel.value.trim() || "custom")
      : els.recPreset.value;
    await fetch("/api/recordings/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label }),
    });
  });

  els.recStopBtn.addEventListener("click", async () => {
    await fetch("/api/recordings/stop", { method: "POST" });
  });

  els.recordingsList.addEventListener("click", async (evt) => {
    const btn = evt.target.closest("[data-delete-rec]");
    if (!btn) return;
    const name = btn.getAttribute("data-delete-rec");
    await fetch(`/api/recordings/${encodeURIComponent(name)}`, { method: "DELETE" });
  });

  window.addEventListener("resize", () => {
    if (lastSnapshot && !paused) render(lastSnapshot);
  });

  connectWS();
})();
