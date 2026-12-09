(() => {
  const TARGET_SAMPLE_RATE = 16000;

  const state = {
    recording: false,
    ws: null,
    audioCtx: null,
    mediaStream: null,
    processor: null,
    sourceNode: null,
    analyser: null,
    rafId: null,
    sessionId: generateSessionId(),
    editingId: null,
    items: [],
  };

  const els = {
    statusPills: document.getElementById("engineStatusPills"),
    liveBadge: document.getElementById("liveStateBadge"),
    engineSelect: document.getElementById("sttEngineSelect"),
    languageSelect: document.getElementById("languageSelect"),
    sessionTitle: document.getElementById("sessionTitleInput"),
    ttsProviderSelect: document.getElementById("ttsProviderSelect"),
    autoSaveToggle: document.getElementById("autoSaveToggle"),
    toggleMicBtn: document.getElementById("toggleMicBtn"),
    micBtnIcon: document.getElementById("micBtnIcon"),
    micBtnLabel: document.getElementById("micBtnLabel"),
    clearLiveBtn: document.getElementById("clearLiveBtn"),
    waveform: document.getElementById("waveformCanvas"),
    currentSessionChip: document.getElementById("currentSessionChip"),
    liveFeed: document.getElementById("liveFeed"),
    interimLine: document.getElementById("interimLine"),
    interimText: document.getElementById("interimText"),
    uploadForm: document.getElementById("uploadForm"),
    audioFileInput: document.getElementById("audioFileInput"),
    uploadSubmitBtn: document.getElementById("uploadSubmitBtn"),
    quickTextInput: document.getElementById("quickTextInput"),
    quickSpeakBtn: document.getElementById("quickSpeakBtn"),
    quickSaveBtn: document.getElementById("quickSaveBtn"),
    getTokenBtn: document.getElementById("getTokenBtn"),
    livekitInfoText: document.getElementById("livekitInfoText"),
    livekitTokenOutput: document.getElementById("livekitTokenOutput"),
    statTotal: document.getElementById("statTotal"),
    statSessions: document.getElementById("statSessions"),
    statPinned: document.getElementById("statPinned"),
    statLanguages: document.getElementById("statLanguages"),
    searchInput: document.getElementById("searchInput"),
    filterLanguage: document.getElementById("filterLanguageSelect"),
    filterSource: document.getElementById("filterSourceSelect"),
    pinnedOnly: document.getElementById("pinnedOnlyCheck"),
    refreshHistoryBtn: document.getElementById("refreshHistoryBtn"),
    historyList: document.getElementById("historyList"),
    ttsAudioPlayer: document.getElementById("ttsAudioPlayer"),
    toastContainer: document.getElementById("toastContainer"),
  };

  function generateSessionId() {
    const rand = Math.random().toString(36).slice(2, 7);
    return `sess-${Date.now().toString(36)}-${rand}`;
  }

  function showToast(message, isError = false) {
    const div = document.createElement("div");
    div.className = `toast ${isError ? "error" : ""}`;
    div.textContent = message;
    els.toastContainer.appendChild(div);
    setTimeout(() => div.remove(), 3800);
  }

  function setLiveState(mode, label) {
    els.liveBadge.dataset.state = mode;
    els.liveBadge.textContent = label;
  }

  function updateSessionChip() {
    els.currentSessionChip.textContent = `Session: ${state.sessionId}`;
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const pills = [];

      pills.push(
        pillHtml(
          `Whisper Local: ${data.stt.whisper_installed ? "Ready" : "Not Installed"}`,
          data.stt.whisper_installed ? "ok" : "warn"
        )
      );
      pills.push(
        pillHtml(
          `Gemini Live: ${data.stt.gemini_configured ? "Ready" : "No Key"}`,
          data.stt.gemini_configured ? "ok" : "warn"
        )
      );
      pills.push(
        pillHtml(
          `Deepgram: ${data.stt.deepgram_configured ? "Ready" : "No Key"}`,
          data.stt.deepgram_configured ? "ok" : "muted"
        )
      );
      pills.push(
        pillHtml(
          `TTS: ${data.tts.primary}`,
          data.tts.piper_installed ? "ok" : "warn"
        )
      );
      pills.push(
        pillHtml(
          `LiveKit: ${data.livekit.configured ? "Configured" : "Not Set"}`,
          data.livekit.configured ? "ok" : "muted"
        )
      );

      els.statusPills.innerHTML = pills.join("");

      if (data.livekit && data.livekit.url) {
        els.livekitInfoText.textContent = `LiveKit Room Server: ${data.livekit.url} — Agent conversations sync to this DB.`;
      }
    } catch (err) {
      console.error("Health check failed:", err);
    }
  }

  function pillHtml(text, variant) {
    return `<span class="pill pill-${variant}">${escapeHtml(text)}</span>`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // ---- Audio Downsampling & Waveform ----
  function downsampleFloat32ToInt16(buffer, inputSampleRate, outputSampleRate) {
    if (inputSampleRate === outputSampleRate) {
      const out = new Int16Array(buffer.length);
      for (let i = 0; i < buffer.length; i++) {
        const s = Math.max(-1, Math.min(1, buffer[i]));
        out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      return out;
    }
    const ratio = inputSampleRate / outputSampleRate;
    const newLength = Math.round(buffer.length / ratio);
    const result = new Int16Array(newLength);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < result.length) {
      const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
      let accum = 0;
      let count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
        accum += buffer[i];
        count++;
      }
      const avg = count > 0 ? accum / count : 0;
      const clamped = Math.max(-1, Math.min(1, avg));
      result[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
      offsetResult++;
      offsetBuffer = nextOffsetBuffer;
    }
    return result;
  }

  function drawWaveform() {
    const canvas = els.waveform;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    if (!state.analyser || !state.recording) {
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, h / 2);
      ctx.lineTo(w, h / 2);
      ctx.stroke();
      return;
    }

    const bufferLength = state.analyser.fftSize;
    const dataArray = new Uint8Array(bufferLength);
    state.analyser.getByteTimeDomainData(dataArray);

    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#22d3ee";
    ctx.beginPath();

    const sliceWidth = w / bufferLength;
    let x = 0;
    for (let i = 0; i < bufferLength; i++) {
      const v = dataArray[i] / 128.0;
      const y = (v * h) / 2;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      x += sliceWidth;
    }
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    state.rafId = requestAnimationFrame(drawWaveform);
  }

  // ---- Real-Time WebSocket Transcription ----
  async function startRecording() {
    if (state.recording) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Microphone access is not supported in this browser.", true);
      return;
    }

    state.sessionId = generateSessionId();
    updateSessionChip();
    setLiveState("connecting", "Connecting…");
    els.toggleMicBtn.disabled = true;

    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const params = new URLSearchParams({
        engine: els.engineSelect.value,
        language: els.languageSelect.value,
        session_id: state.sessionId,
        title: els.sessionTitle.value.trim(),
        auto_save: els.autoSaveToggle.checked ? "true" : "false",
      });
      const ws = new WebSocket(`${protocol}//${window.location.host}/ws/transcribe?${params}`);
      ws.binaryType = "arraybuffer";

      ws.onopen = () => {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const audioCtx = new AudioCtx();
        const sourceNode = audioCtx.createMediaStreamSource(mediaStream);
        const analyser = audioCtx.createAnalyser();
        analyser.fftSize = 1024;

        const processor = audioCtx.createScriptProcessor(4096, 1, 1);
        processor.onaudioprocess = (event) => {
          if (!state.recording || ws.readyState !== WebSocket.OPEN) return;
          const floatSamples = event.inputBuffer.getChannelData(0);
          const int16 = downsampleFloat32ToInt16(
            floatSamples,
            audioCtx.sampleRate,
            TARGET_SAMPLE_RATE
          );
          ws.send(int16.buffer);
        };

        sourceNode.connect(analyser);
        analyser.connect(processor);
        processor.connect(audioCtx.destination);

        state.mediaStream = mediaStream;
        state.audioCtx = audioCtx;
        state.sourceNode = sourceNode;
        state.analyser = analyser;
        state.processor = processor;
        state.ws = ws;
        state.recording = true;

        els.toggleMicBtn.disabled = false;
        els.toggleMicBtn.classList.remove("btn-primary");
        els.toggleMicBtn.classList.add("btn-danger");
        els.micBtnIcon.textContent = "⏹️";
        els.micBtnLabel.textContent = "Stop Transcription";
        setLiveState("listening", "Listening…");
        drawWaveform();
      };

      ws.onmessage = (event) => {
        try {
          const msg = JSON.parse(event.data);
          handleWsMessage(msg);
        } catch (err) {
          console.error("Invalid WS message:", err);
        }
      };

      ws.onerror = () => {
        showToast("WebSocket transcription error.", true);
      };

      ws.onclose = () => {
        cleanupAudioPipeline();
      };
    } catch (err) {
      els.toggleMicBtn.disabled = false;
      setLiveState("idle", "Idle");
      showToast(`Could not start microphone: ${err.message}`, true);
    }
  }

  function stopRecording() {
    if (!state.recording && !state.ws) return;
    state.recording = false;
    if (state.ws && state.ws.readyState === WebSocket.OPEN) {
      try {
        state.ws.send(JSON.stringify({ type: "stop" }));
      } catch (_) {}
      setTimeout(() => {
        if (state.ws) state.ws.close();
      }, 650);
    } else {
      cleanupAudioPipeline();
    }
  }

  function cleanupAudioPipeline() {
    state.recording = false;
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = null;

    if (state.processor) {
      state.processor.disconnect();
      state.processor = null;
    }
    if (state.analyser) {
      state.analyser.disconnect();
      state.analyser = null;
    }
    if (state.sourceNode) {
      state.sourceNode.disconnect();
      state.sourceNode = null;
    }
    if (state.audioCtx) {
      state.audioCtx.close().catch(() => {});
      state.audioCtx = null;
    }
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach((t) => t.stop());
      state.mediaStream = null;
    }
    state.ws = null;

    els.toggleMicBtn.disabled = false;
    els.toggleMicBtn.classList.remove("btn-danger");
    els.toggleMicBtn.classList.add("btn-primary");
    els.micBtnIcon.textContent = "🎙️";
    els.micBtnLabel.textContent = "Start Live Transcription";
    els.interimLine.classList.add("hidden");
    setLiveState("idle", "Idle");
    drawWaveform();
  }

  function handleWsMessage(msg) {
    if (msg.type === "ready") {
      showToast(`Connected to ${msg.engine} (${msg.language})`);
    } else if (msg.type === "interim") {
      if (msg.text && msg.text.trim()) {
        els.interimText.textContent = msg.text;
        els.interimLine.classList.remove("hidden");
      }
    } else if (msg.type === "final") {
      els.interimLine.classList.add("hidden");
      els.interimText.textContent = "";
      if (msg.text && msg.text.trim()) {
        appendLiveUtterance(msg);
        if (msg.saved) {
          loadHistory();
        }
      }
    } else if (msg.type === "error") {
      showToast(msg.message || "Transcription error", true);
    }
  }

  function appendLiveUtterance(msg) {
    const emptyHint = els.liveFeed.querySelector(".empty-hint");
    if (emptyHint) emptyHint.remove();

    const item = document.createElement("div");
    item.className = "live-utterance";
    const timeStr = new Date().toLocaleTimeString();
    const savedTag = msg.saved ? "Saved ✓" : "Unsaved";
    item.innerHTML = `
      <div class="live-utterance-meta">
        <span>${escapeHtml(msg.language || "hi-en")} · ${escapeHtml(msg.source || els.engineSelect.value)}</span>
        <span>${escapeHtml(timeStr)} · ${savedTag}</span>
      </div>
      <div>${escapeHtml(msg.text)}</div>
    `;
    els.liveFeed.appendChild(item);
    els.liveFeed.scrollTop = els.liveFeed.scrollHeight;
  }

  // ---- CRUD History ----
  async function loadHistory() {
    const params = new URLSearchParams();
    const q = els.searchInput.value.trim();
    if (q) params.set("q", q);
    if (els.filterLanguage.value !== "all") params.set("language", els.filterLanguage.value);
    if (els.filterSource.value !== "all") params.set("source", els.filterSource.value);
    if (els.pinnedOnly.checked) params.set("pinned_only", "true");

    try {
      const res = await fetch(`/api/transcriptions?${params}`);
      const data = await res.json();
      state.items = data.items || [];
      renderStats(data.stats);
      renderHistory();
    } catch (err) {
      showToast("Failed to load transcription history.", true);
    }
  }

  function renderStats(stats) {
    if (!stats) return;
    els.statTotal.textContent = stats.total ?? 0;
    els.statSessions.textContent = stats.sessions ?? 0;
    els.statPinned.textContent = stats.pinned ?? 0;
    els.statLanguages.textContent = Object.keys(stats.languages || {}).length;
  }

  function renderHistory() {
    if (!state.items.length) {
      els.historyList.innerHTML = `<div class="empty-hint">No transcriptions found. Start speaking or adjust your filters.</div>`;
      return;
    }

    els.historyList.innerHTML = state.items
      .map((item) => {
        const isEditing = state.editingId === item.id;
        const created = item.created_at ? new Date(item.created_at).toLocaleString() : "";
        const durationLabel = item.duration_ms ? ` · ${(item.duration_ms / 1000).toFixed(1)}s` : "";

        if (isEditing) {
          return `
            <article class="history-card ${item.is_pinned ? "pinned" : ""}" data-id="${item.id}">
              <form class="edit-form" data-edit-id="${item.id}">
                <input type="text" name="title" value="${escapeHtml(item.title)}" placeholder="Title" />
                <div class="edit-row">
                  <select name="language">
                    <option value="hi-en" ${item.language === "hi-en" ? "selected" : ""}>Hindi + English (hi-en)</option>
                    <option value="hi" ${item.language === "hi" ? "selected" : ""}>Hindi (hi)</option>
                    <option value="en" ${item.language === "en" ? "selected" : ""}>English (en)</option>
                  </select>
                  <input type="text" name="speaker" value="${escapeHtml(item.speaker)}" placeholder="Speaker" />
                </div>
                <textarea name="text" rows="3" required>${escapeHtml(item.text)}</textarea>
                <div class="btn-row">
                  <button type="submit" class="btn btn-primary btn-sm">💾 Save Changes</button>
                  <button type="button" class="btn btn-ghost btn-sm" data-action="cancel-edit">Cancel</button>
                </div>
              </form>
            </article>
          `;
        }

        return `
          <article class="history-card ${item.is_pinned ? "pinned" : ""}" data-id="${item.id}">
            <div class="card-top">
              <h3 class="card-title">${item.is_pinned ? "📌 " : ""}${escapeHtml(item.title)}</h3>
              <div class="badges">
                <span class="badge badge-lang">${escapeHtml(item.language)}</span>
                <span class="badge badge-source">${escapeHtml(item.source)}</span>
                <span class="badge">${escapeHtml(item.speaker)}</span>
              </div>
            </div>
            <p class="card-text">${escapeHtml(item.text)}</p>
            <div class="card-footer">
              <span class="card-meta">#${item.id} · ${escapeHtml(created)}${durationLabel}</span>
              <div class="card-actions">
                <button class="btn btn-secondary btn-sm" type="button" data-action="speak" data-id="${item.id}">🔊 Speak</button>
                <button class="btn btn-ghost btn-sm" type="button" data-action="pin" data-id="${item.id}">${item.is_pinned ? "Unpin" : "Pin"}</button>
                <button class="btn btn-ghost btn-sm" type="button" data-action="edit" data-id="${item.id}">✏️ Edit</button>
                <button class="btn btn-ghost btn-sm" type="button" data-action="copy" data-id="${item.id}">Copy</button>
                <button class="btn btn-ghost btn-sm" type="button" data-action="delete" data-id="${item.id}">🗑 Delete</button>
              </div>
            </div>
          </article>
        `;
      })
      .join("");
  }

  async function handleHistoryClick(e) {
    const btn = e.target.closest("button[data-action]");
    if (!btn) return;
    const action = btn.dataset.action;
    const id = Number(btn.dataset.id);
    const item = state.items.find((x) => x.id === id);

    if (action === "cancel-edit") {
      state.editingId = null;
      renderHistory();
      return;
    }
    if (!item) return;

    if (action === "edit") {
      state.editingId = id;
      renderHistory();
    } else if (action === "pin") {
      await fetch(`/api/transcriptions/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ is_pinned: !item.is_pinned }),
      });
      await loadHistory();
    } else if (action === "copy") {
      await navigator.clipboard.writeText(item.text);
      showToast("Copied transcript to clipboard.");
    } else if (action === "speak") {
      await speakText(item.text, item.language);
    } else if (action === "delete") {
      if (!confirm(`Delete transcription #${id}?`)) return;
      const res = await fetch(`/api/transcriptions/${id}`, { method: "DELETE" });
      if (res.ok) {
        showToast(`Deleted transcription #${id}.`);
        await loadHistory();
      }
    }
  }

  async function handleHistorySubmit(e) {
    const form = e.target.closest("form[data-edit-id]");
    if (!form) return;
    e.preventDefault();
    const id = Number(form.dataset.editId);
    const payload = {
      title: form.title.value,
      language: form.language.value,
      speaker: form.speaker.value,
      text: form.text.value,
    };

    const res = await fetch(`/api/transcriptions/${id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.ok) {
      state.editingId = null;
      showToast(`Updated transcription #${id}.`);
      await loadHistory();
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(err.detail || "Failed to update transcription.", true);
    }
  }

  // ---- TTS Playback ----
  async function speakText(text, language = "auto") {
    const clean = (text || "").trim();
    if (!clean) {
      showToast("Enter or select text to speak.", true);
      return;
    }
    const provider = els.ttsProviderSelect.value;
    if (provider === "browser") {
      speakWithBrowser(clean, language);
      return;
    }

    try {
      showToast("Generating speech…");
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: clean, language, provider }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "TTS endpoint failed");
      }

      const engineHeader = res.headers.get("X-TTS-Engine") || provider;
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      els.ttsAudioPlayer.src = url;
      await els.ttsAudioPlayer.play();
      showToast(`Playing audio (${engineHeader})`);
    } catch (err) {
      if (provider === "auto" && "speechSynthesis" in window) {
        showToast(`Server TTS unavailable (${err.message}); using browser voice.`);
        speakWithBrowser(clean, language);
      } else {
        showToast(err.message, true);
      }
    }
  }

  function speakWithBrowser(text, language) {
    if (!("speechSynthesis" in window)) {
      showToast("Browser speech synthesis not supported.", true);
      return;
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.lang = language === "hi" ? "hi-IN" : "en-US";
    window.speechSynthesis.speak(utter);
  }

  // ---- Secondary Forms ----
  async function handleUploadSubmit(e) {
    e.preventDefault();
    const file = els.audioFileInput.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);
    formData.append("engine", els.engineSelect.value);
    formData.append("language", els.languageSelect.value);
    formData.append("title", els.sessionTitle.value.trim() || file.name);
    formData.append("session_id", state.sessionId);

    els.uploadSubmitBtn.disabled = true;
    els.uploadSubmitBtn.textContent = "Transcribing…";
    try {
      const res = await fetch("/api/transcribe/file", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "File transcription failed");
      appendLiveUtterance({
        text: data.record.text,
        language: data.record.language,
        source: data.record.source,
        saved: true,
      });
      els.audioFileInput.value = "";
      showToast("Audio file transcribed and saved!");
      await loadHistory();
    } catch (err) {
      showToast(err.message, true);
    } finally {
      els.uploadSubmitBtn.disabled = false;
      els.uploadSubmitBtn.textContent = "Transcribe & Save";
    }
  }

  async function handleQuickSave() {
    const text = els.quickTextInput.value.trim();
    if (!text) {
      showToast("Please type some text first.", true);
      return;
    }
    const res = await fetch("/api/transcriptions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        title: els.sessionTitle.value.trim() || undefined,
        language: els.languageSelect.value,
        source: "manual",
        session_id: state.sessionId,
      }),
    });
    if (res.ok) {
      els.quickTextInput.value = "";
      showToast("Saved transcription to database.");
      await loadHistory();
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(err.detail || "Save failed", true);
    }
  }

  async function handleGenerateToken() {
    const res = await fetch("/api/livekit/token");
    const data = await res.json();
    els.livekitTokenOutput.classList.remove("hidden");
    els.livekitTokenOutput.textContent = JSON.stringify(data, null, 2);
  }

  function handleExport(format) {
    const params = new URLSearchParams({ format });
    if (els.searchInput.value.trim()) params.set("q", els.searchInput.value.trim());
    if (els.filterLanguage.value !== "all") params.set("language", els.filterLanguage.value);
    if (els.filterSource.value !== "all") params.set("source", els.filterSource.value);
    window.location.href = `/api/transcriptions/export?${params}`;
  }

  // ---- Wire Events ----
  els.toggleMicBtn.addEventListener("click", () => {
    if (state.recording) stopRecording();
    else startRecording();
  });

  els.clearLiveBtn.addEventListener("click", () => {
    els.liveFeed.innerHTML = `<div class="empty-hint">Live feed cleared. Click <strong>Start Live Transcription</strong> to begin.</div>`;
    els.interimLine.classList.add("hidden");
  });

  els.uploadForm.addEventListener("submit", handleUploadSubmit);
  els.quickSpeakBtn.addEventListener("click", () =>
    speakText(els.quickTextInput.value, els.languageSelect.value)
  );
  els.quickSaveBtn.addEventListener("click", handleQuickSave);
  els.getTokenBtn.addEventListener("click", handleGenerateToken);

  els.historyList.addEventListener("click", handleHistoryClick);
  els.historyList.addEventListener("submit", handleHistorySubmit);
  els.refreshHistoryBtn.addEventListener("click", loadHistory);

  let searchTimer = null;
  els.searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(loadHistory, 220);
  });
  els.filterLanguage.addEventListener("change", loadHistory);
  els.filterSource.addEventListener("change", loadHistory);
  els.pinnedOnly.addEventListener("change", loadHistory);

  document.querySelectorAll("button[data-export]").forEach((btn) => {
    btn.addEventListener("click", () => handleExport(btn.dataset.export));
  });

  updateSessionChip();
  drawWaveform();
  loadHealth();
  loadHistory();
})();
