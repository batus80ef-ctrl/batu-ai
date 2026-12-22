(() => {
  "use strict";

  const state = {
    engineMode: "local",
    chatMode: "chat", // chat | deep | council
    currentSessionId: null,
    streaming: false,
    abortController: null,
    attachedFiles: [],
    sessions: [],
    memories: [],
    rules: [],
    benchmarkHistory: [],
    pendingCorrectCtx: null,
  };

  const els = {
    body: document.body,
    appShell: document.querySelector(".app-shell"),
    leftSidebar: document.getElementById("leftSidebar"),
    rightSidebar: document.getElementById("rightSidebar"),
    collapseLeftBtn: document.getElementById("collapseLeftBtn"),
    expandLeftBtn: document.getElementById("expandLeftBtn"),
    collapseRightBtn: document.getElementById("collapseRightBtn"),
    expandRightBtn: document.getElementById("expandRightBtn"),

    ollamaBadge: document.getElementById("ollamaBadge"),
    btnModeLocal: document.getElementById("btnModeLocal"),
    btnModeCloud: document.getElementById("btnModeCloud"),
    btnNewChat: document.getElementById("btnNewChat"),
    btnDeepMode: document.getElementById("btnDeepMode"),
    btnCouncilMode: document.getElementById("btnCouncilMode"),
    btnActionEvrim: document.getElementById("btnActionEvrim"),
    btnActionBenchmark: document.getElementById("btnActionBenchmark"),
    btnActionProje: document.getElementById("btnActionProje"),

    sessionSearchInput: document.getElementById("sessionSearchInput"),
    sessionsList: document.getElementById("sessionsList"),
    sessionsCount: document.getElementById("sessionsCount"),

    topbarModelName: document.getElementById("topbarModelName"),
    topbarModeTag: document.getElementById("topbarModeTag"),
    chatModeIndicator: document.getElementById("chatModeIndicator"),
    topbarSpeed: document.getElementById("topbarSpeed"),
    pulseDot: document.querySelector(".pulse-dot"),

    chatScrollArea: document.getElementById("chatScrollArea"),
    welcomeScreen: document.getElementById("welcomeScreen"),
    messagesContainer: document.getElementById("messagesContainer"),

    attachedFilesBar: document.getElementById("attachedFilesBar"),
    fileInput: document.getElementById("fileInput"),
    btnAttachFile: document.getElementById("btnAttachFile"),
    promptInput: document.getElementById("promptInput"),
    btnSend: document.getElementById("btnSend"),
    btnStop: document.getElementById("btnStop"),
    dropOverlay: document.getElementById("dropOverlay"),

    cpuRing: document.getElementById("cpuRing"),
    ramRing: document.getElementById("ramRing"),
    cpuValue: document.getElementById("cpuValue"),
    ramValue: document.getElementById("ramValue"),
    telModel: document.getElementById("telModel"),
    telSpeed: document.getElementById("telSpeed"),
    telRamDetail: document.getElementById("telRamDetail"),
    telMemoryCount: document.getElementById("telMemoryCount"),
    telRulesCount: document.getElementById("telRulesCount"),
    telDocsCount: document.getElementById("telDocsCount"),
    recentLearningsList: document.getElementById("recentLearningsList"),
    toolsList: document.getElementById("toolsList"),

    newMemoryInput: document.getElementById("newMemoryInput"),
    btnAddMemory: document.getElementById("btnAddMemory"),
    memorySearchInput: document.getElementById("memorySearchInput"),
    memoryList: document.getElementById("memoryList"),
    rulesList: document.getElementById("rulesList"),

    btnRunBenchRight: document.getElementById("btnRunBenchRight"),
    btnRunEvrimRight: document.getElementById("btnRunEvrimRight"),
    benchmarkChart: document.getElementById("benchmarkChart"),
    benchmarkHistoryList: document.getElementById("benchmarkHistoryList"),

    artifactFrame: document.getElementById("artifactFrame"),
    artifactTitle: document.getElementById("artifactTitle"),
    btnClearArtifact: document.getElementById("btnClearArtifact"),

    correctModal: document.getElementById("correctModal"),
    correctTextarea: document.getElementById("correctTextarea"),
    btnCancelCorrect: document.getElementById("btnCancelCorrect"),
    btnSaveCorrect: document.getElementById("btnSaveCorrect"),
    toastStack: document.getElementById("toastStack"),
  };

  function toast(message, durationMs = 3200) {
    const el = document.createElement("div");
    el.className = "toast";
    el.textContent = message;
    els.toastStack.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, durationMs);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function applyTheme() {
    els.body.classList.remove("theme-local", "theme-cloud", "theme-deep");
    if (state.chatMode === "deep" || state.chatMode === "council") {
      els.body.classList.add("theme-deep");
    } else if (state.engineMode === "cloud") {
      els.body.classList.add("theme-cloud");
    } else {
      els.body.classList.add("theme-local");
    }

    els.btnModeLocal.classList.toggle("active", state.engineMode === "local");
    els.btnModeCloud.classList.toggle("active", state.engineMode === "cloud");
    els.topbarModeTag.textContent =
      state.engineMode === "cloud" ? "Bulut Modu" : "Yerel Mod";

    document.querySelectorAll("[data-select-mode]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.selectMode === state.chatMode);
    });
    els.btnDeepMode.classList.toggle("active", state.chatMode === "deep");
    els.btnCouncilMode.classList.toggle("active", state.chatMode === "council");

    if (state.chatMode === "deep") {
      els.chatModeIndicator.textContent = "🧠 /derin aktif";
      els.chatModeIndicator.classList.remove("hidden");
    } else if (state.chatMode === "council") {
      els.chatModeIndicator.textContent = "⚖️ /konsey aktif";
      els.chatModeIndicator.classList.remove("hidden");
    } else {
      els.chatModeIndicator.classList.add("hidden");
    }
  }

  function setChatMode(mode) {
    state.chatMode = state.chatMode === mode && mode !== "chat" ? "chat" : mode;
    applyTheme();
  }

  function renderMathInText(text) {
    if (typeof window.katex === "undefined") {
      return text;
    }
    let out = text.replace(/\$\$([\s\S]+?)\$\$/g, (m, expr) => {
      try {
        return `<div class="katex-block">${window.katex.renderToString(expr.trim(), {
          displayMode: true,
          throwOnError: false,
        })}</div>`;
      } catch {
        return m;
      }
    });
    out = out.replace(/\\\((.+?)\\\)|\$([^\n$]+?)\$/g, (m, g1, g2) => {
      const expr = (g1 || g2 || "").trim();
      if (!expr) return m;
      try {
        return window.katex.renderToString(expr, {
          displayMode: false,
          throwOnError: false,
        });
      } catch {
        return m;
      }
    });
    return out;
  }

  function fallbackMarkdown(raw) {
    const codeBlocks = [];
    let text = String(raw).replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_m, lang, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push({ lang: lang || "text", code });
      return `\u0000CODE_${idx}\u0000`;
    });

    text = escapeHtml(text)
      .replace(/^### (.+)$/gm, "<h3>$1</h3>")
      .replace(/^## (.+)$/gm, "<h2>$1</h2>")
      .replace(/^# (.+)$/gm, "<h1>$1</h1>")
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/^\s*[-*] (.+)$/gm, "<li>$1</li>")
      .replace(/\n{2,}/g, "</p><p>")
      .replace(/\n/g, "<br>");

    text = `<p>${text}</p>`;
    text = text.replace(/\u0000CODE_(\d+)\u0000/g, (_m, i) => {
      const blk = codeBlocks[Number(i)];
      return `<pre><code class="language-${escapeHtml(blk.lang)}">${escapeHtml(blk.code)}</code></pre>`;
    });
    return text;
  }

  function renderMarkdown(rawText) {
    let html = "";
    const withMath = renderMathInText(rawText || "");
    if (typeof window.marked !== "undefined") {
      html = window.marked.parse(withMath, { breaks: true, gfm: true });
    } else {
      html = fallbackMarkdown(withMath);
    }

    const temp = document.createElement("div");
    temp.innerHTML = html;

    temp.querySelectorAll("pre").forEach((pre) => {
      const codeEl = pre.querySelector("code");
      if (!codeEl) return;
      const cls = codeEl.className || "";
      const langMatch = cls.match(/language-([a-zA-Z0-9_-]+)/);
      const lang = langMatch ? langMatch[1].toLowerCase() : "text";
      const codeText = codeEl.textContent || "";

      if (typeof window.hljs !== "undefined") {
        try {
          if (lang !== "text" && window.hljs.getLanguage(lang)) {
            codeEl.innerHTML = window.hljs.highlight(codeText, { language: lang }).value;
          } else {
            codeEl.innerHTML = window.hljs.highlightAuto(codeText).value;
          }
        } catch {
          // highlight yoksa duz metin korunur
        }
      }

      const wrap = document.createElement("div");
      wrap.className = "code-block-wrap";

      const head = document.createElement("div");
      head.className = "code-block-head";

      const langLabel = document.createElement("span");
      langLabel.textContent = lang.toUpperCase();

      const actions = document.createElement("div");
      actions.className = "code-head-actions";

      if (["html", "svg", "htm"].includes(lang) || codeText.trim().startsWith("<svg") || codeText.trim().startsWith("<!DOCTYPE html")) {
        const previewBtn = document.createElement("button");
        previewBtn.type = "button";
        previewBtn.className = "code-action-btn";
        previewBtn.textContent = "Önizle";
        previewBtn.dataset.previewCode = encodeURIComponent(codeText);
        previewBtn.dataset.previewLang = lang;
        actions.appendChild(previewBtn);
      }

      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-action-btn";
      copyBtn.textContent = "Kopyala";
      copyBtn.dataset.copyCode = encodeURIComponent(codeText);
      actions.appendChild(copyBtn);

      head.appendChild(langLabel);
      head.appendChild(actions);

      pre.replaceWith(wrap);
      wrap.appendChild(head);
      wrap.appendChild(pre);
    });

    return temp.innerHTML;
  }

  function openArtifactPreview(code, lang = "html") {
    let doc = code;
    if (lang === "svg" && !code.toLowerCase().includes("<html")) {
      doc = `<!DOCTYPE html><html><body style="margin:0;display:grid;place-items:center;min-height:100vh;background:#0f172a;">${code}</body></html>`;
    }
    els.artifactFrame.srcdoc = doc;
    els.artifactTitle.textContent = `Önizleme (${lang.toUpperCase()})`;
    activateRightTab("artifact");
    if (els.appShell.classList.contains("right-collapsed")) {
      els.appShell.classList.remove("right-collapsed");
      els.expandRightBtn.classList.add("hidden");
    }
  }

  function activateRightTab(tabName) {
    document.querySelectorAll(".r-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tabName);
    });
    document.querySelectorAll(".r-tab-pane").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${tabName}`);
    });
  }

  function setGauge(ringEl, valEl, percent) {
    const clamped = Math.max(0, Math.min(100, Number(percent) || 0));
    const circumference = 201;
    ringEl.style.strokeDashoffset = String(circumference - (circumference * clamped) / 100);
    valEl.textContent = `${Math.round(clamped)}%`;
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/api/status");
      if (!res.ok) return;
      const data = await res.json();

      state.engineMode = data.engine_mode || "local";
      state.currentSessionId = data.current_session_id || state.currentSessionId;
      applyTheme();

      const ollamaOnline = Boolean(data.ollama?.running);
      els.ollamaBadge.classList.toggle("online", ollamaOnline);
      els.ollamaBadge.classList.toggle("offline", !ollamaOnline);
      els.ollamaBadge.querySelector(".badge-text").textContent = ollamaOnline
        ? "Ollama: Online"
        : "Ollama: Offline";

      els.topbarModelName.textContent = data.active_model || "—";
      els.telModel.textContent = data.active_model || "—";

      const avgTps = data.telemetry?.avg_tokens_per_sec || 0;
      els.topbarSpeed.textContent = `${avgTps.toFixed(1)} tok/sn`;
      els.telSpeed.textContent = `${avgTps.toFixed(1)} tok/sn`;

      setGauge(els.cpuRing, els.cpuValue, data.system?.cpu_percent || 0);
      setGauge(els.ramRing, els.ramValue, data.system?.ram_percent || 0);

      if (data.system?.ram_total_gb) {
        els.telRamDetail.textContent = `${data.system.ram_used_gb} / ${data.system.ram_total_gb} GB`;
      } else {
        els.telRamDetail.textContent = `${data.system?.process_ram_mb || 0} MB`;
      }

      els.telMemoryCount.textContent = `${data.telemetry?.memory_count ?? 0} kayıt`;
      els.telRulesCount.textContent = `${data.telemetry?.rules_count ?? 0} kural`;
      els.telDocsCount.textContent = `${data.telemetry?.docs_count ?? 0} belge`;

      const learnings = data.recent_learnings || [];
      if (els.recentLearningsList) {
        els.recentLearningsList.innerHTML = learnings.length
          ? learnings
              .slice(0, 6)
              .map((item) => {
                const badge =
                  item.kind === "web" ? "🌐" : item.kind === "file" ? "📄" : "🧠";
                return `
            <div class="tool-card">
              <div class="tool-card-name">${badge} ${escapeHtml(item.title || "")}</div>
              <div class="tool-card-desc">${escapeHtml(item.detail || "")}</div>
            </div>`;
              })
              .join("")
          : `<div class="empty-note">Henüz web/dosya öğrenmesi yok.</div>`;
      }

      const tools = data.tools || [];
      els.toolsList.innerHTML = tools.length
        ? tools
            .map(
              (t) => `
          <div class="tool-card">
            <div class="tool-card-name">${escapeHtml(t.name)}</div>
            <div class="tool-card-desc">${escapeHtml(t.description || "")}</div>
          </div>`
            )
            .join("")
        : `<div class="empty-note">Aktif araç yok.</div>`;
    } catch {
      // sessiz gecis
    }
  }

  async function refreshSessions() {
    try {
      const res = await fetch("/api/sessions");
      if (!res.ok) return;
      const data = await res.json();
      state.sessions = data.sessions || [];
      state.currentSessionId = data.current_session_id || state.currentSessionId;
      renderSessions();
    } catch {
      // yoksay
    }
  }

  function renderSessions() {
    const q = (els.sessionSearchInput.value || "").trim().toLowerCase();
    const filtered = state.sessions.filter(
      (s) =>
        !q ||
        (s.title || "").toLowerCase().includes(q) ||
        (s.session_id || "").toLowerCase().includes(q)
    );
    els.sessionsCount.textContent = String(filtered.length);
    if (!filtered.length) {
      els.sessionsList.innerHTML = `<div class="empty-note">Kayıtlı oturum yok.</div>`;
      return;
    }
    els.sessionsList.innerHTML = filtered
      .map(
        (s) => `
      <div class="session-item ${s.session_id === state.currentSessionId ? "active" : ""}" data-sid="${escapeHtml(s.session_id)}">
        <div class="session-meta">
          <div class="session-title">${escapeHtml(s.title || s.session_id)}</div>
          <div class="session-sub">${escapeHtml(s.model || "")} • ${s.turn_count || 0} tur</div>
        </div>
        <button class="session-del" data-del-sid="${escapeHtml(s.session_id)}" title="Sil">✕</button>
      </div>`
      )
      .join("");
  }

  async function refreshMemoryAndBenchmark() {
    try {
      const res = await fetch("/api/memory");
      if (!res.ok) return;
      const data = await res.json();
      state.memories = data.memories || [];
      state.rules = data.rules || [];
      state.benchmarkHistory = data.benchmark_history || [];
      renderMemoryAndRules();
      renderBenchmarkChart();
    } catch {
      // yoksay
    }
  }

  function renderMemoryAndRules() {
    const q = (els.memorySearchInput.value || "").trim().toLowerCase();
    const mems = state.memories.filter((m) => !q || m.fact.toLowerCase().includes(q));
    const rules = state.rules.filter((r) => !q || r.rule.toLowerCase().includes(q));

    els.memoryList.innerHTML = mems.length
      ? mems
          .map(
            (m) => `
        <div class="stack-card">
          <div>${escapeHtml(m.fact)}</div>
          <div class="stack-sub mono">${escapeHtml(m.category)} • w=${m.weight}</div>
        </div>`
          )
          .join("")
      : `<div class="empty-note">Bellek kaydı bulunamadı.</div>`;

    els.rulesList.innerHTML = rules.length
      ? rules
          .map(
            (r) => `
        <div class="stack-card">
          <div>${escapeHtml(r.rule)}</div>
          <div class="stack-sub mono">${escapeHtml(r.category)} • eşleşme=${r.hits ?? 1}</div>
        </div>`
          )
          .join("")
      : `<div class="empty-note">Öğrenilen kural henüz yok.</div>`;
  }

  function renderBenchmarkChart() {
    const hist = state.benchmarkHistory || [];
    if (!hist.length) {
      els.benchmarkChart.innerHTML = `<div class="empty-note">Henüz benchmark verisi yok.</div>`;
      els.benchmarkHistoryList.innerHTML = "";
      return;
    }

    const recent = hist.slice(-12);
    const w = 240;
    const h = 110;
    const pad = 16;

    const pts = recent.map((item, idx) => {
      const x =
        recent.length === 1
          ? w / 2
          : pad + (idx / (recent.length - 1)) * (w - pad * 2);
      const score = Math.max(0, Math.min(100, Number(item.score_percent) || 0));
      const y = h - pad - (score / 100) * (h - pad * 2);
      return { x, y, score, item };
    });

    const polyline = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
    const circles = pts
      .map(
        (p) =>
          `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" fill="#10b981"><title>${p.score}% (${escapeHtml(p.item.model || "")})</title></circle>`
      )
      .join("");

    els.benchmarkChart.innerHTML = `
      <svg viewBox="0 0 ${w} ${h}">
        <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="rgba(255,255,255,0.12)" stroke-width="1"/>
        <line x1="${pad}" y1="${pad}" x2="${w - pad}" y2="${pad}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="3,3" stroke-width="1"/>
        <polyline fill="none" stroke="#10b981" stroke-width="2" points="${polyline}" />
        ${circles}
      </svg>`;

    els.benchmarkHistoryList.innerHTML = recent
      .slice()
      .reverse()
      .slice(0, 6)
      .map(
        (item) => `
      <div class="stack-card">
        <div class="mono">${Number(item.score_percent || 0).toFixed(1)}% (${item.passed_count}/${item.total_questions})</div>
        <div class="stack-sub mono">${escapeHtml(item.model || "")} • ${Number(item.avg_tokens_per_sec || 0).toFixed(1)} tok/sn</div>
      </div>`
      )
      .join("");
  }

  function scrollChatBottom() {
    els.chatScrollArea.scrollTop = els.chatScrollArea.scrollHeight;
  }

  function appendUserMessage(text, attachedNames = []) {
    els.welcomeScreen.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row user";
    const filesNote = attachedNames.length
      ? `<div class="stack-sub mono" style="margin-bottom:4px;">📎 ${attachedNames.map(escapeHtml).join(", ")}</div>`
      : "";
    row.innerHTML = `
      <div class="msg-role-label">SEN</div>
      <div class="msg-bubble">${filesNote}<div class="md-body">${escapeHtml(text).replace(/\n/g, "<br>")}</div></div>
    `;
    els.messagesContainer.appendChild(row);
    scrollChatBottom();
  }

  function createAssistantShell(mode) {
    els.welcomeScreen.classList.add("hidden");
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const deepMarkup =
      mode === "deep"
        ? `
      <details class="deep-accordion" open>
        <summary>
          <span>🧠 /derin Bilişsel Döngü</span>
          <span class="deep-status-label">Başlatılıyor...</span>
        </summary>
        <div class="deep-steps">
          <div class="deep-step active" data-stage="plan">1. Plan</div>
          <div class="deep-step" data-stage="sandbox">2. Doğrulama</div>
          <div class="deep-step" data-stage="critic">3. Eleştiri</div>
          <div class="deep-step" data-stage="final">4. Yanıt</div>
        </div>
        <div class="deep-log"></div>
      </details>`
        : "";

    const councilMarkup =
      mode === "council" ? `<div class="council-grid"></div>` : "";

    row.innerHTML = `
      <div class="msg-role-label"><span class="dot"></span><span>BATU-AI</span></div>
      <div class="msg-bubble">
        ${deepMarkup}
        ${councilMarkup}
        <div class="md-body"><span class="stream-cursor"></span></div>
      </div>
      <div class="msg-actions hidden">
        <div class="msg-action-btns">
          <button class="msg-act-btn act-copy">Kopyala</button>
          <button class="msg-act-btn act-like">👍 Beğen</button>
          <button class="msg-act-btn act-correct">✏️ Düzelt</button>
        </div>
        <div class="msg-telemetry"></div>
      </div>
    `;
    els.messagesContainer.appendChild(row);
    scrollChatBottom();
    return row;
  }

  function wireAssistantActions(row, promptText, getResponseText) {
    const actionsEl = row.querySelector(".msg-actions");
    actionsEl.classList.remove("hidden");

    actionsEl.querySelector(".act-copy").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      await navigator.clipboard.writeText(getResponseText());
      btn.textContent = "✓ Kopyalandı";
      setTimeout(() => {
        btn.textContent = "Kopyala";
      }, 1500);
    });

    actionsEl.querySelector(".act-like").addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          action: "approve",
          prompt: promptText,
          response: getResponseText(),
        }),
      });
      if (res.ok) {
        btn.classList.add("liked");
        btn.textContent = "✓ Kaydedildi";
        toast("Yanıt deneyim havuzuna kaydedildi.");
        refreshMemoryAndBenchmark();
      }
    });

    actionsEl.querySelector(".act-correct").addEventListener("click", () => {
      state.pendingCorrectCtx = {
        prompt: promptText,
        response: getResponseText(),
      };
      els.correctTextarea.value = "";
      els.correctModal.classList.remove("hidden");
      els.correctTextarea.focus();
    });
  }

  function updateDeepStage(row, stage, msg) {
    const acc = row.querySelector(".deep-accordion");
    if (!acc) return;
    const lbl = acc.querySelector(".deep-status-label");
    if (lbl && msg) lbl.textContent = msg;

    const logEl = acc.querySelector(".deep-log");
    if (logEl && msg) {
      const line = document.createElement("div");
      line.textContent = `• ${msg}`;
      logEl.appendChild(line);
    }

    const order = ["plan", "sandbox", "critic", "final"];
    const idx = order.indexOf(stage);
    if (idx === -1) return;
    acc.querySelectorAll(".deep-step").forEach((el) => {
      const sIdx = order.indexOf(el.dataset.stage);
      el.classList.toggle("done", sIdx < idx);
      el.classList.toggle("active", sIdx === idx);
    });
  }

  function addCouncilCard(row, role, content) {
    const grid = row.querySelector(".council-grid");
    if (!grid) return;
    let roleClass = "architect";
    if (role.toLowerCase().includes("şüpheci") || role.toLowerCase().includes("skeptic")) {
      roleClass = "skeptic";
    } else if (role.toLowerCase().includes("yargıç") || role.toLowerCase().includes("synthesizer")) {
      roleClass = "judge";
    }
    const card = document.createElement("div");
    card.className = `council-card ${roleClass}`;
    card.innerHTML = `
      <div class="council-card-title">${escapeHtml(role)}</div>
      <div class="md-body">${renderMarkdown(content)}</div>
    `;
    grid.appendChild(card);
    scrollChatBottom();
  }

  async function sendPrompt(explicitPrompt = null, explicitMode = null) {
    if (state.streaming) return;
    const prompt = (explicitPrompt ?? els.promptInput.value).trim();
    if (!prompt) return;

    let effectiveMode = explicitMode || state.chatMode;
    if (prompt.startsWith("/derin ")) effectiveMode = "deep";
    if (prompt.startsWith("/konsey ")) effectiveMode = "council";

    const fileIds = state.attachedFiles.map((f) => f.file_id);
    const fileNames = state.attachedFiles.map((f) => f.filename);

    if (explicitPrompt === null) {
      els.promptInput.value = "";
      els.promptInput.style.height = "auto";
    }
    state.attachedFiles = [];
    renderAttachedFiles();

    appendUserMessage(prompt, fileNames);
    const assistantRow = createAssistantShell(effectiveMode);
    const mdBody = assistantRow.querySelector(".msg-bubble > .md-body");
    const telemetryEl = assistantRow.querySelector(".msg-telemetry");

    state.streaming = true;
    state.abortController = new AbortController();
    els.btnSend.classList.add("hidden");
    els.btnStop.classList.remove("hidden");
    els.pulseDot.classList.add("streaming");

    let fullText = "";
    let councilFinalText = "";
    let renderScheduled = false;

    const scheduleRender = () => {
      if (renderScheduled) return;
      renderScheduled = true;
      requestAnimationFrame(() => {
        renderScheduled = false;
        mdBody.innerHTML =
          renderMarkdown(fullText) + '<span class="stream-cursor"></span>';
        scrollChatBottom();
      });
    };

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: state.abortController.signal,
        body: JSON.stringify({
          prompt,
          mode: effectiveMode,
          session_id: state.currentSessionId,
          file_ids: fileIds,
        }),
      });

      if (!response.ok || !response.body) {
        throw new Error(`HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          for (const line of lines) {
            if (!line.startsWith("data:")) continue;
            const rawJson = line.slice(5).trim();
            if (!rawJson) continue;

            let ev;
            try {
              ev = JSON.parse(rawJson);
            } catch {
              continue;
            }

            if (ev.type === "meta") {
              state.currentSessionId = ev.session_id || state.currentSessionId;
            } else if (ev.type === "status") {
              if (effectiveMode === "deep") {
                updateDeepStage(assistantRow, ev.stage || "progress", ev.message);
              } else {
                const cursorHtml = '<span class="stream-cursor"></span>';
                if (!fullText) {
                  mdBody.innerHTML = `<span class="mono small muted">${escapeHtml(ev.message)}</span> ${cursorHtml}`;
                }
              }
            } else if (ev.type === "council_role") {
              addCouncilCard(assistantRow, ev.role, ev.content);
              if (ev.role.toLowerCase().includes("yargıç")) {
                councilFinalText = ev.content;
              }
            } else if (ev.type === "token") {
              fullText += ev.text || "";
              scheduleRender();
            } else if (ev.type === "done") {
              fullText = fullText || ev.full_text || councilFinalText;
              if (effectiveMode === "deep") {
                updateDeepStage(assistantRow, "final", "Tamamlandı ✓");
              }
              mdBody.innerHTML = effectiveMode === "council" ? "" : renderMarkdown(fullText);
              telemetryEl.textContent = `${ev.model || "batu-ai"} | ${ev.elapsed_s}s | ${ev.tokens_per_sec} tok/sn | Bellek: ${ev.memory_count}`;
              wireAssistantActions(assistantRow, prompt, () => fullText || councilFinalText);
              refreshSessions();
              refreshStatus();
            } else if (ev.type === "error") {
              mdBody.innerHTML = `<div class="empty-note" style="color:#fca5a5;">Hata: ${escapeHtml(ev.message)}</div>`;
              toast(`Hata: ${ev.message}`);
            }
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        mdBody.innerHTML = renderMarkdown(fullText || "_Yanıt kullanıcı tarafından durduruldu._");
        toast("Yanıt akışı durduruldu.");
      } else {
        mdBody.innerHTML = `<div class="empty-note" style="color:#fca5a5;">Bağlantı hatası: ${escapeHtml(err.message)}</div>`;
      }
    } finally {
      state.streaming = false;
      state.abortController = null;
      els.btnSend.classList.remove("hidden");
      els.btnStop.classList.add("hidden");
      els.pulseDot.classList.remove("streaming");
      scrollChatBottom();
    }
  }

  async function switchEngineMode(mode) {
    try {
      const res = await fetch("/api/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode }),
      });
      const data = await res.json();
      state.engineMode = data.engine_mode || mode;
      applyTheme();
      toast(data.message || `Mod: ${state.engineMode}`);
      refreshStatus();
    } catch (err) {
      toast(`Mod değiştirilemedi: ${err.message}`);
    }
  }

  async function runQuickAction(cmd, extra = {}) {
    toast(`${cmd} çalıştırılıyor...`);
    try {
      const res = await fetch(`/api/action/${cmd}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(extra),
      });
      const data = await res.json();
      if (!res.ok) {
        toast(`Hata: ${data.detail || "İşlem başarısız"}`);
        return;
      }

      els.welcomeScreen.classList.add("hidden");
      const row = createAssistantShell("chat");
      const mdBody = row.querySelector(".msg-bubble > .md-body");
      let summaryMd = "";

      if (cmd === "benchmark" && data.report) {
        const r = data.report;
        summaryMd = `### 📊 Benchmark Raporu (\`${r.model}\`)\n- **Skor:** ${r.score_percent.toFixed(1)}% (${r.passed_count}/${r.total_questions})\n- **Ortalama Hız:** ${r.avg_tokens_per_sec.toFixed(1)} tok/sn | **Süre:** ${r.total_elapsed_s.toFixed(1)}s`;
        refreshMemoryAndBenchmark();
        activateRightTab("benchmark");
      } else if (cmd === "evrim" && data.report) {
        const r = data.report;
        summaryMd = `### 🧬 Evrim Motoru Raporu\n- **Durum:** ${r.promoted ? "Terfi Edildi ✓" : r.rolled_back ? "Geri Alındı (Rollback)" : "Tamamlandı"}\n- **Seçilen Örnek:** ${r.selected_examples}\n- **Mesaj:** ${r.message}`;
        refreshMemoryAndBenchmark();
      } else if (cmd === "proje" && data.report) {
        summaryMd = `\`\`\`markdown\n${data.report.context_markdown}\n\`\`\``;
      }

      mdBody.innerHTML = renderMarkdown(summaryMd);
      wireAssistantActions(row, `/${cmd}`, () => summaryMd);
      scrollChatBottom();
    } catch (err) {
      toast(`Eylem hatası: ${err.message}`);
    }
  }

  function renderAttachedFiles() {
    if (!state.attachedFiles.length) {
      els.attachedFilesBar.classList.add("hidden");
      els.attachedFilesBar.innerHTML = "";
      return;
    }
    els.attachedFilesBar.classList.remove("hidden");
    els.attachedFilesBar.innerHTML = state.attachedFiles
      .map(
        (f) => `
      <span class="file-chip">
        <span>📎 ${escapeHtml(f.filename)} (${f.chars} krk)</span>
        <button type="button" data-remove-fid="${escapeHtml(f.file_id)}">×</button>
      </span>`
      )
      .join("");
  }

  async function uploadFiles(fileList) {
    for (const file of fileList) {
      const form = new FormData();
      form.append("file", file);
      try {
        const res = await fetch("/api/upload", { method: "POST", body: form });
        const data = await res.json();
        if (!res.ok) {
          toast(`Dosya hatası: ${data.detail || file.name}`);
          continue;
        }
        state.attachedFiles.push(data);
        renderAttachedFiles();
        toast(`${file.name} bağlama eklendi.`);
      } catch (err) {
        toast(`Yükleme hatası: ${err.message}`);
      }
    }
  }

  async function startNewChat() {
    await fetch("/api/sessions/new", { method: "POST" });
    els.messagesContainer.innerHTML = "";
    els.welcomeScreen.classList.remove("hidden");
    refreshSessions();
    refreshStatus();
  }

  async function loadSession(sessionId) {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
    if (!res.ok) return;
    const data = await res.json();
    state.currentSessionId = data.session_id;
    els.messagesContainer.innerHTML = "";
    els.welcomeScreen.classList.add("hidden");
    (data.messages || []).forEach((m) => {
      if (m.role === "user") {
        appendUserMessage(m.text);
      } else {
        const row = createAssistantShell("chat");
        row.querySelector(".msg-bubble > .md-body").innerHTML = renderMarkdown(m.text);
        wireAssistantActions(row, data.title || "", () => m.text);
      }
    });
    renderSessions();
    scrollChatBottom();
  }

  // Event Listeners
  els.btnModeLocal.addEventListener("click", () => switchEngineMode("local"));
  els.btnModeCloud.addEventListener("click", () => switchEngineMode("cloud"));
  els.btnNewChat.addEventListener("click", startNewChat);
  els.btnDeepMode.addEventListener("click", () => setChatMode("deep"));
  els.btnCouncilMode.addEventListener("click", () => setChatMode("council"));
  els.btnActionEvrim.addEventListener("click", () => runQuickAction("evrim"));
  els.btnActionBenchmark.addEventListener("click", () => runQuickAction("benchmark"));
  els.btnRunBenchRight.addEventListener("click", () => runQuickAction("benchmark"));
  els.btnRunEvrimRight.addEventListener("click", () => runQuickAction("evrim"));
  els.btnActionProje.addEventListener("click", () => runQuickAction("proje", { path: "." }));

  document.querySelectorAll("[data-select-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.chatMode = btn.dataset.selectMode;
      applyTheme();
    });
  });

  document.querySelectorAll(".task-card").forEach((card) => {
    card.addEventListener("click", () => {
      if (card.dataset.action) {
        runQuickAction(card.dataset.action, { path: "." });
        return;
      }
      if (card.dataset.prompt) {
        sendPrompt(card.dataset.prompt, card.dataset.mode || "chat");
      }
    });
  });

  els.btnSend.addEventListener("click", () => sendPrompt());
  els.btnStop.addEventListener("click", () => state.abortController?.abort());

  els.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt();
    }
  });
  els.promptInput.addEventListener("input", () => {
    els.promptInput.style.height = "auto";
    els.promptInput.style.height = `${Math.min(180, els.promptInput.scrollHeight)}px`;
  });

  els.btnAttachFile.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files?.length) uploadFiles(els.fileInput.files);
    els.fileInput.value = "";
  });

  els.attachedFilesBar.addEventListener("click", async (e) => {
    const btn = e.target.closest("[data-remove-fid]");
    if (!btn) return;
    const fid = btn.dataset.removeFid;
    state.attachedFiles = state.attachedFiles.filter((f) => f.file_id !== fid);
    renderAttachedFiles();
    await fetch(`/api/upload/${encodeURIComponent(fid)}`, { method: "DELETE" });
  });

  // Drag and Drop
  let dragCounter = 0;
  window.addEventListener("dragenter", (e) => {
    e.preventDefault();
    dragCounter += 1;
    els.dropOverlay.classList.remove("hidden");
  });
  window.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dragCounter = Math.max(0, dragCounter - 1);
    if (dragCounter === 0) els.dropOverlay.classList.add("hidden");
  });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragCounter = 0;
    els.dropOverlay.classList.add("hidden");
    if (e.dataTransfer?.files?.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  // Sessions click & search
  els.sessionSearchInput.addEventListener("input", renderSessions);
  els.sessionsList.addEventListener("click", async (e) => {
    const delBtn = e.target.closest("[data-del-sid]");
    if (delBtn) {
      e.stopPropagation();
      const sid = delBtn.dataset.delSid;
      const res = await fetch(`/api/sessions/${encodeURIComponent(sid)}`, { method: "DELETE" });
      if (res.ok) {
        toast("Oturum silindi.");
        refreshSessions();
      }
      return;
    }
    const item = e.target.closest("[data-sid]");
    if (item) {
      loadSession(item.dataset.sid);
    }
  });

  // Code Block Copy & Preview delegation
  els.messagesContainer.addEventListener("click", async (e) => {
    const copyBtn = e.target.closest("[data-copy-code]");
    if (copyBtn) {
      const code = decodeURIComponent(copyBtn.dataset.copyCode);
      await navigator.clipboard.writeText(code);
      copyBtn.classList.add("copied");
      copyBtn.textContent = "✓ Kopyalandı";
      setTimeout(() => {
        copyBtn.classList.remove("copied");
        copyBtn.textContent = "Kopyala";
      }, 1500);
      return;
    }
    const previewBtn = e.target.closest("[data-preview-code]");
    if (previewBtn) {
      const code = decodeURIComponent(previewBtn.dataset.previewCode);
      openArtifactPreview(code, previewBtn.dataset.previewLang || "html");
    }
  });

  // Right Tabs & Memory Actions
  document.querySelectorAll(".r-tab").forEach((tab) => {
    tab.addEventListener("click", () => activateRightTab(tab.dataset.tab));
  });

  els.btnAddMemory.addEventListener("click", async () => {
    const fact = els.newMemoryInput.value.trim();
    if (!fact) return;
    const res = await fetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fact, category: "kullanici_notu" }),
    });
    if (res.ok) {
      els.newMemoryInput.value = "";
      toast("Belleğe eklendi.");
      refreshMemoryAndBenchmark();
      refreshStatus();
    }
  });
  els.memorySearchInput.addEventListener("input", renderMemoryAndRules);

  els.btnClearArtifact.addEventListener("click", () => {
    els.artifactFrame.srcdoc = "";
    els.artifactTitle.textContent = "Canlı HTML/JS/SVG Önizleme";
  });

  // Collapse Panels
  els.collapseLeftBtn.addEventListener("click", () => {
    els.appShell.classList.add("left-collapsed");
    els.expandLeftBtn.classList.remove("hidden");
  });
  els.expandLeftBtn.addEventListener("click", () => {
    els.appShell.classList.remove("left-collapsed");
    els.expandLeftBtn.classList.add("hidden");
  });
  els.collapseRightBtn.addEventListener("click", () => {
    els.appShell.classList.add("right-collapsed");
    els.expandRightBtn.classList.remove("hidden");
  });
  els.expandRightBtn.addEventListener("click", () => {
    els.appShell.classList.remove("right-collapsed");
    els.expandRightBtn.classList.add("hidden");
  });

  // Correction Modal
  els.btnCancelCorrect.addEventListener("click", () => {
    els.correctModal.classList.add("hidden");
    state.pendingCorrectCtx = null;
  });
  els.btnSaveCorrect.addEventListener("click", async () => {
    const correction = els.correctTextarea.value.trim();
    if (!correction || !state.pendingCorrectCtx) return;
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        action: "correct",
        prompt: state.pendingCorrectCtx.prompt,
        response: state.pendingCorrectCtx.response,
        correction,
      }),
    });
    els.correctModal.classList.add("hidden");
    state.pendingCorrectCtx = null;
    if (res.ok) {
      toast("Düzeltme ve yeni kural kaydedildi ✓");
      refreshMemoryAndBenchmark();
      refreshStatus();
    }
  });

  // Boot
  applyTheme();
  refreshStatus();
  refreshSessions();
  refreshMemoryAndBenchmark();
  setInterval(refreshStatus, 4000);
})();
