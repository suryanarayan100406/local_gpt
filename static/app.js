const state = {
  conversationId: null,
  conversations: [],
  documents: [],
  pendingImages: [],
  pendingDocIds: [],
  abortController: null,
};

const el = {
  sidebar: document.getElementById("sidebar"),
  toggleSidebarBtn: document.getElementById("toggle-sidebar-btn"),
  newChatBtn: document.getElementById("new-chat-btn"),
  convList: document.getElementById("conversation-list"),
  docList: document.getElementById("document-list"),
  modelSelect: document.getElementById("model-select"),
  ctxSelect: document.getElementById("ctx-select"),
  thinkToggle: document.getElementById("think-toggle"),
  toolsToggle: document.getElementById("tools-toggle"),
  ragToggle: document.getElementById("rag-toggle"),
  themeToggleBtn: document.getElementById("theme-toggle-btn"),
  ollamaDot: document.getElementById("ollama-dot"),
  ollamaStatusText: document.getElementById("ollama-status-text"),
  ollamaRamText: document.getElementById("ollama-ram-text"),
  startOllamaBtn: document.getElementById("start-ollama-btn"),
  freeRamBtn: document.getElementById("free-ram-btn"),
  refreshStatusBtn: document.getElementById("refresh-status-btn"),
  chatScroll: document.getElementById("chat-scroll"),
  welcomeScreen: document.getElementById("welcome-screen"),
  messagesContainer: document.getElementById("messages-container"),
  pendingAttachments: document.getElementById("pending-attachments"),
  dropzoneBanner: document.getElementById("dropzone-banner"),
  chatForm: document.getElementById("chat-form"),
  promptInput: document.getElementById("prompt-input"),
  sendBtn: document.getElementById("send-btn"),
  stopBtn: document.getElementById("stop-btn"),
  imageInput: document.getElementById("image-input"),
  docInput: document.getElementById("doc-input"),
  docSidebarInput: document.getElementById("doc-sidebar-input"),
  quickExtractBtn: document.getElementById("quick-extract-btn"),
  docModal: document.getElementById("doc-modal"),
  modalDocTitle: document.getElementById("modal-doc-title"),
  modalDocBody: document.getElementById("modal-doc-body"),
  closeModalBtn: document.getElementById("close-modal-btn"),
};

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderInlineMarkdown(text) {
  let out = escapeHtml(text);
  out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  return out;
}

function renderMarkdown(raw) {
  if (!raw) return "";
  const blocks = [];
  const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
  let lastIdx = 0;
  let match;

  while ((match = fenceRe.exec(raw)) !== null) {
    if (match.index > lastIdx) {
      blocks.push({ type: "text", value: raw.slice(lastIdx, match.index) });
    }
    blocks.push({ type: "code", lang: match[1] || "text", value: match[2] });
    lastIdx = fenceRe.lastIndex;
  }
  if (lastIdx < raw.length) {
    blocks.push({ type: "text", value: raw.slice(lastIdx) });
  }

  return blocks
    .map((b) => {
      if (b.type === "code") {
        const encoded = encodeURIComponent(b.value);
        return `
          <div class="code-block-wrap">
            <div class="code-block-header">
              <span>${escapeHtml(b.lang)}</span>
              <button type="button" class="btn-ghost btn-xs copy-code-btn" data-code="${encoded}">Copy</button>
            </div>
            <pre><code>${escapeHtml(b.value)}</code></pre>
          </div>
        `;
      }

      const lines = b.value.split("\n");
      const htmlLines = [];
      let inList = false;
      let inTable = false;

      const closeList = () => {
        if (inList) {
          htmlLines.push("</ul>");
          inList = false;
        }
      };
      const closeTable = () => {
        if (inTable) {
          htmlLines.push("</tbody></table>");
          inTable = false;
        }
      };

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        const trimmed = line.trim();

        if (!trimmed) {
          closeList();
          closeTable();
          continue;
        }

        // Markdown table detection
        if (trimmed.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
          closeList();
          const headers = trimmed.replace(/^\|+|\|+$/g, "").split("|").map((c) => renderInlineMarkdown(c.trim()));
          htmlLines.push("<table><thead><tr>" + headers.map((h) => `<th>${h}</th>`).join("") + "</tr></thead><tbody>");
          inTable = true;
          i++; // skip separator line
          continue;
        }
        if (inTable && trimmed.includes("|")) {
          const cols = trimmed.replace(/^\|+|\|+$/g, "").split("|").map((c) => renderInlineMarkdown(c.trim()));
          htmlLines.push("<tr>" + cols.map((c) => `<td>${c}</td>`).join("") + "</tr>");
          continue;
        } else {
          closeTable();
        }

        if (/^#{1,3}\s+/.test(trimmed)) {
          closeList();
          const level = trimmed.match(/^(#{1,3})/)[1].length;
          const body = renderInlineMarkdown(trimmed.replace(/^#{1,3}\s+/, ""));
          htmlLines.push(`<h${level}>${body}</h${level}>`);
          continue;
        }

        if (/^[-*]\s+/.test(trimmed)) {
          if (!inList) {
            htmlLines.push("<ul>");
            inList = true;
          }
          htmlLines.push(`<li>${renderInlineMarkdown(trimmed.replace(/^[-*]\s+/, ""))}</li>`);
          continue;
        }

        closeList();
        htmlLines.push(`<p>${renderInlineMarkdown(trimmed)}</p>`);
      }
      closeList();
      closeTable();
      return htmlLines.join("");
    })
    .join("");
}

function downloadBlob(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function createExtractionCard(ext) {
  const card = document.createElement("div");
  card.className = "extraction-card";

  const header = document.createElement("div");
  header.className = "extraction-header";
  header.innerHTML = `<strong>${escapeHtml(ext.title || "Extracted Data")} (${ext.row_count || (ext.records || []).length} rows)</strong>`;

  const actions = document.createElement("div");
  actions.className = "extraction-actions";

  const jsonBtn = document.createElement("button");
  jsonBtn.type = "button";
  jsonBtn.className = "btn-ghost btn-xs";
  jsonBtn.textContent = "Download JSON";
  jsonBtn.onclick = () => downloadBlob("extracted.json", JSON.stringify(ext.records || [], null, 2), "application/json");

  const csvBtn = document.createElement("button");
  csvBtn.type = "button";
  csvBtn.className = "btn-ghost btn-xs";
  csvBtn.textContent = "Download CSV";
  csvBtn.onclick = () => downloadBlob("extracted.csv", ext.csv || "", "text/csv");

  actions.append(jsonBtn, csvBtn);
  header.appendChild(actions);
  card.appendChild(header);

  const records = ext.records || [];
  const fields = ext.fields || (records[0] ? Object.keys(records[0]) : []);
  if (records.length && fields.length) {
    const tbl = document.createElement("table");
    tbl.innerHTML =
      "<thead><tr>" +
      fields.map((f) => `<th>${escapeHtml(f)}</th>`).join("") +
      "</tr></thead><tbody>" +
      records
        .slice(0, 15)
        .map((r) => "<tr>" + fields.map((f) => `<td>${escapeHtml(r[f] ?? "")}</td>`).join("") + "</tr>")
        .join("") +
      "</tbody>";
    const wrap = document.createElement("div");
    wrap.className = "md-body";
    wrap.appendChild(tbl);
    card.appendChild(wrap);
  }
  return card;
}

async function openDocumentModal(docId, highlightPage = null) {
  const res = await fetch(`/api/documents/${docId}`);
  if (!res.ok) return;
  const data = await res.json();
  el.modalDocTitle.textContent = `${data.document.filename} (${data.document.page_count} pages)`;
  el.modalDocBody.innerHTML = "";
  for (const p of data.pages) {
    const card = document.createElement("div");
    card.className = "doc-page-card";
    if (highlightPage && p.page_number === highlightPage) {
      card.style.borderColor = "var(--accent)";
    }
    card.innerHTML = `<h4>${escapeHtml(p.label)} (Page ${p.page_number})</h4><pre>${escapeHtml(p.text)}</pre>`;
    el.modalDocBody.appendChild(card);
    if (highlightPage && p.page_number === highlightPage) {
      setTimeout(() => card.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    }
  }
  el.docModal.hidden = false;
}

function appendMessageElement(msg) {
  el.welcomeScreen.hidden = true;
  const row = document.createElement("div");
  row.className = `msg-row ${msg.role}`;

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  if (msg.images && msg.images.length) {
    const imgs = document.createElement("div");
    imgs.className = "msg-images";
    for (const src of msg.images) {
      const img = document.createElement("img");
      img.src = src;
      imgs.appendChild(img);
    }
    bubble.appendChild(imgs);
  }

  if (msg.attachments && msg.attachments.length) {
    const atts = document.createElement("div");
    atts.className = "msg-attachments";
    for (const a of msg.attachments) {
      const chip = document.createElement("span");
      chip.className = "chip clickable";
      chip.textContent = `📄 ${a.filename} (${a.page_count}p)`;
      chip.onclick = () => openDocumentModal(a.id);
      atts.appendChild(chip);
    }
    bubble.appendChild(atts);
  }

  const thinkingEl = document.createElement("details");
  thinkingEl.className = "thinking-box";
  thinkingEl.hidden = !msg.thinking;
  thinkingEl.innerHTML = `<summary>Thinking</summary><pre style="white-space:pre-wrap;margin:6px 0 0;">${escapeHtml(msg.thinking || "")}</pre>`;
  bubble.appendChild(thinkingEl);

  const toolsEl = document.createElement("div");
  toolsEl.className = "tool-pills";
  toolsEl.hidden = !(msg.tool_events && msg.tool_events.length);
  for (const t of msg.tool_events || []) {
    const p = document.createElement("span");
    p.className = "tool-pill";
    p.textContent = `⚙ ${t.name}`;
    toolsEl.appendChild(p);
  }
  bubble.appendChild(toolsEl);

  const bodyEl = document.createElement("div");
  bodyEl.className = "md-body";
  bodyEl.innerHTML = renderMarkdown(msg.content || "");
  bubble.appendChild(bodyEl);

  const extrasEl = document.createElement("div");
  for (const ext of msg.extractions || []) {
    extrasEl.appendChild(createExtractionCard(ext));
  }
  if (msg.citations && msg.citations.length) {
    const citeRow = document.createElement("div");
    citeRow.className = "citations-row";
    for (const c of msg.citations) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "chip clickable";
      chip.textContent = `📎 ${c.filename} • p.${c.page_number}`;
      chip.title = c.excerpt || "";
      chip.onclick = () => openDocumentModal(c.doc_id, c.page_number);
      citeRow.appendChild(chip);
    }
    extrasEl.appendChild(citeRow);
  }
  bubble.appendChild(extrasEl);

  row.appendChild(bubble);
  el.messagesContainer.appendChild(row);
  el.chatScroll.scrollTop = el.chatScroll.scrollHeight;

  return { row, bubble, thinkingEl, toolsEl, bodyEl, extrasEl };
}

function renderPendingAttachments() {
  el.pendingAttachments.innerHTML = "";
  state.pendingImages.forEach((img, idx) => {
    const pill = document.createElement("div");
    pill.className = "pending-item";
    pill.innerHTML = `<img src="${img.data_url}" alt="" /><span>${escapeHtml(img.filename)}</span>`;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "item-del-btn";
    rm.textContent = "✕";
    rm.onclick = () => {
      state.pendingImages.splice(idx, 1);
      renderPendingAttachments();
    };
    pill.appendChild(rm);
    el.pendingAttachments.appendChild(pill);
  });

  state.pendingDocIds.forEach((docId, idx) => {
    const doc = state.documents.find((d) => d.id === docId);
    if (!doc) return;
    const pill = document.createElement("div");
    pill.className = "pending-item";
    pill.innerHTML = `<span>📄 ${escapeHtml(doc.filename)} (${doc.page_count}p)</span>`;
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "item-del-btn";
    rm.textContent = "✕";
    rm.onclick = () => {
      state.pendingDocIds.splice(idx, 1);
      renderPendingAttachments();
    };
    pill.appendChild(rm);
    el.pendingAttachments.appendChild(pill);
  });
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (data.ollama_online) {
      el.ollamaDot.className = "status-dot online";
      el.ollamaStatusText.textContent = "Ollama Online";
      el.startOllamaBtn.hidden = true;

      if (data.loaded_models && data.loaded_models.length) {
        const desc = data.loaded_models.map((m) => `${m.name} (${m.size_gb} GB)`).join(", ");
        el.ollamaRamText.textContent = `In RAM: ${desc}`;
      } else {
        el.ollamaRamText.textContent = "In RAM: 0 GB (MATLAB ready)";
      }

      if (data.installed_models && data.installed_models.length) {
        const current = el.modelSelect.value;
        el.modelSelect.innerHTML = "";
        for (const m of data.installed_models) {
          const opt = document.createElement("option");
          opt.value = m.name;
          let label = `${m.name} (${m.size_gb} GB)`;
          if (m.name === "qwen3.5:0.8b") label = `qwen3.5:0.8b — Ultra-Light (${m.size_gb} GB, MATLAB Safe)`;
          if (m.name === "qwen3.5:2b") label = `qwen3.5:2b — Balanced (${m.size_gb} GB, Vision + Tools)`;
          opt.textContent = label;
          el.modelSelect.appendChild(opt);
        }
        if ([...el.modelSelect.options].some((o) => o.value === current)) {
          el.modelSelect.value = current;
        }
      }
      return true;
    } else {
      el.ollamaDot.className = "status-dot offline";
      el.ollamaStatusText.textContent = "Ollama Offline";
      el.ollamaRamText.textContent = "Start Ollama when ready to chat";
      el.startOllamaBtn.hidden = false;
      return false;
    }
  } catch {
    el.ollamaDot.className = "status-dot offline";
    el.ollamaStatusText.textContent = "App Disconnected";
    return false;
  }
}

async function loadConversations() {
  const res = await fetch("/api/conversations");
  state.conversations = await res.json();
  el.convList.innerHTML = "";
  for (const c of state.conversations) {
    const item = document.createElement("div");
    item.className = `nav-item ${c.id === state.conversationId ? "active" : ""}`;
    item.innerHTML = `<span class="nav-item-title">${escapeHtml(c.title)}</span>`;
    item.onclick = () => selectConversation(c.id);

    const del = document.createElement("button");
    del.className = "item-del-btn";
    del.textContent = "✕";
    del.title = "Delete chat";
    del.onclick = async (ev) => {
      ev.stopPropagation();
      await fetch(`/api/conversations/${c.id}`, { method: "DELETE" });
      if (state.conversationId === c.id) {
        startNewChat();
      }
      await loadConversations();
    };
    item.appendChild(del);
    el.convList.appendChild(item);
  }
}

async function loadDocuments() {
  const res = await fetch("/api/documents");
  state.documents = await res.json();
  el.docList.innerHTML = "";
  for (const d of state.documents) {
    const item = document.createElement("div");
    item.className = "nav-item";
    item.innerHTML = `<span class="nav-item-title" title="${escapeHtml(d.filename)}">📄 ${escapeHtml(d.filename)}</span><span class="nav-item-meta">${d.page_count}p</span>`;
    item.onclick = () => openDocumentModal(d.id);

    const attachBtn = document.createElement("button");
    attachBtn.className = "item-del-btn";
    attachBtn.textContent = "+";
    attachBtn.title = "Attach to current prompt";
    attachBtn.onclick = (ev) => {
      ev.stopPropagation();
      if (!state.pendingDocIds.includes(d.id)) {
        state.pendingDocIds.push(d.id);
        renderPendingAttachments();
      }
    };

    const del = document.createElement("button");
    del.className = "item-del-btn";
    del.textContent = "✕";
    del.title = "Delete document";
    del.onclick = async (ev) => {
      ev.stopPropagation();
      await fetch(`/api/documents/${d.id}`, { method: "DELETE" });
      state.pendingDocIds = state.pendingDocIds.filter((id) => id !== d.id);
      renderPendingAttachments();
      await loadDocuments();
    };
    item.append(attachBtn, del);
    el.docList.appendChild(item);
  }
}

async function selectConversation(convId) {
  state.conversationId = convId;
  const res = await fetch(`/api/conversations/${convId}`);
  if (!res.ok) return;
  const data = await res.json();
  el.messagesContainer.innerHTML = "";
  if (data.messages.length === 0) {
    el.welcomeScreen.hidden = false;
  } else {
    for (const m of data.messages) {
      appendMessageElement(m);
    }
  }
  await loadConversations();
}

function startNewChat() {
  state.conversationId = null;
  el.messagesContainer.innerHTML = "";
  el.welcomeScreen.hidden = false;
  loadConversations();
}

async function uploadFiles(files) {
  for (const file of files) {
    const lower = file.name.toLowerCase();
    const isImage = /\.(png|jpg|jpeg|webp|gif|bmp)$/.test(lower);
    const form = new FormData();
    form.append("file", file);

    if (isImage) {
      const res = await fetch("/api/upload/image", { method: "POST", body: form });
      if (res.ok) {
        const data = await res.json();
        state.pendingImages.push(data);
        renderPendingAttachments();
      } else {
        const err = await res.json();
        alert(err.detail || "Image upload failed");
      }
    } else {
      form.append("embed", "true");
      const res = await fetch("/api/upload/document", { method: "POST", body: form });
      if (res.ok) {
        const doc = await res.json();
        await loadDocuments();
        state.pendingDocIds.push(doc.id);
        // If scanned PDF pages were rendered, attach up to 2 as vision images automatically
        for (const sc of (doc.scanned_images || []).slice(0, 2)) {
          state.pendingImages.push({
            filename: sc.filename,
            base64: sc.base64,
            data_url: sc.data_url,
          });
        }
        renderPendingAttachments();
      } else {
        const err = await res.json();
        alert(err.detail || "Document upload failed");
      }
    }
  }
}

async function sendPrompt(ev) {
  if (ev) ev.preventDefault();
  if (state.abortController) return;

  const text = el.promptInput.value.trim();
  if (!text && state.pendingImages.length === 0 && state.pendingDocIds.length === 0) {
    return;
  }

  const imagesToSend = [...state.pendingImages];
  const docIdsToSend = [...state.pendingDocIds];
  const attachedDocsMeta = docIdsToSend
    .map((id) => state.documents.find((d) => d.id === id))
    .filter(Boolean);

  el.promptInput.value = "";
  el.promptInput.style.height = "auto";
  state.pendingImages = [];
  state.pendingDocIds = [];
  renderPendingAttachments();

  appendMessageElement({
    role: "user",
    content: text || "Analyze attached files.",
    images: imagesToSend.map((i) => i.data_url),
    attachments: attachedDocsMeta,
  });

  const assistantUI = appendMessageElement({
    role: "assistant",
    content: "_Thinking..._",
    thinking: "",
    tool_events: [],
    citations: [],
    extractions: [],
  });

  state.abortController = new AbortController();
  el.sendBtn.hidden = true;
  el.stopBtn.hidden = false;

  let accText = "";
  let accThink = "";

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.abortController.signal,
      body: JSON.stringify({
        conversation_id: state.conversationId,
        message: text,
        model: el.modelSelect.value,
        think: el.thinkToggle.checked,
        use_tools: el.toolsToggle.checked,
        use_rag: el.ragToggle.checked,
        num_ctx: Number(el.ctxSelect.value),
        keep_alive: "2m",
        doc_ids: docIdsToSend,
        images: imagesToSend,
      }),
    });

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const line = frame.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const evt = JSON.parse(line.slice(6));

        if (evt.type === "meta") {
          state.conversationId = evt.conversation_id;
          loadConversations();
        } else if (evt.type === "thinking") {
          accThink += evt.delta;
          assistantUI.thinkingEl.hidden = false;
          assistantUI.thinkingEl.querySelector("pre").textContent = accThink;
        } else if (evt.type === "token") {
          accText += evt.delta;
          assistantUI.bodyEl.innerHTML = renderMarkdown(accText);
          el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
        } else if (evt.type === "tool_start") {
          assistantUI.toolsEl.hidden = false;
          const p = document.createElement("span");
          p.className = "tool-pill";
          p.textContent = `⚙ ${evt.name}...`;
          assistantUI.toolsEl.appendChild(p);
        } else if (evt.type === "tool_end") {
          const pills = assistantUI.toolsEl.querySelectorAll(".tool-pill");
          if (pills.length) {
            pills[pills.length - 1].textContent = `✓ ${evt.name}`;
          }
        } else if (evt.type === "extraction") {
          assistantUI.extrasEl.appendChild(createExtractionCard(evt.extraction));
        } else if (evt.type === "error" || evt.type === "warning") {
          accText += (accText ? "\n\n" : "") + `> **Notice:** ${evt.message}`;
          assistantUI.bodyEl.innerHTML = renderMarkdown(accText);
        } else if (evt.type === "done") {
          if (evt.citations && evt.citations.length) {
            const citeRow = document.createElement("div");
            citeRow.className = "citations-row";
            for (const c of evt.citations) {
              const chip = document.createElement("button");
              chip.type = "button";
              chip.className = "chip clickable";
              chip.textContent = `📎 ${c.filename} • p.${c.page_number}`;
              chip.title = c.excerpt || "";
              chip.onclick = () => openDocumentModal(c.doc_id, c.page_number);
              citeRow.appendChild(chip);
            }
            assistantUI.extrasEl.appendChild(citeRow);
          }
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      assistantUI.bodyEl.innerHTML = renderMarkdown(accText + "\n\n_[Stopped by user]_");
    } else {
      assistantUI.bodyEl.innerHTML = renderMarkdown(`> **Error:** ${err.message}`);
    }
  } finally {
    state.abortController = null;
    el.sendBtn.hidden = false;
    el.stopBtn.hidden = true;
    await loadConversations();
    await refreshStatus();
  }
}

// Event wiring
el.toggleSidebarBtn.onclick = () => el.sidebar.classList.toggle("collapsed");
el.newChatBtn.onclick = startNewChat;
el.themeToggleBtn.onclick = () => {
  document.body.classList.toggle("light");
  document.body.classList.toggle("dark");
};

el.refreshStatusBtn.onclick = refreshStatus;
el.freeRamBtn.onclick = async () => {
  await fetch("/api/ollama/unload", { method: "POST" });
  await refreshStatus();
};
el.startOllamaBtn.onclick = async () => {
  el.startOllamaBtn.disabled = true;
  el.ollamaStatusText.textContent = "Starting Ollama...";
  try {
    await fetch("/api/ollama/start", { method: "POST" });
    for (let attempt = 0; attempt < 6; attempt++) {
      await new Promise((r) => setTimeout(r, 1300));
      if (await refreshStatus()) break;
    }
  } finally {
    el.startOllamaBtn.disabled = false;
  }
};

el.imageInput.onchange = (e) => {
  uploadFiles(e.target.files);
  e.target.value = "";
};
el.docInput.onchange = (e) => {
  uploadFiles(e.target.files);
  e.target.value = "";
};
el.docSidebarInput.onchange = (e) => {
  uploadFiles(e.target.files);
  e.target.value = "";
};

el.quickExtractBtn.onclick = () => {
  el.promptInput.value =
    "Extract all structured fields/rows from the attached file or image and call extract_structured_json so I can download JSON and CSV.";
  el.promptInput.focus();
};

el.chatForm.onsubmit = sendPrompt;
el.stopBtn.onclick = () => state.abortController?.abort();

el.promptInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendPrompt();
  }
});

el.promptInput.addEventListener("input", () => {
  el.promptInput.style.height = "auto";
  el.promptInput.style.height = Math.min(el.promptInput.scrollHeight, 180) + "px";
});

// Paste image directly from clipboard (Ctrl+V)
document.addEventListener("paste", (e) => {
  const items = e.clipboardData?.items || [];
  const files = [];
  for (const item of items) {
    if (item.kind === "file") {
      const f = item.getAsFile();
      if (f) files.push(f);
    }
  }
  if (files.length) uploadFiles(files);
});

// Drag & drop files anywhere on main area
document.addEventListener("dragover", (e) => {
  e.preventDefault();
  el.dropzoneBanner.hidden = false;
});
document.addEventListener("dragleave", (e) => {
  if (e.relatedTarget === null) el.dropzoneBanner.hidden = true;
});
document.addEventListener("drop", (e) => {
  e.preventDefault();
  el.dropzoneBanner.hidden = true;
  if (e.dataTransfer?.files?.length) uploadFiles(e.dataTransfer.files);
});

// Preset cards & code copy delegation
document.addEventListener("click", (e) => {
  const preset = e.target.closest(".preset-card");
  if (preset) {
    el.promptInput.value = preset.dataset.prompt || "";
    el.promptInput.focus();
  }
  const copyBtn = e.target.closest(".copy-code-btn");
  if (copyBtn) {
    navigator.clipboard.writeText(decodeURIComponent(copyBtn.dataset.code || ""));
    copyBtn.textContent = "Copied!";
    setTimeout(() => (copyBtn.textContent = "Copy"), 1200);
  }
});

el.closeModalBtn.onclick = () => (el.docModal.hidden = true);
el.docModal.querySelector(".modal-backdrop").onclick = () => (el.docModal.hidden = true);

// Init
refreshStatus();
loadConversations();
loadDocuments();
setInterval(refreshStatus, 15000);
