const SESSION_KEY = "mama-care-session-id";

const PROMPTS = [
  "What are danger signs in pregnancy?",
  "Why is folic acid important?",
  "How often are prenatal visits?",
  "When should I feel baby move?",
];

const messagesEl = document.getElementById("messages");
const composer = document.getElementById("composer");
const inputEl = document.getElementById("questionInput");
const sendBtn = document.getElementById("sendBtn");
const promptRow = document.getElementById("promptRow");
const reportFileInput = document.getElementById("reportFile");
const reportList = document.getElementById("reportList");
const uploadNote = document.getElementById("uploadNote");

function getSessionId() {
  let id = sessionStorage.getItem(SESSION_KEY);
  if (!id) {
    id = crypto.randomUUID();
    sessionStorage.setItem(SESSION_KEY, id);
  }
  return id;
}

function apiHeaders(json = true) {
  const headers = { "X-MAMA-Session-Id": getSessionId() };
  if (json) headers["Content-Type"] = "application/json";
  return headers;
}

function escapeHtml(text) {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatInline(text) {
  let html = escapeHtml(text);
  html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/\[(\d+)\]/g, '<sup class="cite">[$1]</sup>');
  return html;
}

/** Markdown-lite: headings, lists, paragraphs — no raw # in the UI. */
function formatAnswer(raw) {
  const lines = raw.trim().split("\n");
  const out = [];
  let listItems = [];
  let paraLines = [];

  const flushList = () => {
    if (!listItems.length) return;
    out.push(`<ul>${listItems.map((li) => `<li>${formatInline(li)}</li>`).join("")}</ul>`);
    listItems = [];
  };

  const flushPara = () => {
    if (!paraLines.length) return;
    const joined = paraLines.map((l) => formatInline(l)).join("<br />");
    out.push(`<p>${joined}</p>`);
    paraLines = [];
  };

  const flushAll = () => {
    flushList();
    flushPara();
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushAll();
      continue;
    }

    const h3 = trimmed.match(/^###\s+(.+)$/);
    const h2 = trimmed.match(/^##\s+(.+)$/);
    const h1 = trimmed.match(/^#\s+(.+)$/);
    const bullet = trimmed.match(/^[-*]\s+(.+)$/);

    if (h3) {
      flushAll();
      out.push(`<h3 class="answer-h">${formatInline(h3[1])}</h3>`);
      continue;
    }
    if (h2) {
      flushAll();
      out.push(`<h2 class="answer-h">${formatInline(h2[1])}</h2>`);
      continue;
    }
    if (h1) {
      flushAll();
      out.push(`<h2 class="answer-h answer-h1">${formatInline(h1[1])}</h2>`);
      continue;
    }
    if (bullet) {
      flushPara();
      listItems.push(bullet[1]);
      continue;
    }

    flushList();
    paraLines.push(trimmed);
  }

  flushAll();
  return out.join("");
}

function scrollToBottom() {
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function addMessage(kind, contentHtml, extra = "") {
  const div = document.createElement("div");
  div.className = `msg msg-${kind}`;
  div.innerHTML = contentHtml + extra;
  messagesEl.appendChild(div);
  scrollToBottom();
  return div;
}

function showWelcome() {
  addMessage(
    "bot",
    `<p>Hi there! 💗 I’m <strong>MAMA Care</strong> — trusted pregnancy guides, plus <strong>your own report</strong> when you upload it.</p>
     <p>Use <strong>Add my report</strong> for lab results or clinic PDFs. That file stays private to this chat and is removed when you leave. I’m not a doctor—seek urgent care when needed.</p>`
  );
}

function setPrompts() {
  promptRow.innerHTML = "";
  PROMPTS.forEach((text) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = text.replace(/\?$/, "");
    btn.addEventListener("click", () => {
      inputEl.value = text;
      inputEl.focus();
      composer.requestSubmit();
    });
    promptRow.appendChild(btn);
  });
}

function showTyping() {
  const el = document.createElement("div");
  el.className = "msg msg-bot msg-typing";
  el.id = "typing";
  el.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span>';
  messagesEl.appendChild(el);
  scrollToBottom();
}

function hideTyping() {
  document.getElementById("typing")?.remove();
}

function buildSourcesHtml(sources, visualSources, personalSources) {
  const sections = [];
  if (personalSources?.length) {
    const items = personalSources
      .map((s) => {
        const label = escapeHtml(s.citation || s.source_pdf || "Your report");
        return `<li><span>[${s.ref}] ${label}</span> <em>(your upload)</em></li>`;
      })
      .join("");
    sections.push(
      `<details class="sources" open><summary>Your report (${personalSources.length})</summary><ul class="source-list">${items}</ul></details>`
    );
  }

  const guide = [...(sources || []), ...(visualSources || [])];
  if (guide.length) {
    const items = guide
      .map((s) => {
        const label = escapeHtml(s.citation || s.source_pdf || "Source");
        const img = s.image_url
          ? `<img class="source-thumb" src="${escapeHtml(s.image_url)}" alt="Guide illustration" loading="lazy" />`
          : "";
        return `<li><span>[${s.ref}] ${label}</span>${img}</li>`;
      })
      .join("");
    sections.push(
      `<details class="sources"><summary>Pregnancy guides (${guide.length})</summary><ul class="source-list">${items}</ul></details>`
    );
  }

  return sections.join("");
}

function renderReportList(documents) {
  reportList.innerHTML = "";
  if (!documents?.length) {
    uploadNote.textContent = "Private to you · deleted when you close this chat";
    return;
  }
  uploadNote.textContent = `${documents.length} report(s) active for personalised answers`;
  documents.forEach((doc) => {
    const li = document.createElement("li");
    li.textContent = `${doc.filename} · ${doc.pages_indexed} pp · ${doc.chunk_count} excerpts`;
    reportList.appendChild(li);
  });
}

async function refreshSessionDocuments() {
  try {
    const res = await fetch("/v1/session/documents", { headers: apiHeaders(false) });
    if (!res.ok) return;
    const data = await res.json();
    renderReportList(data.documents);
  } catch {
    /* offline / warming */
  }
}

async function uploadReport(file) {
  const fd = new FormData();
  fd.append("file", file);

  const res = await fetch("/v1/session/documents", {
    method: "POST",
    headers: apiHeaders(false),
    body: fd,
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail || res.statusText || "Upload failed";
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }

  await refreshSessionDocuments();
  addMessage(
    "bot",
    `<p>Got it 🔒 <strong>${escapeHtml(data.filename)}</strong> is loaded for this chat only. Ask about your results and I’ll use exact lines from your report plus our guides.</p>`
  );
  return data;
}

async function clearSessionOnExit() {
  try {
    await fetch("/v1/session", { method: "DELETE", headers: apiHeaders(false), keepalive: true });
  } catch {
    /* tab closing */
  }
  sessionStorage.removeItem(SESSION_KEY);
}

async function ask(question) {
  const res = await fetch("/v1/ask", {
    method: "POST",
    headers: apiHeaders(),
    body: JSON.stringify({
      question,
      k: 6,
      k_personal: 4,
      mode: "hybrid",
      include_visual: true,
      k_visual: 2,
    }),
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail || res.statusText || "Request failed";
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

async function onSubmit(e) {
  e.preventDefault();
  const question = inputEl.value.trim();
  if (!question) return;

  inputEl.value = "";
  inputEl.style.height = "auto";
  sendBtn.disabled = true;
  promptRow.style.display = "none";

  addMessage("user", escapeHtml(question));
  showTyping();

  try {
    const data = await ask(question);
    hideTyping();
    const body = formatAnswer(data.answer || "No answer returned.");
    const sources = data.safety_redirect
      ? ""
      : buildSourcesHtml(data.sources, data.visual_sources, data.personal_sources);
    addMessage("bot", body, sources);
  } catch (err) {
    hideTyping();
    addMessage("error", escapeHtml(err.message || "Something went wrong. Try again in a moment."));
    promptRow.style.display = "flex";
  } finally {
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

function autoResizeTextarea() {
  inputEl.style.height = "auto";
  inputEl.style.height = `${Math.min(inputEl.scrollHeight, 120)}px`;
}

reportFileInput.addEventListener("change", async () => {
  const file = reportFileInput.files?.[0];
  reportFileInput.value = "";
  if (!file) return;
  try {
    sendBtn.disabled = true;
    await uploadReport(file);
  } catch (err) {
    addMessage("error", escapeHtml(err.message || "Could not read that PDF."));
  } finally {
    sendBtn.disabled = false;
  }
});

composer.addEventListener("submit", onSubmit);
inputEl.addEventListener("input", autoResizeTextarea);
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    composer.requestSubmit();
  }
});

window.addEventListener("pagehide", () => {
  clearSessionOnExit();
});

getSessionId();
showWelcome();
setPrompts();
refreshSessionDocuments();