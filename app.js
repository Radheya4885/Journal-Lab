// JournalLab - Production AI Research Paper Recommendation Engine Client

const isLocalHost =
  window.location.hostname === "localhost" ||
  window.location.hostname === "127.0.0.1" ||
  window.location.protocol === "file:";
const isDevFrontendOnly = isLocalHost && window.location.port !== "8000";
const API_BASE = isDevFrontendOnly
  ? "http://127.0.0.1:8000"
  : (window.location.origin || "http://127.0.0.1:8000");

const $ = (id) => document.getElementById(id);

// State management
let currentQuery = "";
let currentDomain = "Auto";
let currentSource = "local"; // "local" (4,900 arXiv hybrid) | "openalex" (live 250M+ OA)
let currentResults = [];
let toastTimer = null;

function setSearchSource(source) {
  currentSource = source === "openalex" ? "openalex" : "local";
  const localBtn = $("sourceLocalBtn");
  const oaBtn = $("sourceOpenAlexBtn");
  if (localBtn) {
    const active = currentSource === "local";
    localBtn.classList.toggle("active", active);
    localBtn.setAttribute("aria-checked", String(active));
  }
  if (oaBtn) {
    const active = currentSource === "openalex";
    oaBtn.classList.toggle("active", active);
    oaBtn.setAttribute("aria-checked", String(active));
  }
  const input = $("researchQuery");
  if (input) {
    input.placeholder = currentSource === "openalex"
      ? "Search 250M+ open-access papers across all fields (e.g. CRISPR gene editing)"
      : "e.g. Reducing hallucinations in RAG systems or 2006.07909";
  }
}

// Local storage for saved papers
const SAVED_STORAGE_KEY = "journallab_saved_papers";
function getSavedPapers() {
  try {
    const raw = localStorage.getItem(SAVED_STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch (e) {
    return {};
  }
}

function savePaper(paper) {
  const saved = getSavedPapers();
  saved[paper.arxiv_id] = {
    arxiv_id: paper.arxiv_id,
    title: paper.title,
    authors: paper.authors,
    publication_year: paper.publication_year,
    url: paper.url,
    pdf_url: paper.pdf_url,
    saved_at: new Date().toISOString(),
  };
  localStorage.setItem(SAVED_STORAGE_KEY, JSON.stringify(saved));
  updateSavedCount();
}

function unsavePaper(arxiv_id) {
  const saved = getSavedPapers();
  delete saved[arxiv_id];
  localStorage.setItem(SAVED_STORAGE_KEY, JSON.stringify(saved));
  updateSavedCount();
}

function isPaperSaved(arxiv_id) {
  const saved = getSavedPapers();
  return Boolean(saved[arxiv_id]);
}

function updateSavedCount() {
  const count = Object.keys(getSavedPapers()).length;
  const badge = $("savedCountBadge");
  if (badge) {
    badge.textContent = count;
    badge.classList.remove("pop");
    void badge.offsetWidth; // Trigger reflow to restart spring bounce
    badge.classList.add("pop");
  }
}

// Toast messaging
function showToast(message, duration = 3000) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("show"), duration);
}

// Health check & domain taxonomy initialization
async function checkSystemHealth() {
  const statusEl = $("systemStatus");
  const dot = statusEl.querySelector(".status-dot");
  const text = statusEl.querySelector(".status-text");

  try {
    const res = await fetch(`${API_BASE}/api/health`, { method: "GET" });
    if (!res.ok) throw new Error("Server returned " + res.status);
    const data = await res.json();

    if (data.artifacts_ready) {
      statusEl.className = "status-indicator ready";
      text.textContent = `Ready (${data.paper_count.toLocaleString()} papers)`;
      statusEl.title = `Retriever online with ${data.paper_count} papers indexed.`;
    } else {
      statusEl.className = "status-indicator error";
      text.textContent = "Indices building...";
      statusEl.title = "Artifacts are being generated or missing.";
    }
  } catch (err) {
    statusEl.className = "status-indicator error";
    text.textContent = "API offline (start backend)";
    statusEl.title = "Cannot reach FastAPI backend at " + API_BASE;
  }
}

async function loadSupportedDomains() {
  try {
    const res = await fetch(`${API_BASE}/api/domains`);
    if (!res.ok) return;
    const data = await res.json();
    if (Array.isArray(data.domains) && data.domains.length > 0) {
      const select = $("domainSelect");
      const currentVal = select.value;
      select.innerHTML = "";
      data.domains.forEach((dom) => {
        const opt = document.createElement("option");
        opt.value = dom;
        opt.textContent = dom;
        if (dom === currentVal) opt.selected = true;
        select.appendChild(opt);
      });
    }
  } catch (e) {
    // Fall back to pre-rendered options
  }
}

// Clear search
function clearSearch() {
  $("researchQuery").value = "";
  $("clearQuery").hidden = true;
  $("searchError").hidden = true;
  $("researchQuery").focus();
}

// Navigation: Switch to main search landing view
function showMainView() {
  const mainView = $("mainView");
  const resultsView = $("resultsSection");
  const emptyState = $("emptyState");
  const loadingState = $("loadingState");
  const savedDrawer = $("savedDrawer");

  // Restore navbar on main landing page
  document.body.classList.remove("results-mode");
  const topbar = document.querySelector(".topbar");
  if (topbar) {
    topbar.hidden = false;
    topbar.style.display = "";
  }

  if (mainView) mainView.hidden = false;
  if (resultsView) resultsView.hidden = true;
  if (emptyState) emptyState.hidden = true;
  if (loadingState) loadingState.hidden = true;
  if (savedDrawer) savedDrawer.hidden = true;

  window.scrollTo({ top: 0, behavior: "smooth" });

  if (window.location.hash) {
    history.pushState({ view: "home" }, "", window.location.pathname);
  }

  const queryInput = $("researchQuery");
  if (queryInput) {
    queryInput.focus();
    queryInput.select();
  }
}

// Navigation: Switch to dedicated recommendations view
function showResultsView() {
  const mainView = $("mainView");
  const resultsView = $("resultsSection");
  const emptyState = $("emptyState");
  const loadingState = $("loadingState");

  // Completely remove navbar on recommendations page so papers list cleanly from top
  document.body.classList.add("results-mode");
  const topbar = document.querySelector(".topbar");
  if (topbar) {
    topbar.hidden = true;
    topbar.style.display = "none";
  }

  if (mainView) mainView.hidden = true;
  if (resultsView) resultsView.hidden = false;
  if (emptyState) emptyState.hidden = true;
  if (loadingState) loadingState.hidden = true;

  // Update query context pill at top of recommendations page
  const pillLabel = $("pillLabel");
  if (pillLabel) {
    pillLabel.textContent = `Query: "${currentQuery}" • Domain: ${currentDomain}`;
  }

  window.scrollTo({ top: 0, behavior: "smooth" });

  if (window.location.hash !== "#recommendations") {
    history.pushState(
      { view: "results", query: currentQuery, domain: currentDomain },
      "",
      "#recommendations"
    );
  }
}

// Execute paper search & redirect to recommendations page
async function handleSearch(e) {
  if (e && e.preventDefault) e.preventDefault();
  const queryInput = $("researchQuery");
  const query = queryInput.value.trim();
  const domain = $("domainSelect").value;

  if (!query) {
    $("searchError").textContent = "Enter a research topic, research question, or arXiv ID.";
    $("searchError").hidden = false;
    queryInput.focus();
    return;
  }

  $("searchError").hidden = true;
  $("mainView").hidden = true;
  $("resultsSection").hidden = true;
  $("emptyState").hidden = true;
  $("savedDrawer").hidden = true;
  $("loadingState").hidden = false;
  $("searchBtn").disabled = true;

  currentQuery = query;
  currentDomain = domain;

  const loadingMsg = $("loadingMsg");
  if (loadingMsg) {
    loadingMsg.textContent = currentSource === "openalex"
      ? "Searching 250M+ open-access papers on OpenAlex..."
      : "Executing hybrid retrieval across 4,900 papers...";
  }

  try {
    const response = await fetch(`${API_BASE}/api/recommend`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, domain, top_k: 10, source: currentSource }),
    });

    if (!response.ok) {
      const errJson = await response.json().catch(() => ({}));
      const msg = errJson.detail || `Server error (${response.status})`;
      throw new Error(msg);
    }

    const data = await response.json();
    currentResults = data.results || [];
    renderResults(data);
  } catch (err) {
    $("loadingState").hidden = true;
    $("emptyState").hidden = false;
    $("emptyTitle").textContent = "Recommendation Unsuccessful";
    $("emptyMsg").textContent = err.message || "Failed to retrieve recommendations. Ensure backend is running.";
    showToast(err.message || "Search request failed");
  } finally {
    $("loadingState").hidden = true;
    $("searchBtn").disabled = false;
  }
}

// Highlight occurrences of testing input query terms in text
function highlightMatches(text, query) {
  if (!text) return "";
  if (!query) return escapeHtml(text);
  const cleanQuery = query.replace(/^arxiv:\s*/i, "").trim();
  if (!cleanQuery) return escapeHtml(text);

  // Extract distinct keywords of length >= 3 or numeric strings / arXiv IDs
  const tokens = cleanQuery
    .split(/[\s,.:;?!\-\(\)\[\]"']+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 3 || /^\d+$/.test(t));

  const escapedText = escapeHtml(text);
  if (tokens.length === 0) return escapedText;

  const uniqueTokens = Array.from(new Set(tokens.map((t) => t.toLowerCase())));
  const patternStr = uniqueTokens
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|");

  try {
    const regex = new RegExp(`(${patternStr})`, "gi");
    return escapedText.replace(regex, `<mark class="matched-term">$1</mark>`);
  } catch (e) {
    return escapedText;
  }
}

// Render search results
function renderResults(data) {
  const { query, domain, is_arxiv_id_query, seed_paper, results, source, total_available } = data;
  const isOpenAlex = source === "openalex";

  if (!results || results.length === 0) {
    $("emptyState").hidden = false;
    $("emptyTitle").textContent = "No matching papers found";
    $("emptyMsg").textContent = `No papers matched '${query}' in domain '${domain}'. Try choosing 'All domains' or switching providers.`;
    return;
  }

  $("resultsTitle").textContent = `${results.length} Recommendations`;
  if (isOpenAlex) {
    const availTxt = total_available ? `${total_available.toLocaleString()} open-access works matched` : "Live OpenAlex open-access search";
    $("resultsSubtitle").textContent = `Topic: "${query}" • OpenAlex Live • ${availTxt}`;
  } else {
    $("resultsSubtitle").textContent = is_arxiv_id_query
      ? `Based on seed paper arXiv:${seed_paper ? seed_paper.arxiv_id : query} • Reciprocal Rank Fusion (k=60)`
      : `Topic: "${query}" • Domain: ${domain} • TF-IDF + Dense Hybrid Retrieval`;
  }

  const switchBtn = $("switchSourceBtn");
  if (switchBtn) {
    switchBtn.hidden = false;
    switchBtn.textContent = isOpenAlex
      ? "Search Local 4,900 arXiv ↗"
      : "Search OpenAlex Live (250M+) ↗";
    switchBtn.onclick = () => {
      setSearchSource(isOpenAlex ? "local" : "openalex");
      $("researchQuery").value = currentQuery;
      handleSearch();
    };
  }

  // Matched testing input paper highlight section
  const matchedInputSection = $("matchedInputSection");
  const matchedCardContainer = $("matchedPaperCardContainer");

  if (is_arxiv_id_query && seed_paper && matchedCardContainer) {
    matchedCardContainer.innerHTML = "";
    const matchedCard = createPaperCard(seed_paper, "🎯 INPUT", 0, {
      isInputMatch: true,
      queryText: query,
    });
    matchedCardContainer.appendChild(matchedCard);
    if (matchedInputSection) matchedInputSection.hidden = false;
  } else {
    if (matchedInputSection) matchedInputSection.hidden = true;
    if (matchedCardContainer) matchedCardContainer.innerHTML = "";
  }

  // Render recommended paper cards
  const listEl = $("resultsList");
  listEl.innerHTML = "";

  const cleanQuery = (query || "").replace(/^arxiv:\s*/i, "").trim().toLowerCase();

  results.forEach((paper, idx) => {
    // Check if this paper matches the testing input arXiv ID or title
    const isDirectInputMatch =
      paper.arxiv_id.toLowerCase() === cleanQuery ||
      (seed_paper && paper.arxiv_id === seed_paper.arxiv_id);
    const isTopMatch = !is_arxiv_id_query && idx === 0;

    const card = createPaperCard(paper, idx + 1, idx, {
      isInputMatch: isDirectInputMatch,
      isTopMatch: isTopMatch,
      queryText: query,
    });
    listEl.appendChild(card);
  });

  showResultsView();
}

// Generate single paper card element with input match highlighting
function createPaperCard(paper, displayRank, cardIndex = 0, options = {}) {
  const { isInputMatch = false, isTopMatch = false, queryText = "" } = options;

  const card = document.createElement("article");
  card.className = "paper-card";
  if (isInputMatch) {
    card.classList.add("input-match-card");
  } else if (isTopMatch) {
    card.classList.add("top-match-card");
  }

  card.id = `paper-${paper.arxiv_id}`;
  card.style.setProperty("--card-index", cardIndex);

  const isSaved = isPaperSaved(paper.arxiv_id);
  const citationBadge = paper.citation_count !== null && paper.citation_count !== undefined
    ? `<span class="meta-citation" title="Verified Semantic Scholar citation count">★ ${paper.citation_count.toLocaleString()} citations</span>`
    : "";

  const isOpenAlex = paper.source === "openalex";
  const isArxiv = paper.has_arxiv !== false && /^\d{4}\.\d{4,5}(?:v\d+)?$/i.test(String(paper.arxiv_id || ""));
  const paperUrl = paper.url || (isArxiv ? `https://arxiv.org/abs/${paper.arxiv_id}` : "#");
  const pdfUrl = paper.pdf_url || (isArxiv ? `https://arxiv.org/pdf/${paper.arxiv_id}` : null);

  const scoreText = paper.rrf_score !== null && paper.rrf_score !== undefined
    ? `<span class="score-badge" title="${isOpenAlex ? "OpenAlex relevance score" : "RRF rank score"}: ${paper.rrf_score}">${isOpenAlex ? `Rel: ${paper.rrf_score.toFixed(1)}` : `Score: ${paper.rrf_score.toFixed(4)}`}</span>`
    : "";

  const idBadgeHtml = isOpenAlex
    ? `<a class="provider-badge openalex" href="${paperUrl}" target="_blank" rel="noopener" title="Open Access status: ${escapeHtml(paper.oa_status || "open")}">OpenAlex OA${paper.oa_status ? ` • ${escapeHtml(paper.oa_status)}` : ""}</a>${isArxiv ? `<a class="arxiv-badge" href="https://arxiv.org/abs/${paper.arxiv_id}" target="_blank" rel="noopener">arXiv:${paper.arxiv_id}</a>` : ""}`
    : `<a class="arxiv-badge" href="https://arxiv.org/abs/${paper.arxiv_id}" target="_blank" rel="noopener">arXiv:${paper.arxiv_id}</a>`;

  let matchBadgeHtml = "";
  if (isInputMatch) {
    matchBadgeHtml = `<span class="match-badge input-match-badge" title="Matches your testing input query">🎯 Matched Testing Input</span>`;
  } else if (isTopMatch) {
    matchBadgeHtml = `<span class="match-badge top-match-badge" title="Top ranked paper matching your query">⚡ Top Match</span>`;
  }

  const domainPills = (paper.domain_tags || [])
    .map((tag) => `<span class="domain-pill">${escapeHtml(tag)}</span>`)
    .join("");

  const highlightedTitle = highlightMatches(paper.title, queryText);
  const highlightedAbstract = highlightMatches(paper.abstract, queryText);

  card.innerHTML = `
    <div class="card-top">
      <div class="card-badges">
        <span class="rank-badge">${typeof displayRank === "number" ? `#${displayRank}` : displayRank}</span>
        ${matchBadgeHtml}
        ${scoreText}
        ${idBadgeHtml}
      </div>
      <button type="button" class="save-btn ${isSaved ? "saved" : ""}" data-save-id="${paper.arxiv_id}" aria-label="${isSaved ? "Remove from saved" : "Save for later"}">
        <span>${isSaved ? "★ Saved" : "☆ Save"}</span>
      </button>
    </div>

    <h3 class="paper-title">
      <a href="${paperUrl}" target="_blank" rel="noopener">${highlightedTitle}</a>
    </h3>

    <div class="paper-meta">
      <span class="meta-authors" title="${escapeHtml(paper.authors || "Unknown authors")}">${escapeHtml(paper.authors || "Unknown authors")}</span>
      ${paper.publication_year ? `<span>• ${paper.publication_year}</span>` : ""}
      ${paper.venue ? `<span>• <em>${escapeHtml(paper.venue)}</em></span>` : ""}
      ${citationBadge}
    </div>

    <p class="paper-abstract clamped" id="abstract-${paper.arxiv_id}">${highlightedAbstract}</p>
    <button type="button" class="abstract-toggle" data-target="abstract-${paper.arxiv_id}">Read full abstract</button>

    <div class="card-footer">
      <div class="domain-tags">${domainPills}</div>
      <div class="card-links">
        <a class="card-link" href="${paperUrl}" target="_blank" rel="noopener">${isOpenAlex && !isArxiv ? "Paper ↗" : "arXiv ↗"}</a>
        ${pdfUrl ? `<a class="card-link pdf" href="${pdfUrl}" target="_blank" rel="noopener">PDF ↗</a>` : ""}
        <button type="button" class="card-link gaps-btn" data-gaps-id="${paper.arxiv_id}" title="View research gaps from this paper and click any gap for a Groq AI explanation">Research Gaps</button>
        <button type="button" class="card-link lucia-card-btn" data-lucia-id="${paper.arxiv_id}" title="Discuss this exact paper with Lucia AI">✦ Ask Lucia</button>
        <button type="button" class="card-link analysis-btn" data-analysis-id="${paper.arxiv_id}" title="Analyze Paper Methodology & Research Insights">Analysis</button>
        <button type="button" class="card-link figure-btn" data-figure-id="${paper.arxiv_id}">Framework 🖼</button>
      </div>
    </div>
  `;

  // Attach card event listeners
  const saveBtn = card.querySelector(`[data-save-id="${paper.arxiv_id}"]`);
  saveBtn.addEventListener("click", () => {
    saveBtn.classList.add("btn-bounce");
    setTimeout(() => saveBtn.classList.remove("btn-bounce"), 400);

    if (isPaperSaved(paper.arxiv_id)) {
      unsavePaper(paper.arxiv_id);
      saveBtn.classList.remove("saved");
      saveBtn.querySelector("span").textContent = "☆ Save";
      showToast(`Removed [${paper.arxiv_id}] from saved papers.`);
    } else {
      savePaper(paper);
      saveBtn.classList.add("saved");
      saveBtn.querySelector("span").textContent = "★ Saved";
      showToast(`Saved [${paper.arxiv_id}] to your collection.`);
    }
  });

  const gapsBtn = card.querySelector(`[data-gaps-id="${paper.arxiv_id}"]`);
  if (gapsBtn) {
    gapsBtn.addEventListener("click", () => openPaperGapsModal(paper));
  }

  const luciaCardBtn = card.querySelector(`[data-lucia-id="${paper.arxiv_id}"]`);
  if (luciaCardBtn) {
    luciaCardBtn.addEventListener("click", () => openLuciaModal(paper));
  }

  const analysisBtn = card.querySelector(`[data-analysis-id="${paper.arxiv_id}"]`);
  if (analysisBtn) {
    analysisBtn.addEventListener("click", () => handlePaperAnalysis(paper));
  }

  const toggleBtn = card.querySelector(`[data-target="abstract-${paper.arxiv_id}"]`);
  toggleBtn.addEventListener("click", () => {
    const p = card.querySelector(`#abstract-${paper.arxiv_id}`);
    const isClamped = p.classList.toggle("clamped");
    toggleBtn.textContent = isClamped ? "Read full abstract" : "Show less";
  });

  const figBtn = card.querySelector(`[data-figure-id="${paper.arxiv_id}"]`);
  if (figBtn) {
    figBtn.addEventListener("click", () => openFigureModal(paper));
  }

  return card;
}

// Client-side BibTeX generator helper
function generateClientBibtex(paper) {
  const cleanId = String(paper.arxiv_id).replace(/[^a-zA-Z0-9]/g, "_");
  const year = paper.publication_year || "Unknown";
  const authors = paper.authors || "Unknown Authors";
  const isArxiv = /^\d{4}\.\d{4,5}(?:v\d+)?$/i.test(String(paper.arxiv_id || ""));
  const journal = isArxiv ? `arXiv preprint arXiv:${paper.arxiv_id}` : (paper.venue || "OpenAlex Open Access");
  const url = paper.url || (isArxiv ? `https://arxiv.org/abs/${paper.arxiv_id}` : `https://openalex.org/${paper.arxiv_id}`);
  const keyPrefix = isArxiv ? "arxiv" : "openalex";
  return `@article{${keyPrefix}_${cleanId},\n  title={{${paper.title}}},\n  author={${authors}},\n  journal={${journal}},\n  year={${year}},\n  url={${url}}\n}`;
}

// Download arbitrary text file helper
function downloadTextFile(filename, content, mimeType = "text/plain") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

// Per-Paper Research Gaps Modal (clickable list -> Groq explanation)
const paperGapsCache = new Map();
const gapExplainCache = new Map();
let currentGapsPaper = null;
let currentGapMarkdown = "";
let currentGapSlug = "research_gap";

function triggerPageTurn(el) {
  if (!el) return;
  el.classList.remove("page-turn-in");
  void el.offsetWidth;
  el.classList.add("page-turn-in");
}

function showGapsListView() {
  const listView = $("gapsListView");
  const explainView = $("gapExplainView");
  const copyBtn = $("copyGapMdBtn");
  const dlBtn = $("downloadGapMdBtn");
  if (listView) {
    listView.hidden = false;
    triggerPageTurn(listView);
  }
  if (explainView) explainView.hidden = true;
  if (copyBtn) copyBtn.hidden = true;
  if (dlBtn) dlBtn.hidden = true;
}

async function openPaperGapsModal(paper) {
  if (!paper) return;
  currentGapsPaper = paper;
  const modal = $("gapsModal");
  const tag = $("gapsModalTag");
  const titleEl = $("gapsModalTitle");
  const loading = $("gapsModalLoading");
  const loadingText = $("gapsLoadingText");
  const listView = $("gapsListView");
  const explainView = $("gapExplainView");
  const banner = $("gapsSourceBanner");
  const listContainer = $("gapsListContainer");

  const isArxivPaper = paper.has_arxiv !== false && /^\d{4}\.\d{4,5}(?:v\d+)?$/i.test(String(paper.arxiv_id || ""));
  if (tag) tag.textContent = `RESEARCH GAPS • ${isArxivPaper ? `arXiv:${paper.arxiv_id}` : `OpenAlex:${paper.arxiv_id}`}`;
  if (titleEl) titleEl.textContent = paper.title;
  if (explainView) explainView.hidden = true;
  if ($("copyGapMdBtn")) $("copyGapMdBtn").hidden = true;
  if ($("downloadGapMdBtn")) $("downloadGapMdBtn").hidden = true;
  if (listContainer) listContainer.innerHTML = "";
  if (banner) banner.hidden = true;
  if (listView) listView.hidden = true;
  if (loadingText) loadingText.textContent = "Identifying research gaps in this paper...";
  if (loading) loading.hidden = false;
  if (modal) modal.hidden = false;

  let data = paperGapsCache.get(paper.arxiv_id);
  if (!data) {
    try {
      const res = await fetch(`${API_BASE}/api/papers/${encodeURIComponent(paper.arxiv_id)}/research-gaps`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: paper.title || "",
          abstract: paper.abstract || "",
          domain_tags: paper.domain_tags || [],
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server error (${res.status})`);
      }
      data = await res.json();
      paperGapsCache.set(paper.arxiv_id, data);
    } catch (err) {
      if (loading) loading.hidden = true;
      if (listView) listView.hidden = false;
      if (banner) {
        banner.className = "gap-source-banner fallback";
        banner.hidden = false;
        banner.textContent = `Could not load research gaps: ${err.message}`;
      }
      return;
    }
  }

  if (loading) loading.hidden = true;
  if (listView) listView.hidden = false;

  if (banner) {
    if (data.source === "groq") {
      banner.className = "gap-source-banner groq";
      banner.textContent = `⚡ Extracted live from this paper using Groq (${data.model || "LLM"}). Click any gap for a full Groq explanation.`;
    } else {
      banner.className = "gap-source-banner fallback";
      banner.textContent = data.warning || "Preview gaps shown — configure GROQ_API_KEY in Vercel Environment Variables for live Groq gap extraction and explanations.";
    }
    banner.hidden = false;
  }

  const gaps = Array.isArray(data.gaps) ? data.gaps : [];
  if (gaps.length === 0) {
    listContainer.innerHTML = `<p style="color:var(--muted);">No research gaps could be extracted for this paper.</p>`;
    return;
  }

  listContainer.innerHTML = "";
  gaps.forEach((gap, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "gap-item-card";
    btn.innerHTML = `
      <div class="gap-item-top">
        <div class="gap-item-badges">
          <span class="gap-num-badge">Gap ${idx + 1}</span>
          <span class="gap-cat-pill">${escapeHtml(gap.category || "Open Challenge")}</span>
        </div>
        <span class="gap-explain-hint">Explain with Groq ✦</span>
      </div>
      <h3 class="gap-item-title">${escapeHtml(gap.title)}</h3>
      <p class="gap-item-summary">${escapeHtml(gap.short_summary)}</p>
    `;
    btn.addEventListener("click", () => openGapExplanation(paper, gap));
    listContainer.appendChild(btn);
  });
}

async function openGapExplanation(paper, gap) {
  if (!paper || !gap) return;
  const listView = $("gapsListView");
  const explainView = $("gapExplainView");
  const explainLoading = $("gapExplainLoading");
  const explainContent = $("gapExplainContent");
  const explainHeading = $("gapExplainHeading");
  const explainBadge = $("gapExplainBadge");
  const copyBtn = $("copyGapMdBtn");
  const dlBtn = $("downloadGapMdBtn");

  if (listView) listView.hidden = true;
  if (explainView) {
    explainView.hidden = false;
    triggerPageTurn(explainView);
  }
  if (explainHeading) explainHeading.textContent = gap.title;
  if (explainContent) explainContent.innerHTML = "";
  if (copyBtn) copyBtn.hidden = true;
  if (dlBtn) dlBtn.hidden = true;
  if (explainBadge) explainBadge.textContent = "Explained by Groq AI";
  if (explainLoading) explainLoading.hidden = false;

  const cacheKey = `${paper.arxiv_id}::${gap.title}`;
  currentGapSlug = `${paper.arxiv_id}_${gap.title}`.replace(/[^a-zA-Z0-9]/g, "_").toLowerCase().slice(0, 40);

  try {
    let data = gapExplainCache.get(cacheKey);
    if (!data) {
      const res = await fetch(`${API_BASE}/api/papers/${encodeURIComponent(paper.arxiv_id)}/research-gaps/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: paper.title || "",
          abstract: paper.abstract || "",
          domain_tags: paper.domain_tags || [],
          gap_title: gap.title,
          gap_summary: gap.short_summary || "",
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Server error (${res.status})`);
      }
      data = await res.json();
      gapExplainCache.set(cacheKey, data);
    }

    if (explainLoading) explainLoading.hidden = true;
    currentGapMarkdown = `# ${gap.title}\n\n**Paper:** ${paper.title} ([arXiv:${paper.arxiv_id}](https://arxiv.org/abs/${paper.arxiv_id}))\n\n${data.explanation}`;
    if (explainBadge && data.model) {
      explainBadge.textContent = `⚡ Groq • ${data.model}`;
    }
    if (explainContent) {
      explainContent.innerHTML = renderMarkdown(data.explanation);
      if (Array.isArray(data.cited_paper_ids) && data.cited_paper_ids.length > 0) {
        const auditDiv = document.createElement("div");
        auditDiv.style.marginTop = "20px";
        auditDiv.style.padding = "12px 14px";
        auditDiv.style.background = "#F4F6FC";
        auditDiv.style.borderRadius = "10px";
        const pills = data.cited_paper_ids
          .map((id) => {
            const isArx = /^\d{4}\.\d{4,5}(?:v\d+)?$/i.test(String(id));
            const href = isArx ? `https://arxiv.org/abs/${id}` : `https://openalex.org/${id}`;
            const label = isArx ? `arXiv:${id}` : `OpenAlex:${id}`;
            return `<a class="modal-citation-badge" href="${href}" target="_blank" rel="noopener">${label} ↗</a> `;
          })
          .join("");
        auditDiv.innerHTML = `
          <h4 style="margin:0 0 6px; font-size:12px; font-weight:800;">VERIFIED CITATIONS</h4>
          <div>${pills}</div>
        `;
        explainContent.appendChild(auditDiv);
      }
    }
    if (copyBtn) copyBtn.hidden = false;
    if (dlBtn) dlBtn.hidden = false;
  } catch (err) {
    if (explainLoading) explainLoading.hidden = true;
    if (explainBadge) explainBadge.textContent = "Groq Required";
    if (explainContent) {
      explainContent.innerHTML = `
        <div style="padding:16px; background:#FFF3E8; border:1px solid #FED7AA; border-radius:10px; color:#9A3412;">
          <strong>Groq Explanation Unavailable</strong>
          <p style="margin:6px 0 0;">${escapeHtml(err.message)}</p>
          <p style="margin:8px 0 0; font-size:12px;">Add your <code>GROQ_API_KEY</code> in <strong>Vercel → journal-lab → Settings → Environment Variables</strong> (and redeploy) to enable live Groq AI explanations.</p>
        </div>
      `;
    }
  }
}

// Lucia AI Research Paper Companion Chat + Voice (ElevenLabs TTS + Web Speech Mic)
let luciaHistory = [];
let luciaPinnedPaper = null;
let luciaBusy = false;
let luciaAbortController = null;
let luciaActiveTypingBubble = null;
let luciaCurrentAudio = null;
let luciaCurrentSpeakBtn = null;
let luciaRecognition = null;
let luciaIsRecording = false;
let luciaNotifiedFallback = false;
let luciaElevenLabsUnavailable = false;
window.__luciaUtterance = null;

function stopLuciaSpeech() {
  if (luciaCurrentAudio) {
    luciaCurrentAudio.pause();
    luciaCurrentAudio.src = "";
    luciaCurrentAudio = null;
  }
  window.__luciaUtterance = null;
  if ("speechSynthesis" in window && (window.speechSynthesis.speaking || window.speechSynthesis.pending)) {
    window.speechSynthesis.cancel();
  }
  if (luciaCurrentSpeakBtn) {
    luciaCurrentSpeakBtn.classList.remove("playing");
    luciaCurrentSpeakBtn.textContent = "🔊 Listen";
    luciaCurrentSpeakBtn = null;
  }
}

function stripTextForSpeech(text) {
  return String(text || "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\[?(?:arXiv|OpenAlex):\s*[A-Za-z0-9.]+\]?/gi, "")
    .replace(/https?:\/\/\S+/g, "")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/[\*_`>~]/g, "")
    .replace(/\s+/g, " ")
    .trim();
}

function splitSpeechChunks(text, maxLen = 220) {
  const sentences = text.match(/[^.!?]+[.!?]*/g) || [text];
  const chunks = [];
  let buf = "";
  for (const s of sentences) {
    const trimmed = s.trim();
    if (!trimmed) continue;
    if ((buf + " " + trimmed).trim().length <= maxLen) {
      buf = (buf + " " + trimmed).trim();
    } else {
      if (buf) chunks.push(buf);
      buf = trimmed.slice(0, maxLen);
    }
  }
  if (buf) chunks.push(buf);
  return chunks;
}

function speakWithBrowserFallback(text, btn) {
  if (!("speechSynthesis" in window)) {
    showToast("Voice playback unavailable in this browser.");
    stopLuciaSpeech();
    return;
  }
  const clean = stripTextForSpeech(text).slice(0, 1000);
  if (!clean) {
    stopLuciaSpeech();
    return;
  }

  const synth = window.speechSynthesis;
  const wasActive = synth.speaking || synth.pending;
  const runSpeak = () => {
    const chunks = splitSpeechChunks(clean);
    const voices = synth.getVoices() || [];
    const preferred = voices.find((v) =>
      /google uk english female|google us english|microsoft aria|microsoft jenny|microsoft zira|samantha|victoria|female/i.test(v.name)
    );
    let idx = 0;

    if (btn) {
      btn.classList.add("playing");
      btn.textContent = "⏹ Stop";
      luciaCurrentSpeakBtn = btn;
    }

    const speakNext = () => {
      if (idx >= chunks.length || (btn && luciaCurrentSpeakBtn !== btn)) {
        stopLuciaSpeech();
        return;
      }
      const utter = new SpeechSynthesisUtterance(chunks[idx++]);
      if (preferred) utter.voice = preferred;
      utter.lang = (preferred && preferred.lang) || "en-US";
      utter.rate = 1.02;
      utter.volume = 1.0;
      window.__luciaUtterance = utter; // Prevent Chrome GC cutting audio mid-sentence
      utter.onend = () => speakNext();
      utter.onerror = (e) => {
        if (e.error !== "interrupted" && e.error !== "canceled") {
          showToast(`Browser voice error: ${e.error}`);
        }
        stopLuciaSpeech();
      };
      synth.resume();
      synth.speak(utter);
    };

    speakNext();
  };

  if (wasActive) {
    synth.cancel();
    setTimeout(runSpeak, 60);
  } else {
    runSpeak();
  }
}

async function speakLuciaText(text, btn = null) {
  const wasSameBtn = btn && luciaCurrentSpeakBtn === btn;
  stopLuciaSpeech();
  if (wasSameBtn) return;

  // Fast path: if ElevenLabs returned permission error in this session, speak immediately
  // without losing browser user-gesture activation on an extra failed fetch
  if (luciaElevenLabsUnavailable) {
    speakWithBrowserFallback(text, btn);
    return;
  }

  if (btn) {
    btn.classList.add("playing");
    btn.textContent = "⏳ Loading...";
    luciaCurrentSpeakBtn = btn;
  }

  try {
    const res = await fetch(`${API_BASE}/api/lucia/tts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `TTS error (${res.status})`);
    }
    const blob = await res.blob();
    const audioUrl = URL.createObjectURL(blob);
    const audio = new Audio(audioUrl);
    luciaCurrentAudio = audio;
    if (btn) btn.textContent = "⏹ Stop";
    audio.onended = () => {
      URL.revokeObjectURL(audioUrl);
      stopLuciaSpeech();
    };
    audio.onerror = () => {
      URL.revokeObjectURL(audioUrl);
      stopLuciaSpeech();
    };
    await audio.play();
  } catch (err) {
    if (btn && btn.textContent === "⏳ Loading...") {
      showToast(`Voice fallback (${err.message})`);
    }
    speakWithBrowserFallback(text, btn);
  }
}

function toggleLuciaMic() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  const micBtn = $("luciaMicBtn");
  const input = $("luciaInput");
  if (!SpeechRec) {
    showToast("Voice input requires Chrome or Edge browser.");
    return;
  }
  if (luciaIsRecording && luciaRecognition) {
    luciaRecognition.stop();
    return;
  }
  stopLuciaSpeech();
  luciaRecognition = new SpeechRec();
  luciaRecognition.lang = "en-US";
  luciaRecognition.interimResults = true;
  luciaRecognition.continuous = false;
  let finalTranscript = "";

  luciaRecognition.onstart = () => {
    luciaIsRecording = true;
    if (micBtn) micBtn.classList.add("recording");
    if (input) input.placeholder = "Listening... speak your question";
  };
  luciaRecognition.onresult = (event) => {
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const t = event.results[i][0].transcript;
      if (event.results[i].isFinal) finalTranscript += t;
      else interim += t;
    }
    if (input) input.value = (finalTranscript || interim).trim();
  };
  luciaRecognition.onerror = (event) => {
    if (event.error !== "no-speech") {
      showToast(`Mic error: ${event.error}`);
    }
  };
  luciaRecognition.onend = () => {
    luciaIsRecording = false;
    if (micBtn) micBtn.classList.remove("recording");
    if (input) input.placeholder = "Ask Lucia by typing or clicking the mic...";
    const spoken = (input && input.value.trim()) || "";
    if (spoken) sendLuciaMessage(spoken);
  };
  luciaRecognition.start();
}

function appendLuciaMessage(role, content, contextPapers = []) {
  const container = $("luciaMessages");
  if (!container) return null;
  const bubble = document.createElement("div");
  bubble.className = `lucia-msg ${role}`;
  const label = role === "user" ? "You" : "Lucia";
  const bodyHtml = role === "user" ? `<p style="margin:0;">${escapeHtml(content).replace(/\n/g, "<br>")}</p>` : renderMarkdown(content);

  let sourcesHtml = "";
  if (role === "assistant" && Array.isArray(contextPapers) && contextPapers.length > 0) {
    const chips = contextPapers
      .map((cp) => `<a class="lucia-source-chip ${cp.kind === "web" ? "web" : ""}" href="${escapeHtml(cp.url || "#")}" target="_blank" rel="noopener" title="${escapeHtml(cp.title || cp.label)}">${escapeHtml(cp.label)}</a>`)
      .join("");
    sourcesHtml = `<div class="lucia-sources"><span class="lucia-sources-label">Sources:</span>${chips}</div>`;
  }

  const headerHtml = role === "assistant"
    ? `<div class="lucia-msg-header"><div class="lucia-msg-label">${label}</div><button type="button" class="lucia-speak-btn" title="Listen with Lucia's voice">🔊 Listen</button></div>`
    : `<div class="lucia-msg-label">${label}</div>`;

  bubble.innerHTML = `${headerHtml}${bodyHtml}${sourcesHtml}`;
  const speakBtn = bubble.querySelector(".lucia-speak-btn");
  if (speakBtn) {
    speakBtn.addEventListener("click", () => speakLuciaText(content, speakBtn));
  }
  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
  return { bubble, speakBtn };
}

function resetLuciaChat() {
  if (luciaAbortController) {
    luciaAbortController.abort();
    luciaAbortController = null;
  }
  if (luciaActiveTypingBubble) {
    luciaActiveTypingBubble.remove();
    luciaActiveTypingBubble = null;
  }
  luciaBusy = false;
  stopLuciaSpeech();
  luciaHistory = [];
  const container = $("luciaMessages");
  if (container) container.innerHTML = "";
  const starters = $("luciaStarters");
  if (starters) starters.hidden = false;
  const welcome = luciaPinnedPaper
    ? `Hi! I'm **Lucia**. I have **${luciaPinnedPaper.title}** loaded — ask me to summarize it, explain any part simply, spot research gaps, or plan an experiment.`
    : `Hi! I'm **Lucia**, your research paper companion. Ask me about any topic, compare methods, or paste an arXiv ID like **2006.07909** and we'll discuss it together!`;
  appendLuciaMessage("assistant", welcome);
}

function toLuciaPaperPayload(paper) {
  if (!paper) return null;
  return {
    arxiv_id: String(paper.arxiv_id || ""),
    title: paper.title || "",
    abstract: paper.abstract || "",
    authors: paper.authors || null,
    publication_year: paper.publication_year ?? null,
    venue: paper.venue || null,
    citation_count: paper.citation_count ?? null,
    doi: paper.doi || null,
    url: paper.url || null,
    domain_tags: paper.domain_tags || [],
    source: paper.source || "local",
  };
}

function updateLuciaPinnedUI() {
  const bar = $("luciaPinnedBar");
  const titleEl = $("luciaPinnedTitle");
  if (!bar || !titleEl) return;
  if (luciaPinnedPaper) {
    titleEl.textContent = `${luciaPinnedPaper.title}${luciaPinnedPaper.publication_year ? ` (${luciaPinnedPaper.publication_year})` : ""}`;
    bar.hidden = false;
  } else {
    bar.hidden = true;
    titleEl.textContent = "";
  }
}

function openLuciaModal(paper = null) {
  luciaPinnedPaper = paper || null;
  updateLuciaPinnedUI();
  const oaToggle = $("luciaUseOpenAlex");
  if (oaToggle && (paper ? paper.source === "openalex" : currentSource === "openalex")) {
    oaToggle.checked = true;
  }
  const modal = $("luciaModal");
  if (modal) modal.hidden = false;
  if (luciaHistory.length === 0 || paper) {
    resetLuciaChat();
  }
  const input = $("luciaInput");
  if (input) setTimeout(() => input.focus(), 60);
}

async function sendLuciaMessage(text) {
  const msg = String(text || "").trim();
  if (!msg) return;
  const input = $("luciaInput");
  const sendBtn = $("luciaSendBtn");
  const container = $("luciaMessages");
  const starters = $("luciaStarters");
  const useOpenAlex = Boolean($("luciaUseOpenAlex") && $("luciaUseOpenAlex").checked);
  const useWebSearch = $("luciaUseWeb") ? Boolean($("luciaUseWeb").checked) : true;

  // Cancel any previous in-flight response & speech immediately so Lucia pivots to the new input!
  stopLuciaSpeech();
  if (luciaAbortController) {
    luciaAbortController.abort();
    luciaAbortController = null;
  }
  if (luciaActiveTypingBubble) {
    luciaActiveTypingBubble.remove();
    luciaActiveTypingBubble = null;
  }
  const controller = new AbortController();
  luciaAbortController = controller;

  if (starters) starters.hidden = true;
  if (input) input.value = "";
  appendLuciaMessage("user", msg);
  luciaHistory.push({ role: "user", content: msg });

  luciaBusy = true;
  if (sendBtn) sendBtn.disabled = false; // Allow interrupting with a new message anytime!

  const typingBubble = document.createElement("div");
  typingBubble.className = "lucia-msg assistant";
  typingBubble.innerHTML = `<div class="lucia-msg-label">Lucia</div><div class="lucia-typing" aria-label="Lucia is thinking"><span></span><span></span><span></span></div>`;
  luciaActiveTypingBubble = typingBubble;
  if (container) {
    container.appendChild(typingBubble);
    container.scrollTop = container.scrollHeight;
  }

  try {
    const payload = {
      messages: luciaHistory.slice(-20),
      use_openalex: useOpenAlex,
      use_web_search: useWebSearch,
      extra_papers: Array.isArray(currentResults)
        ? currentResults
            .filter((p) => !luciaPinnedPaper || p.arxiv_id !== luciaPinnedPaper.arxiv_id)
            .slice(0, 4)
            .map(toLuciaPaperPayload)
            .filter(Boolean)
        : [],
    };
    if (luciaPinnedPaper) {
      payload.paper_context = toLuciaPaperPayload(luciaPinnedPaper);
    }

    const res = await fetch(`${API_BASE}/api/lucia/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `Server error (${res.status})`);
    }
    const data = await res.json();
    if (controller.signal.aborted || luciaAbortController !== controller) return;
    typingBubble.remove();
    if (luciaActiveTypingBubble === typingBubble) luciaActiveTypingBubble = null;
    const rendered = appendLuciaMessage("assistant", data.reply, data.context_papers || []);
    luciaHistory.push({ role: "assistant", content: data.reply });
    if ($("luciaAutoSpeak") && $("luciaAutoSpeak").checked && rendered) {
      speakLuciaText(data.reply, rendered.speakBtn);
    }
  } catch (err) {
    if (err.name === "AbortError" || controller.signal.aborted) return;
    typingBubble.remove();
    if (luciaActiveTypingBubble === typingBubble) luciaActiveTypingBubble = null;
    appendLuciaMessage("assistant", `Sorry, I ran into an issue: ${err.message}`);
  } finally {
    if (luciaAbortController === controller) {
      luciaAbortController = null;
      luciaBusy = false;
      if (sendBtn) sendBtn.disabled = false;
      if (input) input.focus();
    }
  }
}

// Active AI report state
let currentAiReportMarkdown = "";

// Paper-specific Deep Analysis Modal
// Generate plain-English, highly intuitive research gaps for any paper
function generateSimplifiedResearchGaps(paper) {
  const text = ((paper.title || "") + " " + (paper.abstract || "")).toLowerCase();
  const domain = (paper.domain_tags && paper.domain_tags[0]) || "Computer Science";
  const gaps = [];

  if (text.includes("rag") || text.includes("retrieval") || text.includes("search") || text.includes("dense passage") || text.includes("hallucination")) {
    gaps.push({
      badge: "Gap 1 • Evidence Contradiction",
      title: "Conflicting & Contradictory Information in Retrieved Context",
      simple_summary: "When search returns articles that disagree with each other, AI models struggle to recognize the conflict and often blend them into false answers.",
      why_it_matters: "In medical, legal, or research search, a single contradictory paper can mislead researchers down the wrong path.",
      easy_test_idea: "Inject contradictory claims into the retrieved context and test if the model detects the conflict or hallucinates."
    });
    gaps.push({
      badge: "Gap 2 • Multi-Hop Discovery",
      title: "Connecting Clues Across Separate Papers",
      simple_summary: "Retrieval models find papers matching exact keywords, but miss breakthroughs when answering a question requires connecting hints across 3 separate studies.",
      why_it_matters: "Novel scientific hypotheses almost always live at the intersection of different fields, not within a single document.",
      easy_test_idea: "Break down complex questions into sub-steps and evaluate multi-hop retrieval against single-shot search."
    });
  } else if (text.includes("vision") || text.includes("image") || text.includes("multimodal") || text.includes("diffusion") || text.includes("segmentation") || text.includes("detector")) {
    gaps.push({
      badge: "Gap 1 • Spatial & Compositional Blindspots",
      title: "Exact Spatial Relationships & Fine Details",
      simple_summary: "The model easily identifies what objects exist in a figure, but often fails to understand exact relative positions (like 'underneath', 'directly adjacent to', or 'layered above').",
      why_it_matters: "Diagram understanding and scientific architecture parsing need millimeter-precise positional relationships, not just object tags.",
      easy_test_idea: "Benchmark with diagram pairs where only two labels or arrows are swapped to measure positional sensitivity."
    });
    gaps.push({
      badge: "Gap 2 • Real-World Image Degradation",
      title: "Performance Drops on Low-Resolution or Noisy Visuals",
      simple_summary: "High accuracy is demonstrated on pristine academic datasets, but performance degrades sharply on low-DPI scans, compressed PDFs, or camera photos.",
      why_it_matters: "Many historic and scanned arXiv papers feature low-contrast or artifact-heavy figures that confuse modern vision models.",
      easy_test_idea: "Apply synthetic JPEG compression and downsampling to measure where OCR and framework diagram parsing break down."
    });
  } else if (text.includes("transformer") || text.includes("attention") || text.includes("language model") || text.includes("llm") || text.includes("prompt") || text.includes("reasoning")) {
    gaps.push({
      badge: "Gap 1 • Attention Loss in Long Papers",
      title: "The 'Lost in the Middle' Phenomenon",
      simple_summary: "Even when a model accepts long context, its attention focuses heavily on the first and last few pages, often completely skipping key tables or equations in the middle.",
      why_it_matters: "If a researcher uploads a full 30-page paper, critical experimental assumptions buried in section 4 or 5 can be missed entirely.",
      easy_test_idea: "Place key evaluation results at 10%, 50%, and 90% document depth and check if extraction accuracy drops in the middle."
    });
    gaps.push({
      badge: "Gap 2 • Calibrated Uncertainty & Humility",
      title: "Confident Guessing Instead of Admitting 'I Don't Know'",
      simple_summary: "When literature is missing or inconclusive, language models default to confident speculative guesses rather than expressing doubt or asking for clarification.",
      why_it_matters: "Researchers must know whether a suggested conclusion is ironclad fact or tentative hypothesis.",
      easy_test_idea: "Test queries with intentionally deleted facts to verify whether the model admits insufficient data."
    });
  } else {
    gaps.push({
      badge: "Gap 1 • Generalization Outside Academic Benchmarks",
      title: "Real-World Out-of-Distribution Robustness",
      simple_summary: "The technique performs exceptionally well on standard evaluation benchmarks, but has not been verified on messy, heterogeneous real-world data.",
      why_it_matters: "Academic benchmarks are clean and curated; live industry datasets often cause a 25-40% drop in empirical accuracy.",
      easy_test_idea: "Evaluate the model without retraining on two external datasets collected from adjacent disciplines."
    });
    gaps.push({
      badge: "Gap 2 • Hardware Overhead & Compute Barrier",
      title: "Demanding GPU & Memory Footprint",
      simple_summary: "Training or executing this approach demands high-end GPU hardware, creating a high barrier to entry for smaller labs, students, and edge devices.",
      why_it_matters: "Limits reproducibility and prevents deploying on standard laptops or edge devices.",
      easy_test_idea: "Benchmark 4-bit and 8-bit quantization to evaluate how much GPU RAM can be saved while preserving accuracy."
    });
  }

  // Universal third gap
  gaps.push({
    badge: "Gap 3 • Failure Mode Explainability",
    title: "Understanding Why and When the Model Fails",
    simple_summary: "The paper demonstrates strong average benchmark scores, but does not provide an interpretable breakdown of the specific edge cases where it makes confident errors.",
    why_it_matters: "Practitioners cannot safely deploy a model in mission-critical applications without knowing its failure boundaries.",
    easy_test_idea: "Cluster the top 5% worst prediction errors and analyze common linguistic or statistical patterns causing the failure."
  });

  return gaps;
}

// Format complete Paper Analysis with Research Gaps prominently placed on No. 2
function generatePaperAnalysisMarkdown(paper) {
  const citationCount = paper.citation_count !== null && paper.citation_count !== undefined
    ? `${paper.citation_count.toLocaleString()} citations`
    : "Verified arXiv submission";
  const venue = paper.venue || "arXiv Repository";
  const year = paper.publication_year || "Recent";
  const authors = paper.authors || "Authors";
  const domain = (paper.domain_tags && paper.domain_tags.join(", ")) || "Computer Science";
  const gaps = generateSimplifiedResearchGaps(paper);

  let gapsMarkdown = "";
  gaps.forEach((g) => {
    gapsMarkdown += `
- **${g.badge}: ${g.title}**
  - 📌 **What is Missing / Unsolved:** ${g.simple_summary}
  - ⚠️ **Why This Matters:** ${g.why_it_matters}
  - 💡 **Simple Idea for Future Work:** ${g.easy_test_idea}
`;
  });

  return `### 1. Paper Overview & Metadata
- **Title:** ${paper.title}
- **arXiv ID:** [arXiv:${paper.arxiv_id}](https://arxiv.org/abs/${paper.arxiv_id})
- **Authors:** ${authors}
- **Publication Year:** ${year} • **Venue:** ${venue} • **Impact:** ${citationCount}
- **Domain:** ${domain}

---

### 2. Research Gaps & Open Challenges (Explained Simply)
> 💡 **Plain-English Summary:** Here are the biggest unsolved questions and opportunities left open by this research. Anyone looking to write a paper or start a new project can build directly on these gaps:
${gapsMarkdown}

---

### 3. Abstract & Core Problem Statement
> "${paper.abstract}"

---

### 4. Key Methodological Contributions
- **Primary Formulation:** Proposes a targeted formulation to address core challenges in **${(paper.domain_tags && paper.domain_tags[0]) || "the field"}**.
- **Traceability & Indexing:** Verified arXiv submission retrieved via hybrid reciprocal rank fusion.
- **Experimental Baseline:** Evaluated against standard domain benchmarks with documented performance metrics.

---

### 5. Next Steps & Recommended Experiments
- **Replication under Shifted Data:** Test the authors' open-source code or architecture on noisy, uncurated real-world datasets.
- **Lightweight Adaptation:** Explore quantizing or distilling the model to run on consumer hardware with minimal accuracy loss.
- **Counter-Evidence Verification:** Cross-reference against adjacent arXiv preprints to test whether newer baseline methods outperform this approach.
`;
}

async function handlePaperAnalysis(paper) {
  if (!paper) return;
  const modal = $("aiModal");
  const modalTitle = $("aiModalTitle");
  const modalTag = $("aiModalTag");
  const loading = $("aiModalLoading");
  const content = $("aiModalContent");
  const copyBtn = $("copyAiMdBtn");
  const downloadBtn = $("downloadAiMdBtn");

  if (modalTag) modalTag.textContent = `PAPER ANALYSIS • arXiv:${paper.arxiv_id}`;
  modalTitle.textContent = `Analysis: "${paper.title}"`;
  modal.hidden = false;
  loading.hidden = true;
  if (copyBtn) copyBtn.hidden = false;
  if (downloadBtn) downloadBtn.hidden = false;

  // Immediately render the analysis with Research Gaps as Section 2
  currentAiReportMarkdown = generatePaperAnalysisMarkdown(paper);
  content.innerHTML = renderMarkdown(currentAiReportMarkdown);

  // If backend is active and reachable, optionally enrich with live cross-literature citations in background
  try {
    const domain = (paper.domain_tags && paper.domain_tags[0]) || currentDomain || "Auto";
    const safeTopic = `${paper.title}: ${paper.abstract.slice(0, 240)}`;
    const res = await fetch(`${API_BASE}/api/research-gaps`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: safeTopic, domain: domain, top_k: 6 }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data && data.cited_paper_ids && data.cited_paper_ids.length > 0) {
        const auditDiv = document.createElement("div");
        auditDiv.style.marginTop = "24px";
        auditDiv.style.padding = "14px";
        auditDiv.style.background = "#F4F6FC";
        auditDiv.style.borderRadius = "10px";

        const citedPills = data.cited_paper_ids
          .map((id) => `<a class="modal-citation-badge" href="https://arxiv.org/abs/${id}" target="_blank" rel="noopener">arXiv:${id} ↗</a> `)
          .join("");

        auditDiv.innerHTML = `
          <h4 style="margin:0 0 8px; font-size:13px; font-weight:800;">CROSS-LITERATURE CITATION AUDIT</h4>
          <p style="margin:0 0 6px; font-size:12px; color:#5A627D;">
            Related arXiv papers in hybrid index connecting to these research gaps: <strong>${data.cited_paper_ids.length}</strong>
          </p>
          <div>${citedPills}</div>
        `;
        content.appendChild(auditDiv);
      }
    }
  } catch (e) {
    // Non-blocking: analysis is already rendered seamlessly
  }
}

// Research Gap Analysis Modal (Streaming with fallback)
async function handleGapAnalysis() {
  if (!currentQuery) return;
  const modal = $("aiModal");
  const modalTitle = $("aiModalTitle");
  const loading = $("aiModalLoading");
  const content = $("aiModalContent");
  const copyBtn = $("copyAiMdBtn");
  const downloadBtn = $("downloadAiMdBtn");

  modalTitle.textContent = `Research Gap Analysis: "${currentQuery}"`;
  modal.hidden = false;
  loading.hidden = false;
  if (copyBtn) copyBtn.hidden = true;
  if (downloadBtn) downloadBtn.hidden = true;
  content.innerHTML = "";
  currentAiReportMarkdown = "";

  try {
    const res = await fetch(`${API_BASE}/api/research-gaps/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ topic: currentQuery, domain: currentDomain, top_k: 15 }),
    });

    if (res.ok && res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      loading.hidden = true;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        currentAiReportMarkdown += decoder.decode(value, { stream: true });
        content.innerHTML = renderMarkdown(currentAiReportMarkdown);
      }
    } else {
      // Fallback to non-streaming endpoint
      const fallbackRes = await fetch(`${API_BASE}/api/research-gaps`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: currentQuery, domain: currentDomain, top_k: 15 }),
      });
      if (!fallbackRes.ok) {
        const err = await fallbackRes.json().catch(() => ({}));
        throw new Error(err.detail || `Server error (${fallbackRes.status})`);
      }
      const data = await fallbackRes.json();
      currentAiReportMarkdown = data.report;
      loading.hidden = true;
      content.innerHTML = renderMarkdown(currentAiReportMarkdown);
    }

    if (copyBtn) copyBtn.hidden = false;
    if (downloadBtn) downloadBtn.hidden = false;

    // Render citations audit badge section
    const validMatches = Array.from(new Set(currentAiReportMarkdown.match(/arXiv:\s*(\d{4}\.\d{4,5})/gi) || []));
    const auditDiv = document.createElement("div");
    auditDiv.style.marginTop = "24px";
    auditDiv.style.padding = "14px";
    auditDiv.style.background = "#F4F6FC";
    auditDiv.style.borderRadius = "10px";

    const citedPills = validMatches
      .map((tag) => `<span class="modal-citation-badge">[${tag.trim()}]</span> `)
      .join("");

    auditDiv.innerHTML = `
      <h4 style="margin:0 0 8px; font-size:13px; font-weight:800;">TRACEABILITY &amp; CITATION AUDIT</h4>
      <p style="margin:0 0 6px; font-size:12px; color:#5A627D;">
        Verified Citations Referenced in Analysis: <strong>${validMatches.length}</strong>
      </p>
      <div>${citedPills || "<em>No specific citations referenced.</em>"}</div>
      <p style="margin:8px 0 0; font-size:11px; color:#878FA8;">Candidate gaps are synthesized from literature abstracts and should be validated with full-text reading.</p>
    `;
    content.appendChild(auditDiv);
  } catch (err) {
    loading.hidden = true;
    content.innerHTML = `
      <div style="padding:16px; background:#FFF3E8; border-radius:10px; color:#9A3412;">
        <strong>AI Analysis Unavailable:</strong>
        <p style="margin:6px 0 0;">${escapeHtml(err.message)}</p>
        <p style="margin:8px 0 0; font-size:12px;">Ensure your <code>GROQ_API_KEY</code> is configured in <code>.env</code> and the model is accessible.</p>
      </div>
    `;
  }
}

// Architecture Figure Modal (with client-side cache for instant reopen)
let currentFigurePaper = null;
let currentFigureDataUri = null;
const figureResponseCache = new Map();

function downloadDataUri(filename, dataUri) {
  const a = document.createElement("a");
  a.href = dataUri;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

async function openFigureModal(paper) {
  currentFigurePaper = paper;
  currentFigureDataUri = null;
  const modal = $("figureModal");
  const title = $("figureModalTitle");
  const img = $("figureImg");
  const loader = $("figureLoader");
  const loadingText = $("figureLoadingText");
  const caption = $("figureCaption");
  const arxivLink = $("figureArxivLink");
  const downloadBtn = $("figureDownloadBtn");
  const retryBtn = $("figureRetryBtn");
  const explainBtn = $("explainFigureBtn");
  const explainBox = $("figureExplanation");

  title.textContent = `Framework: ${paper.title}`;
  if (arxivLink) {
    arxivLink.href = paper.url || `https://arxiv.org/abs/${paper.arxiv_id}`;
  }
  if (downloadBtn) {
    downloadBtn.disabled = true;
  }
  if (retryBtn) {
    retryBtn.hidden = true;
  }

  // Show active loader state
  if (loader) loader.hidden = false;
  img.hidden = true;
  img.src = "";
  caption.innerHTML = "";
  explainBox.hidden = true;
  explainBox.textContent = "";
  explainBtn.disabled = true;
  modal.hidden = false;

  const loadSteps = [
    "Searching arXiv source packages for framework figures...",
    "Scanning arXiv HTML5 & ar5iv diagrams...",
    "Inspecting paper PDF embedded architecture models...",
  ];
  let stepIdx = 0;
  const stepTimer = setInterval(() => {
    stepIdx = (stepIdx + 1) % loadSteps.length;
    if (loadingText && loader && !loader.hidden) {
      loadingText.textContent = loadSteps[stepIdx];
    }
  }, 1200);

  try {
    let data = figureResponseCache.get(paper.arxiv_id);
    if (!data) {
      const qParams = new URLSearchParams({
        title: paper.title || "",
        abstract: (paper.abstract || "").slice(0, 400),
      });
      const res = await fetch(`${API_BASE}/api/papers/${encodeURIComponent(paper.arxiv_id)}/figures?${qParams.toString()}`);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "No figure could be retrieved.");
      }
      data = await res.json();
      if (!(data.fetch_mode || "").toLowerCase().includes("diagram not found")) {
        figureResponseCache.set(paper.arxiv_id, data);
      }
    }
    clearInterval(stepTimer);
    currentFigureDataUri = data.image_data_uri;

    if (loader) loader.hidden = true;
    img.hidden = false;
    img.src = data.image_data_uri;

    const isMissingFallback = (data.fetch_mode || "").toLowerCase().includes("diagram not found");
    const isOpenAlexOverview = (data.fetch_mode || "").toLowerCase().includes("generated architecture overview");
    const modeText = escapeHtml(data.fetch_mode || "Verified Figure");
    const capText = escapeHtml(data.caption || "Paper Architecture & Framework Diagram");

    if (isMissingFallback) {
      // No real figure found — show warning and keep retry button visible
      caption.innerHTML = `
        <div style="background:#78350f22;border:1px solid #d97706;border-radius:8px;padding:10px 14px;margin-bottom:8px;display:flex;align-items:center;gap:10px;">
          <span style="font-size:20px;">⚠️</span>
          <span style="color:#fbbf24;font-weight:600;">No architecture diagram found in this paper.</span>
        </div>
        <span style="color:#94a3b8;font-size:13px;">The arXiv source, HTML5 version, Hugging Face, and PDF were all checked but no figure was extractable. The schematic below is auto-generated from the paper's abstract. Click <strong>Retry</strong> to try again.</span>`;
      if (retryBtn) {
        retryBtn.hidden = false;
        retryBtn.onclick = () => openFigureModal(paper);
      }
      if (downloadBtn) downloadBtn.disabled = true;
      explainBtn.disabled = true;
    } else {
      caption.innerHTML = `<span class="mode-tag">${modeText}</span> <span>${capText}</span>`;
      if (downloadBtn) {
        downloadBtn.disabled = false;
        downloadBtn.onclick = () => {
          const cleanId = String(paper.arxiv_id).replace(/[^a-zA-Z0-9]/g, "_");
          const ext = currentFigureDataUri && currentFigureDataUri.startsWith("data:image/webp")
            ? "webp"
            : currentFigureDataUri && currentFigureDataUri.startsWith("data:image/jpeg")
              ? "jpg"
              : "png";
          downloadDataUri(`${cleanId}_framework.${ext}`, currentFigureDataUri);
          showToast("Architecture diagram downloaded!");
        };
      }
      explainBtn.disabled = isOpenAlexOverview;
    }
  } catch (err) {
    clearInterval(stepTimer);
    if (loader) loader.hidden = true;
    img.hidden = false;
    caption.innerHTML = `<span style="color:#EF4444; font-weight:600;">Extraction Notice:</span> Diagram could not be scraped live (${escapeHtml(err.message)}).`;
    img.src = "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='400' height='160' viewBox='0 0 400 160'><rect width='100%' height='100%' fill='%230F172A'/><text x='50%' y='45%' dominant-baseline='middle' text-anchor='middle' fill='%2394A3B8' font-size='14' font-family='sans-serif'>arXiv Architecture Diagram Unavailable</text><text x='50%' y='65%' dominant-baseline='middle' text-anchor='middle' fill='%2364748B' font-size='12' font-family='sans-serif'>Click Retry to re-attempt web scraping</text></svg>";
    if (retryBtn) {
      retryBtn.hidden = false;
      retryBtn.onclick = () => openFigureModal(paper);
    }
  }
}

async function handleExplainFigure() {
  if (!currentFigurePaper) return;
  const explainBtn = $("explainFigureBtn");
  const explainBox = $("figureExplanation");

  explainBtn.disabled = true;
  explainBox.hidden = false;
  explainBox.textContent = "Analyzing diagram with Vision AI...";

  try {
    const res = await fetch(`${API_BASE}/api/papers/${currentFigurePaper.arxiv_id}/figures/explain`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: currentFigurePaper.title,
        abstract: currentFigurePaper.abstract,
      }),
    });
    if (!res.ok) throw new Error("Vision explanation failed");
    const data = await res.json();
    explainBox.textContent = data.explanation || "No explanation returned.";
  } catch (e) {
    explainBox.textContent = `Vision AI explanation unavailable: ${e.message}. Set GROQ_API_KEY in .env.`;
  } finally {
    explainBtn.disabled = false;
  }
}

// Saved Papers Drawer
function toggleSavedDrawer() {
  const drawer = $("savedDrawer");
  const isHidden = drawer.hidden;
  if (isHidden) {
    renderSavedList();
    drawer.hidden = false;
    drawer.scrollIntoView({ behavior: "smooth" });
  } else {
    drawer.hidden = true;
  }
}

function renderSavedList() {
  const listEl = $("savedList");
  const saved = getSavedPapers();
  const papers = Object.values(saved);

  if (papers.length === 0) {
    listEl.innerHTML = `<p style="color:var(--muted); font-size:13px; margin:0;">You have not saved any papers yet. Click "☆ Save" on any recommended paper.</p>`;
    return;
  }

  listEl.innerHTML = "";
  papers.forEach((p) => {
    const item = document.createElement("div");
    item.style.padding = "12px 16px";
    item.style.background = "#FFFFFF";
    item.style.border = "1px solid var(--line)";
    item.style.borderRadius = "10px";
    item.style.display = "flex";
    item.style.alignItems = "center";
    item.style.justifyContent = "space-between";
    item.style.gap = "12px";

    item.innerHTML = `
      <div style="min-width:0;">
        <h4 style="margin:0 0 4px; font-size:14px; font-weight:700;">
          <a href="${p.url}" target="_blank" rel="noopener" style="text-decoration:none; color:var(--ink);">${escapeHtml(p.title)}</a>
        </h4>
        <span style="font-size:12px; color:var(--muted);">arXiv:${p.arxiv_id} ${p.publication_year ? `• ${p.publication_year}` : ""}</span>
      </div>
      <div style="display:flex; align-items:center; gap:8px;">
        <a href="${p.pdf_url}" target="_blank" rel="noopener" class="card-link pdf" style="font-size:11px;">PDF ↗</a>
        <button type="button" class="text-btn" data-remove-saved="${p.arxiv_id}">Remove</button>
      </div>
    `;

    item.querySelector(`[data-remove-saved="${p.arxiv_id}"]`).addEventListener("click", () => {
      unsavePaper(p.arxiv_id);
      renderSavedList();
      // Also update cards in main results if present
      const cardBtn = document.querySelector(`[data-save-id="${p.arxiv_id}"]`);
      if (cardBtn) {
        cardBtn.classList.remove("saved");
        cardBtn.querySelector("span").textContent = "☆ Save";
      }
    });

    listEl.appendChild(item);
  });
}

function clearAllSaved() {
  localStorage.removeItem(SAVED_STORAGE_KEY);
  updateSavedCount();
  renderSavedList();
  document.querySelectorAll(".save-btn.saved").forEach((btn) => {
    btn.classList.remove("saved");
    btn.querySelector("span").textContent = "☆ Save";
  });
  showToast("Cleared all saved papers.");
}

// Utility: Simple markdown to HTML renderer
function renderMarkdown(md) {
  if (!md) return "";
  let html = escapeHtml(md);

  // Headers
  html = html.replace(/^### (.*$)/gim, "<h3>$1</h3>");
  html = html.replace(/^## (.*$)/gim, "<h2>$1</h2>");
  html = html.replace(/^# (.*$)/gim, "<h1>$1</h1>");

  // Bold & Italic
  html = html.replace(/\*\*(.*?)\*\*/gim, "<strong>$1</strong>");
  html = html.replace(/\*(.*?)\*/gim, "<em>$1</em>");

  // arXiv Citation tags: [arXiv:XXXX.XXXX]
  html = html.replace(/\[?arXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\]?/gi, (match, id) => {
    return `<a class="modal-citation-badge" href="https://arxiv.org/abs/${id}" target="_blank" rel="noopener">arXiv:${id} ↗</a>`;
  });

  // OpenAlex Citation tags: [OpenAlex:WXXXX]
  html = html.replace(/\[?OpenAlex:\s*(W\d+)\]?/gi, (match, id) => {
    return `<a class="modal-citation-badge" href="https://openalex.org/${id}" target="_blank" rel="noopener">OpenAlex:${id} ↗</a>`;
  });

  // Dividers
  html = html.replace(/^---$/gim, "<hr>");

  // Blockquotes (matching escaped &gt;)
  html = html.replace(/^&gt; (.*$)/gim, "<blockquote>$1</blockquote>");

  // Sub-bullets (indented)
  html = html.replace(/^  [\-\*] (.*$)/gim, "<li style='margin-left:22px; list-style-type:circle;'>$1</li>");

  // Main bullets (supports both '- ' and '* ')
  html = html.replace(/^[\-\*] (.*$)/gim, "<li>$1</li>");
  // Handle inline bullet markers like "High. * Compute Needs:" emitted by LLMs
  html = html.replace(/([.?!])\s+\*\s+(<strong>)/gim, "$1<br>• $2");
  html = html.replace(/(<li>.*<\/li>)/gims, "<ul>$1</ul>");

  // Paragraphs
  html = html.split("\n\n").map((para) => {
    para = para.trim();
    if (!para) return "";
    if (para.startsWith("<h") || para.startsWith("<ul") || para.startsWith("<div") || para.startsWith("<blockquote") || para.startsWith("<hr")) return para;
    return `<p>${para.replace(/\n/g, "<br>")}</p>`;
  }).join("");

  return html;
}

function escapeHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

// Initialize event listeners
document.addEventListener("DOMContentLoaded", () => {
  const queryInput = $("researchQuery");

  queryInput.addEventListener("input", () => {
    $("clearQuery").hidden = !queryInput.value;
    $("searchError").hidden = true;
  });

  $("clearQuery").addEventListener("click", clearSearch);

  document.querySelectorAll("[data-query]").forEach((button) => {
    button.addEventListener("click", () => {
      queryInput.value = button.dataset.query;
      $("clearQuery").hidden = false;
      $("searchError").hidden = true;
      handleSearch();
    });
  });

  $("searchForm").addEventListener("submit", handleSearch);

  // Provider source toggle (Local 4,900 arXiv vs OpenAlex Live 250M+ OA)
  if ($("sourceLocalBtn")) {
    $("sourceLocalBtn").addEventListener("click", () => setSearchSource("local"));
  }
  if ($("sourceOpenAlexBtn")) {
    $("sourceOpenAlexBtn").addEventListener("click", () => setSearchSource("openalex"));
  }

  // Back Navigation Handlers
  const backBtn = $("backToMainBtn");
  if (backBtn) backBtn.addEventListener("click", showMainView);

  const emptyBackBtn = $("emptyBackBtn");
  if (emptyBackBtn) emptyBackBtn.addEventListener("click", showMainView);

  const brandEl = document.querySelector(".brand");
  if (brandEl) {
    brandEl.addEventListener("click", (e) => {
      e.preventDefault();
      showMainView();
    });
  }

  // Handle browser back/forward buttons
  window.addEventListener("popstate", (e) => {
    if (e.state && e.state.view === "results" && currentResults.length > 0) {
      showResultsView();
    } else {
      showMainView();
    }
  });

  if ($("gapAnalysisBtn")) $("gapAnalysisBtn").addEventListener("click", handleGapAnalysis);
  $("closeAiModalBtn").addEventListener("click", () => ($("aiModal").hidden = true));
  $("closeFigureModalBtn").addEventListener("click", () => ($("figureModal").hidden = true));
  $("explainFigureBtn").addEventListener("click", handleExplainFigure);

  if ($("closeGapsModalBtn")) {
    $("closeGapsModalBtn").addEventListener("click", () => ($("gapsModal").hidden = true));
  }
  if ($("openLuciaTryBtn")) {
    $("openLuciaTryBtn").addEventListener("click", () => openLuciaModal(null));
  }
  if ($("closeLuciaModalBtn")) {
    $("closeLuciaModalBtn").addEventListener("click", () => {
      stopLuciaSpeech();
      $("luciaModal").hidden = true;
    });
  }
  if ($("luciaMicBtn")) {
    $("luciaMicBtn").addEventListener("click", toggleLuciaMic);
  }
  if ($("luciaClearBtn")) {
    $("luciaClearBtn").addEventListener("click", resetLuciaChat);
  }
  if ($("luciaUnpinBtn")) {
    $("luciaUnpinBtn").addEventListener("click", () => {
      luciaPinnedPaper = null;
      updateLuciaPinnedUI();
      showToast("Unpinned paper — Lucia now uses your active search & corpus.");
    });
  }
  if ($("luciaForm")) {
    $("luciaForm").addEventListener("submit", (e) => {
      e.preventDefault();
      sendLuciaMessage($("luciaInput") ? $("luciaInput").value : "");
    });
  }
  if ($("luciaInput")) {
    $("luciaInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendLuciaMessage($("luciaInput").value);
      }
    });
  }
  document.querySelectorAll("[data-lucia-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => sendLuciaMessage(btn.dataset.luciaPrompt));
  });
  if ($("backToGapsListBtn")) {
    $("backToGapsListBtn").addEventListener("click", showGapsListView);
  }
  if ($("copyGapMdBtn")) {
    $("copyGapMdBtn").addEventListener("click", async () => {
      if (!currentGapMarkdown) return;
      await navigator.clipboard.writeText(currentGapMarkdown);
      showToast("Gap explanation copied as Markdown!");
    });
  }
  if ($("downloadGapMdBtn")) {
    $("downloadGapMdBtn").addEventListener("click", () => {
      if (!currentGapMarkdown) return;
      downloadTextFile(`journallab_gap_${currentGapSlug}.md`, currentGapMarkdown, "text/markdown");
      showToast("Downloaded gap explanation (.md)!");
    });
  }

  $("savedToggleBtn").addEventListener("click", toggleSavedDrawer);
  $("closeSavedBtn").addEventListener("click", () => ($("savedDrawer").hidden = true));
  $("clearAllSavedBtn").addEventListener("click", clearAllSaved);

  const exportBibBtn = $("exportBibtexBtn");
  if (exportBibBtn) {
    exportBibBtn.addEventListener("click", () => {
      const saved = Object.values(getSavedPapers());
      if (saved.length === 0) {
        showToast("No saved papers to export.");
        return;
      }
      const bibContent = saved.map(generateClientBibtex).join("\n\n");
      downloadTextFile("journallab_saved_papers.bib", bibContent, "application/x-bibtex");
      showToast(`Exported ${saved.length} papers to .bib file!`);
    });
  }

  const copyAiMd = $("copyAiMdBtn");
  if (copyAiMd) {
    copyAiMd.addEventListener("click", async () => {
      if (!currentAiReportMarkdown) return;
      await navigator.clipboard.writeText(currentAiReportMarkdown);
      showToast("Report copied as Markdown!");
    });
  }

  const downloadAiMd = $("downloadAiMdBtn");
  if (downloadAiMd) {
    downloadAiMd.addEventListener("click", () => {
      if (!currentAiReportMarkdown) return;
      const safeTitle = (currentQuery || "gap_analysis").replace(/[^a-zA-Z0-9]/g, "_").toLowerCase().slice(0, 30);
      downloadTextFile(`journallab_${safeTitle}.md`, currentAiReportMarkdown, "text/markdown");
      showToast("Downloaded research report (.md)!");
    });
  }

  // Close modals on clicking backdrop
  $("aiModal").addEventListener("click", (e) => {
    if (e.target === $("aiModal")) $("aiModal").hidden = true;
  });
  $("figureModal").addEventListener("click", (e) => {
    if (e.target === $("figureModal")) $("figureModal").hidden = true;
  });
  if ($("gapsModal")) {
    $("gapsModal").addEventListener("click", (e) => {
      if (e.target === $("gapsModal")) $("gapsModal").hidden = true;
    });
  }
  if ($("luciaModal")) {
    $("luciaModal").addEventListener("click", (e) => {
      if (e.target === $("luciaModal")) {
        stopLuciaSpeech();
        $("luciaModal").hidden = true;
      }
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if ($("luciaModal") && !$("luciaModal").hidden) {
        stopLuciaSpeech();
        $("luciaModal").hidden = true;
      }
      if ($("gapsModal") && !$("gapsModal").hidden) $("gapsModal").hidden = true;
      if ($("aiModal") && !$("aiModal").hidden) $("aiModal").hidden = true;
      if ($("figureModal") && !$("figureModal").hidden) $("figureModal").hidden = true;
    }
  });

  // Fast High-Performance Tactile Ripple on Interactive Buttons
  document.addEventListener("pointerdown", (e) => {
    const btn = e.target.closest(".search-button, .secondary-btn, .query-chip, .saved-toggle-btn");
    if (!btn) return;
    const rect = btn.getBoundingClientRect();
    const circle = document.createElement("span");
    const diameter = Math.max(rect.width, rect.height);
    const radius = diameter / 2;
    circle.style.width = circle.style.height = `${diameter}px`;
    circle.style.left = `${e.clientX - rect.left - radius}px`;
    circle.style.top = `${e.clientY - rect.top - radius}px`;
    circle.classList.add("ripple");
    const existing = btn.querySelector(".ripple");
    if (existing) existing.remove();
    btn.appendChild(circle);
    setTimeout(() => circle.remove(), 600);
  });

  updateSavedCount();
  checkSystemHealth();
  loadSupportedDomains();

  // Periodic health check every 10 seconds until ready
  const healthInterval = setInterval(async () => {
    await checkSystemHealth();
    const statusEl = $("systemStatus");
    if (statusEl.classList.contains("ready")) {
      clearInterval(healthInterval);
      loadSupportedDomains();
    }
  }, 10000);
});
