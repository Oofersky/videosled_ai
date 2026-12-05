
const STATUS_RU = {
  uploaded: "Загружен", analyzing: "Анализируется", needs_clarification: "Требует уточнения",
  cameras_found: "Камеры найдены", ready_for_review: "Готов к проверке", completed: "Завершён",
};
let requests = [], selectedId = null, selectedVideo = null;
let map, markersLayer, fovLayer, shopsLayer, streetPin = null;
let regionReady = false, mapReady = false, pollTimer = null;
let shopsLoaded = false, shopsLoading = false;
let kgdRing = null, liveCam = null, liveStream = null, liveClockTimer = null;
let streetSuggestTimer = null, streetSuggestItems = [];
const KGD_BOUNDS = L.latLngBounds([54.3239, 19.4042], [55.2996, 22.8864]);
// почти без запаса — соседние страны не показываем
const MAP_SOFT_BOUNDS = KGD_BOUNDS.pad(0.04);
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
const prettyPdfName = (name) => {
  const s = String(name || "").trim();
  if (!s) return "";
  const base = s.split(/[/\\]/).pop() || s;
  return base.length > 48 ? base.slice(0, 45) + "…" : base;
};
const prettyVideoLabel = (label) => String(label || "запись")
  .replace(/\s*·\s*датасет/gi, "")
  .replace(/^Демо[-\s]*/i, "")
  .replace(/\bдемо\b/gi, "")
  .replace(/\s{2,}/g, " ")
  .trim() || "запись";
const shortHm = (t) => {
  const s = String(t || "").trim();
  if (!s) return "";
  const m = s.match(/^(\d{1,2}):(\d{2})/);
  return m ? `${m[1].padStart(2, "0")}:${m[2]}` : s.slice(0, 5);
};
const analyzeJobs = new Map(); // id -> { mediaUrl, progress, status, timer }
const videoEventBadge = (v) => {
  const job = analyzeJobs.get(v.id);
  const prog = job?.progress ?? v.analysis_progress;
  if ((v.analysis_status === "analyzing" || job?.status === "running") && prog != null) {
    return `ИИ ${Math.max(0, Math.min(100, Math.round(Number(prog) || 0)))}%`;
  }
  if (v.analysis_status === "analyzing" || job?.status === "running") return "ИИ…";
  if (v.event === "dtp") return "ДТП";
  if (v.event === "fire" || v.event === "smoke") return "Пожар";
  if (v.event === "fight") return "Драка";
  if (v.event === "road_crack" || v.event === "road_damage") return "Трещина";
  if (v.uploaded && !v.event) return "Загрузка";
  if ((v.request_type || "") === "period" || v.analysis_skipped) return "Период";
  return "";
};
const reduceMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Custom select — keeps native <select> as source of truth for .value / change */
const ddRegistry = new Map();
function enhanceSelect(select, { block = false } = {}) {
  if (!select || select.dataset.dd === "1") return ddRegistry.get(select);
  select.dataset.dd = "1";
  select.classList.add("dd-native");
  select.setAttribute("tabindex", "-1");
  select.setAttribute("aria-hidden", "true");

  const wrap = document.createElement("div");
  wrap.className = "dd" + (block || select.style.width === "100%" || select.getAttribute("style")?.includes("width:100%") || select.getAttribute("style")?.includes("flex:1") ? " dd-block" : "");
  if (select.style.flex) wrap.style.flex = select.style.flex;
  if (select.getAttribute("style")?.includes("flex:1")) wrap.style.flex = "1";
  select.parentNode.insertBefore(wrap, select);
  wrap.appendChild(select);

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "dd-trigger";
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  trigger.innerHTML = `<span class="dd-label"></span>
    <svg class="dd-chevron" viewBox="0 0 16 16" aria-hidden="true"><path fill="currentColor" d="M4.2 6.2a.75.75 0 0 1 1.06 0L8 8.94l2.74-2.74a.75.75 0 1 1 1.06 1.06l-3.27 3.27a.75.75 0 0 1-1.06 0L4.2 7.26a.75.75 0 0 1 0-1.06z"/></svg>`;
  const menu = document.createElement("ul");
  menu.className = "dd-menu";
  menu.setAttribute("role", "listbox");
  wrap.appendChild(trigger);
  wrap.appendChild(menu);

  const api = {
    rebuild() {
      const label = trigger.querySelector(".dd-label");
      menu.replaceChildren();
      [...select.options].forEach((opt, idx) => {
        const li = document.createElement("li");
        li.setAttribute("role", "none");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "dd-option";
        btn.setAttribute("role", "option");
        btn.dataset.value = opt.value;
        btn.textContent = opt.textContent;
        btn.setAttribute("aria-selected", opt.selected ? "true" : "false");
        btn.onclick = (e) => {
          e.stopPropagation();
          select.value = opt.value;
          select.dispatchEvent(new Event("change", { bubbles: true }));
          api.sync();
          api.close();
          trigger.focus();
        };
        li.appendChild(btn);
        menu.appendChild(li);
        if (opt.selected) label.textContent = opt.textContent || "—";
        if (!select.value && idx === 0 && !label.textContent) label.textContent = opt.textContent;
      });
      const cur = select.options[select.selectedIndex];
      label.textContent = cur ? cur.textContent : "—";
    },
    sync() {
      const label = trigger.querySelector(".dd-label");
      const cur = select.options[select.selectedIndex];
      label.textContent = cur ? cur.textContent : "—";
      menu.querySelectorAll(".dd-option").forEach(btn => {
        btn.setAttribute("aria-selected", btn.dataset.value === select.value ? "true" : "false");
      });
    },
    open() {
      document.querySelectorAll(".dd.open").forEach(el => {
        if (el !== wrap) el.classList.remove("open");
      });
      wrap.classList.add("open");
      trigger.setAttribute("aria-expanded", "true");
      const selBtn = menu.querySelector('.dd-option[aria-selected="true"]') || menu.querySelector(".dd-option");
      if (selBtn && !reduceMotion()) selBtn.focus();
    },
    close() {
      wrap.classList.remove("open");
      trigger.setAttribute("aria-expanded", "false");
    },
    toggle() { wrap.classList.contains("open") ? api.close() : api.open(); },
  };

  trigger.onclick = (e) => { e.stopPropagation(); api.toggle(); };
  trigger.onkeydown = (e) => {
    if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
      e.preventDefault(); api.open();
    } else if (e.key === "Escape") api.close();
  };
  menu.onkeydown = (e) => {
    const opts = [...menu.querySelectorAll(".dd-option")];
    const i = opts.indexOf(document.activeElement);
    if (e.key === "Escape") { e.preventDefault(); api.close(); trigger.focus(); }
    if (e.key === "ArrowDown") { e.preventDefault(); (opts[i + 1] || opts[0])?.focus(); }
    if (e.key === "ArrowUp") { e.preventDefault(); (opts[i - 1] || opts[opts.length - 1])?.focus(); }
    if (e.key === "Home") { e.preventDefault(); opts[0]?.focus(); }
    if (e.key === "End") { e.preventDefault(); opts[opts.length - 1]?.focus(); }
  };

  api.rebuild();
  ddRegistry.set(select, api);
  return api;
}
function refreshSelect(select) {
  const api = ddRegistry.get(select) || enhanceSelect(select);
  api?.rebuild();
  return api;
}
function closeAllDd() {
  document.querySelectorAll(".dd.open").forEach(el => {
    el.classList.remove("open");
    el.querySelector(".dd-trigger")?.setAttribute("aria-expanded", "false");
  });
}
document.addEventListener("click", closeAllDd);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeAllDd(); });
function toast(msg) {
  const el = $("toast"); el.textContent = msg; el.classList.add("show");
  clearTimeout(el._t); el._t = setTimeout(() => el.classList.remove("show"), 3200);
}
function showZipDownloadedModal() {
  const el = $("zipDownloadedModal");
  if (el) el.hidden = false;
}
function hideZipDownloadedModal() {
  const el = $("zipDownloadedModal");
  if (el) el.hidden = true;
}
function bindZipDownloadModal(el) {
  if (!el || el.dataset.zipModalBound === "1") return;
  el.dataset.zipModalBound = "1";
  el.addEventListener("click", () => {
    setTimeout(showZipDownloadedModal, 250);
  });
}
async function api(url, opts) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : (data.detail && JSON.stringify(data.detail)) || res.statusText);
  return data;
}
function fmtDate(iso) {
  if (!iso) return "—";
  try { return new Date(iso).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" }); }
  catch { return iso; }
}

async function activateTab(name, opts = {}) {
  const btn = document.querySelector(`#tabs button[data-tab="${name}"]`);
  if (!btn) return;
  document.querySelectorAll("#tabs button").forEach(b => b.classList.remove("active"));
  document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
  btn.classList.add("active");
  $("tab-" + name).classList.add("active");
  if (name === "desk") await refreshDesk();
  if (name === "map") {
    requestAnimationFrame(async () => {
      ensureMap();
      await ensureRegionMask();
      await refreshMap();
      map.invalidateSize({ animate: false });
      setTimeout(() => map.invalidateSize({ animate: false }), 120);
    });
  }
  if (name === "videos" && opts.skipVideos !== true) await loadVideos(opts.requestId);
  if (name === "ops") await loadOps();
}
document.querySelectorAll("#tabs button").forEach(btn => {
  btn.onclick = () => activateTab(btn.dataset.tab);
});

const DESK_ACTION = new Set(["uploaded", "analyzing", "needs_clarification", "cameras_found", "ready_for_review"]);
const deskNextAction = (r) => {
  const fromOutcome = r.outcome?.next_action || r.camera_match?.outcome?.next_action;
  if (fromOutcome) return fromOutcome;
  return ({
    uploaded: "Проверить извлечение данных",
    analyzing: "Дождаться анализа",
    needs_clarification: "Уточнить данные",
    cameras_found: "Выбрать камеру и перейти к архиву",
    ready_for_review: "Проверить результат и выгрузку",
    completed: "Готово",
  })[r.status] || "Открыть обращение";
};
const deskSubject = (r) => {
  const ex = r.extracted || {};
  const bits = [ex.address, ex.event_types?.join(", "), prettyPdfName(r.pdf_name)].filter(Boolean);
  return bits.join(" · ") || "Предмет не извлечён";
};
const deskInPeriod = (r, period, now = new Date()) => {
  const t = r.created_at ? new Date(r.created_at) : null;
  if (!t || Number.isNaN(+t)) return period === "all";
  if (period === "all") return true;
  if (period === "7d") return (now - t) <= 7 * 864e5;
  if (period === "today") {
    return t.getFullYear() === now.getFullYear() && t.getMonth() === now.getMonth() && t.getDate() === now.getDate();
  }
  if (period === "night") {
    const start = new Date(now);
    if (now.getHours() < 8) start.setDate(start.getDate() - 1);
    start.setHours(18, 0, 0, 0);
    return t >= start;
  }
  return true;
};
let deskRows = [];
async function refreshDesk() {
  try {
    const data = await api("/api/requests");
    deskRows = data.requests || [];
  } catch {
    deskRows = requests.slice();
  }
  renderDesk();
}
function renderDesk() {
  const summary = $("deskSummary");
  const body = $("deskTableBody");
  const empty = $("deskEmpty");
  if (!summary || !body) return;
  const period = $("deskPeriod")?.value || "today";
  const status = $("deskStatus")?.value ?? "action";
  const q = ($("deskSearch")?.value || "").trim().toLowerCase();
  const inPeriod = deskRows.filter(r => deskInPeriod(r, period));
  const open = inPeriod.filter(r => DESK_ACTION.has(r.status));
  const review = inPeriod.filter(r => r.status === "ready_for_review" || r.status === "cameras_found");
  const done = inPeriod.filter(r => r.status === "completed");
  const night = deskRows.filter(r => deskInPeriod(r, "night"));
  summary.innerHTML = `
    <div class="desk-stat"><b>${open.length}</b><span>Необработанные<br>в&nbsp;работе</span></div>
    <div class="desk-stat"><b>${review.length}</b><span>Ожидают<br>проверки</span></div>
    <div class="desk-stat"><b>${done.length}</b><span>Завершённые<br>за&nbsp;период</span></div>
    <div class="desk-stat"><b>${night.length}</b><span>С&nbsp;прошлой смены<br>или&nbsp;за&nbsp;ночь</span></div>`;
  let rows = inPeriod.slice();
  if (status === "action") rows = rows.filter(r => DESK_ACTION.has(r.status));
  else if (status) rows = rows.filter(r => r.status === status);
  if (q) {
    rows = rows.filter(r => {
      const hay = [r.id, r.organization, r.pdf_name, deskSubject(r), r.status_ru || STATUS_RU[r.status]]
        .map(x => String(x || "").toLowerCase()).join(" ");
      return hay.includes(q);
    });
  }
  const rank = (s) => ({ needs_clarification: 0, ready_for_review: 1, cameras_found: 2, analyzing: 3, uploaded: 4, completed: 9 }[s] ?? 5);
  rows.sort((a, b) => rank(a.status) - rank(b.status) || String(b.created_at || "").localeCompare(String(a.created_at || "")));
  body.replaceChildren();
  if (empty) empty.hidden = rows.length > 0;
  rows.forEach(r => {
    const tr = document.createElement("tr");
    tr.tabIndex = 0;
    tr.innerHTML = `
      <td class="mono">${esc(r.id)}</td>
      <td>${esc(r.organization || "Не указан")}</td>
      <td>${esc(fmtDate(r.created_at))}</td>
      <td>${esc(deskSubject(r))}</td>
      <td><span class="badge ${esc(r.status)}">${esc(r.status_ru || STATUS_RU[r.status] || r.status)}</span></td>
      <td>${esc(deskNextAction(r))}</td>`;
    const openReq = () => {
      selectedId = r.id;
      activateTab("requests");
      loadRequests();
    };
    tr.onclick = openReq;
    tr.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openReq(); } };
    body.append(tr);
  });
}

async function loadRequests() {
  const status = $("reqStatus").value, q = $("reqSearch").value.trim();
  const qs = new URLSearchParams();
  if (status) qs.set("status", status);
  if (q) qs.set("q", q);
  const data = await api("/api/requests?" + qs.toString());
  requests = data.requests || [];
  renderReqList();
  if (selectedId) {
    const row = requests.find(r => r.id === selectedId);
    if (row) renderDetail(row);
    else {
      try { renderDetail(await api("/api/requests/" + selectedId)); }
      catch { selectedId = null; $("reqDetail").innerHTML = `<p class="muted">Выберите обращение.</p>`; }
    }
  }
  if (requests.some(r => r.status === "analyzing") && !pollTimer) pollTimer = setInterval(loadRequests, 1500);
  if (pollTimer && !requests.some(r => r.status === "analyzing")) { clearInterval(pollTimer); pollTimer = null; }
  if ($("tab-desk")?.classList.contains("active")) await refreshDesk();
}

function renderReqList() {
  const box = $("reqList"); box.replaceChildren();
  if (!requests.length) { box.innerHTML = `<div class="empty">Нет обращений. Загрузите PDF-запрос.</div>`; return; }
  requests.forEach(r => {
    const el = document.createElement("article");
    el.className = "row" + (r.id === selectedId ? " selected" : "");
    const ex = r.extracted || {};
    el.innerHTML = `<div><h3>${esc(r.organization || "Организация не указана")}</h3>
      <div class="meta">${esc(fmtDate(r.created_at))} · ${esc(ex.address || "адрес не извлечён")}<br>${esc(prettyPdfName(r.pdf_name))}</div></div>
      <span class="badge ${esc(r.status)}">${esc(r.status_ru || STATUS_RU[r.status] || r.status)}</span>`;
    el.onclick = () => { selectedId = r.id; renderReqList(); renderDetail(r); };
    box.append(el);
  });
}

function renderDetail(r) {
  const ex = r.extracted || {}, match = r.camera_match || {};
  const primary = match.primary || [], alts = match.alternatives || [], warns = r.warnings || [];
  const excluded = match.excluded || [], altSrc = match.alt_sources || [];
  const outcome = r.outcome || match.outcome || {};
  const rtype = ex.request_type === "event" ? "Поиск события" : (ex.request_type === "period" ? "Записи за период" : "тип не определён");
  $("reqDetail").innerHTML = `
    <h2>${esc(r.organization || "Обращение")}</h2>
    <div class="req-meta">${esc(fmtDate(r.created_at))} · ${esc(ex.address || "адрес не извлечён")}
      <span class="badge ${esc(r.status)}">${esc(r.status_ru || STATUS_RU[r.status])}</span>
    </div>
    <p class="muted" style="margin:8px 0 0">Тип запроса: <b>${esc(rtype)}</b>${ex.event_types?.length ? " · признаки: " + esc(ex.event_types.join(", ")) : ""}</p>
    ${outcome.message ? `<div class="cam-info" style="margin-top:10px"><b>${esc(outcome.code || "результат")}</b><br>${esc(outcome.message)}${outcome.detail ? `<br>${esc(outcome.detail)}` : ""}${outcome.next_action ? `<br><span class="muted">Дальше: ${esc(outcome.next_action)}</span>` : ""}${r.archive_diagnosis?.indexed_dates?.length ? `<br><span class="muted">Даты в индексе: ${esc(r.archive_diagnosis.indexed_dates.slice(-8).join(", "))}</span>` : ""}</div>` : ""}
    ${r.clarification_draft ? `<pre class="cam-info" style="white-space:pre-wrap;margin-top:10px">${esc(r.clarification_draft)}</pre>` : ""}
    ${(() => {
      // жёлтая плашка — только короткие warnings, без дубля outcome/архивной диагностики
      const omit = new Set([outcome.message, outcome.next_action, outcome.detail].filter(Boolean).map(String));
      const clean = warns.filter(w => {
        const s = String(w || "").trim();
        if (!s) return false;
        if (/OCR|Tesseract|со скана|проверьте поля|сырое|дебаг/i.test(s)) return false;
        if (omit.has(s)) return false;
        if (outcome.message && (s.includes(outcome.message) || outcome.message.includes(s))) return false;
        if (outcome.detail && (s.includes(outcome.detail) || outcome.detail.includes(s))) return false;
        if (/архив|срок хранения|индекс|подключённ|хранилище|записей нет|видеоархив|слоты:|даты в индексе/i.test(s)) return false;
        return true;
      });
      return clean.length ? `<ul class="warns">${clean.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "";
    })()}
    <div class="req-stack">
      <section class="req-block req-block-cams">
        <div class="req-cams">
          <div class="req-cams-head">
            <h3>Камеры</h3>
            <button type="button" class="btn ghost" id="gotoMap" ${primary.length || alts.length ? "" : "disabled"}>Карта камер</button>
          </div>
          <div class="list" id="camPick"></div>
          ${excluded.length ? `<details style="margin-top:10px"><summary class="muted">Исключённые (${excluded.length})</summary><ul class="warns">${excluded.slice(0,12).map(e => `<li>${esc(e.name || e.id)} — ${esc(e.reason)}</li>`).join("")}</ul></details>` : ""}
          ${altSrc.length ? `<details style="margin-top:8px" open><summary>Доп. источники рядом (магазины/школы…)</summary><ul class="warns">${altSrc.slice(0,10).map(s => `<li>${esc(s.name)} · ${esc(s.kind)} — только официальный запрос</li>`).join("")}</ul></details>` : ""}
        </div>
      </section>
      <section class="req-block req-block-pdf">
        <h3>Уточнить поиск</h3>
        <p class="muted" style="margin:4px 0 10px">Уточнения применяются к следующему поиску и не заменяют исходные данные PDF.</p>
        <div class="fields">
          <label>Описание события<input id="ref_event" value="${esc(ex.refinement?.event_description || "")}" placeholder="Например: столкновение автомобилей" /></label>
          <label>Участок или ориентир<input id="ref_area" value="${esc(ex.refinement?.area_hint || "")}" placeholder="Уточнённый адрес или ориентир" /></label>
          <label>Дата поиска<input id="ref_date" type="date" value="${esc(ex.refinement?.date || ex.date || "")}" /></label>
          <label>Интервал поиска<div class="time-range"><input id="ref_from" type="time" value="${esc(ex.refinement?.time_from || ex.time_from || "")}" /><span class="time-sep">по</span><input id="ref_to" type="time" value="${esc(ex.refinement?.time_to || ex.time_to || "")}" /></div></label>
          <label class="full">Комментарий оператору<textarea id="ref_comment" rows="2" placeholder="Необязательное уточнение">${esc(ex.refinement?.comment || "")}</textarea></label>
        </div>
        <div class="actions"><button type="button" class="btn ghost" id="applyRefinement">Сохранить уточнение</button><button type="button" class="btn" id="repeatSearch">Повторить поиск камер</button></div>
        ${r.search_history?.length ? `<details class="muted"><summary>История уточнений и поисков (${r.search_history.length})</summary>${r.search_history.map((h, i) => `<p>${i + 1}. ${esc(JSON.stringify(h.criteria || h))}</p>`).join("")}</details>` : ""}
      </section>
      <section class="req-block req-block-pdf">
        <h3>Данные из PDF</h3>
        <div class="fields">
          <label>Организация<input id="f_org" value="${esc(ex.organization || r.organization || "")}" /></label>
          <label>Адрес<input id="f_addr" value="${esc(ex.address || "")}" /></label>
          <label>Дата<input id="f_date" type="date" value="${esc((ex.date || "").slice(0,10))}" /></label>
          <label class="field-period">Период времени
            <div class="time-range">
              <input id="f_from" type="time" value="${esc(ex.time_from || "")}" aria-label="С" />
              <span class="time-sep">по</span>
              <input id="f_to" type="time" value="${esc(ex.time_to || "")}" aria-label="По" />
            </div>
          </label>
          <label>Тип
            <select id="f_rtype" class="camera-sort">
              <option value="" ${!ex.request_type ? "selected" : ""}>—</option>
              <option value="period" ${ex.request_type === "period" ? "selected" : ""}>Период</option>
              <option value="event" ${ex.request_type === "event" ? "selected" : ""}>Событие</option>
            </select>
          </label>
          <label class="field-narrow">Расширение, мин
            <select id="f_pad" class="camera-sort">
              <option value="0">0</option><option value="5">5</option><option value="10">10</option><option value="15">15</option>
            </select>
          </label>
          <label class="full">Описание места<textarea id="f_place" rows="3">${esc(ex.place_description || "")}</textarea></label>
        </div>
        <div class="actions">
          <button type="button" class="btn" id="saveExtracted">Сохранить и пересчитать</button>
        </div>
      </section>
    </div>`;
  enhanceSelect($("f_rtype"));
  enhanceSelect($("f_pad"));
  const camBox = $("camPick");
  const cams = [...primary.map(c => ({...c, _kind: "primary"})), ...alts.map(c => ({...c, _kind: "alt"}))];
  if (!cams.length) camBox.innerHTML = `<div class="empty">${esc((outcome.message) || "Камеры ещё не подобраны. Уточните данные и сохраните.")}</div>`;
  else cams.forEach(c => {
    const el = document.createElement("article");
    el.className = "row";
    const bits = [
      c._kind === "primary" ? "Подходит" : "Альтернатива",
      c.distance_m != null ? `${c.distance_m} м` : "",
      c.archive_ok ? "архив есть" : "нет архива на дату",
    ].filter(Boolean);
    el.innerHTML = `<div><h3>${esc(c.name || c.id)}${c.id === r.selected_camera_id ? " · выбрана" : ""}</h3>
      <div class="meta">${esc(c.address || "")}${bits.length ? `<br>${esc(bits.join(" · "))}` : ""}</div></div>
      <button type="button" class="btn" data-cam="${esc(c.id)}">Выбрать</button>`;
    el.querySelector("button").onclick = async (ev) => {
      ev.stopPropagation();
      const btn = ev.currentTarget;
      btn.disabled = true;
      try {
        const pad = Number($("f_pad").value || 0);
        const updated = await api("/api/requests/" + r.id + "/select-camera", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ camera_id: c.id, pad_minutes: pad }),
        });
        selectedId = updated.id;
        const vids = updated.videos || [];
        await loadRequests();
        if (!vids.length) {
          toast((updated.outcome && updated.outcome.message) || "Записей в архиве за интервал нет");
          return;
        }
        toast(`Извлечено фрагментов: ${vids.length}`);
        await activateTab("videos", { requestId: updated.id });
        const first = vids[0];
        if (first) showVideo({ ...first, request_id: updated.id });
      } catch (e) { toast(String(e.message || e)); }
      finally { btn.disabled = false; }
    };
    camBox.append(el);
  });
  $("saveExtracted").onclick = async () => {
    try {
      const body = {
        organization: $("f_org").value.trim(), address: $("f_addr").value.trim(),
        date: $("f_date").value || null, time_from: $("f_from").value || null,
        time_to: $("f_to").value || null, place_description: $("f_place").value.trim(),
        request_type: $("f_rtype").value || null,
      };
      const updated = await api("/api/requests/" + r.id + "/extracted", {
        method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
      });
      selectedId = updated.id; toast("Данные обновлены"); await loadRequests();
    } catch (e) { toast(String(e.message || e)); }
  };
  const refinementBody = () => ({
    event_description: $("ref_event").value.trim() || null,
    area_hint: $("ref_area").value.trim() || null,
    date: $("ref_date").value || null,
    time_from: $("ref_from").value || null,
    time_to: $("ref_to").value || null,
    comment: $("ref_comment").value.trim() || null,
  });
  $("applyRefinement").onclick = async () => {
    try {
      const updated = await api(`/api/requests/${r.id}/refine`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(refinementBody()),
      });
      if (updated.unchanged) toast(updated.message);
      else { selectedId = updated.id; await loadRequests(); toast("Уточнение сохранено"); }
    } catch (e) { toast(String(e.message || e)); }
  };
  $("repeatSearch").onclick = async () => {
    try {
      const refined = await api(`/api/requests/${r.id}/refine`, {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(refinementBody()),
      });
      if (refined.unchanged) { toast(refined.message); return; }
      const updated = await api(`/api/requests/${r.id}/find-cameras`, { method: "POST" });
      selectedId = updated.id; await loadRequests();
      toast((updated.camera_match?.primary?.length || updated.camera_match?.alternatives?.length)
        ? "Камеры пересчитаны по уточнённым дате и адресу. Выберите камеру для поиска архива."
        : (updated.outcome?.message || "По условиям камеры не найдены"));
    } catch (e) { toast(String(e.message || e)); }
  };
  $("gotoMap").onclick = () => document.querySelector('[data-tab="map"]').click();
}

async function uploadPdfFile(file) {
  if (!file) return;
  if (file.type && file.type !== "application/pdf" && !/\.pdf$/i.test(file.name || "")) {
    toast("Нужен файл PDF"); return;
  }
  const fd = new FormData(); fd.append("file", file);
  try {
    const row = await api("/api/requests/upload", { method: "POST", body: fd });
    selectedId = row.id; toast("PDF загружен, идёт анализ…"); await loadRequests();
  } catch (e) { toast(String(e.message || e)); }
}
$("pdfInput").onchange = async (ev) => {
  const file = ev.target.files && ev.target.files[0];
  ev.target.value = "";
  await uploadPdfFile(file);
};
(function wirePdfDrop() {
  const drop = $("pdfDrop"), input = $("pdfInput");
  if (!drop || !input) return;
  drop.onclick = () => input.click();
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("dragover"); };
  drop.ondragleave = () => drop.classList.remove("dragover");
  drop.ondrop = async (e) => {
    e.preventDefault(); drop.classList.remove("dragover");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    await uploadPdfFile(file);
  };
})();
$("reqStatus").onchange = () => loadRequests();
let searchT; $("reqSearch").oninput = () => { clearTimeout(searchT); searchT = setTimeout(loadRequests, 280); };

function lockOblastView() {
  if (!map) return;
  // мягкий пол зума — область остаётся ориентиром, но карту не «запираем»
  map.setMinZoom(7);
  map.setMaxBounds(MAP_SOFT_BOUNDS);
  if (map.getZoom() < 7) map.setZoom(7);
}

async function ensureRegionMask() {
  if (regionReady || !map) return;
  try {
    const geo = await fetch("/fixtures/geo/kaliningrad.geojson").then(r => r.json());
    kgdRing = (geo.features[0].geometry.coordinates[0] || []).map(([lon, lat]) => [lat, lon]);
    if (!kgdRing || kgdRing.length < 3) return;
    if (!map.getPane("maskPane")) {
      map.createPane("maskPane");
      map.getPane("maskPane").style.zIndex = 350;
      map.getPane("maskPane").style.pointerEvents = "none";
    }
    // непрозрачная маска — Польша/Литва скрыты
    const world = [[85, -180], [85, 180], [-85, 180], [-85, -180]];
    L.polygon([world, kgdRing], {
      stroke: false,
      fillColor: "#eef1f6",
      fillOpacity: 0.97,
      interactive: false,
      pane: "maskPane",
    }).addTo(map);
    L.polygon(kgdRing, {
      color: "#7c3aed",
      weight: 1.5,
      fill: false,
      interactive: false,
      pane: "maskPane",
    }).addTo(map);
    regionReady = true;
  } catch (e) {
    console.warn("kaliningrad mask", e);
  }
}

function ensureMap() {
  if (mapReady) return;
  map = L.map("map", {
    zoomControl: true,
    attributionControl: false,
    zoomSnap: 0.25,
    zoomDelta: 0.5,
    minZoom: 7,
    maxZoom: 19,
    maxBounds: MAP_SOFT_BOUNDS,
    maxBoundsViscosity: 1.0,
    fadeAnimation: !reduceMotion(),
    markerZoomAnimation: !reduceMotion(),
    worldCopyJump: false,
  });
  // OSM + CSS invert — без ключа, улицы/дома видны
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    subdomains: "abc",
    maxZoom: 19,
    minZoom: 5,
    updateWhenZooming: false,
    keepBuffer: 2,
    errorTileUrl: "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7",
  }).addTo(map);
  map.fitBounds(KGD_BOUNDS, { padding: [8, 8], animate: false });
  lockOblastView();
  map.on("zoomend resize", () => {
    map.invalidateSize({ animate: false });
    lockOblastView();
  });
  markersLayer = L.layerGroup().addTo(map);
  fovLayer = L.layerGroup().addTo(map);
  shopsLayer = L.layerGroup();
  mapReady = true;
  ensureRegionMask();
  if ($("shopsToggle")?.checked) loadShopsLayer(true);
}
function fovPolygon(lat, lon, bearing, fov, rangeM) {
  const R = 6371000, half = fov / 2, pts = [[lat, lon]];
  for (let a = -half; a <= half; a += 5) {
    const br = (bearing + a) * Math.PI / 180;
    const lat2 = Math.asin(Math.sin(lat * Math.PI/180) * Math.cos(rangeM/R) + Math.cos(lat * Math.PI/180) * Math.sin(rangeM/R) * Math.cos(br));
    const lon2 = lon * Math.PI/180 + Math.atan2(Math.sin(br) * Math.sin(rangeM/R) * Math.cos(lat * Math.PI/180), Math.cos(rangeM/R) - Math.sin(lat * Math.PI/180) * Math.sin(lat2));
    pts.push([lat2 * 180/Math.PI, lon2 * 180/Math.PI]);
  }
  pts.push([lat, lon]); return pts;
}
let mapPayload = null;
let selectedCamId = null;
function mapFilterOn(key) {
  const el = document.querySelector(`#mapFilters input[data-filter="${key}"]`);
  return !el || el.checked;
}
function camFilterKey(c) {
  const k = c.match || "none";
  if (k === "primary") return "primary";
  if (k === "nearby" || k === "no_archive") return "nearby";
  return "none";
}
function camSortRank(c) {
  if (c.match === "primary") return 0;
  if (c.match === "nearby" || c.match === "no_archive") return 1;
  return 2;
}
function selectCamera(c) {
  selectedCamId = c.id;
  ensureMap();
  map.setView([c.lat, c.lon], Math.max(map.getZoom(), 15), { animate: false });
  paintMap(mapPayload, { fit: false });
  const marker = markersLayer.getLayers().find(layer => {
    const point = layer.getLatLng?.();
    return point && Math.abs(point.lat - Number(c.lat)) < 1e-7 && Math.abs(point.lng - Number(c.lon)) < 1e-7;
  });
  if (marker) marker.openTooltip();
  $("camInfo").innerHTML = `<b>${esc(c.name || c.id)}</b> · ${esc(c.id)}<br>${esc(c.address || "")}<br>Обзор: ${esc(c.bearing_deg)}° · FOV ${esc(c.fov_deg)}° · дальность ${esc(c.range_m)} м<br>${c.cover_reason ? "Охват: " + esc(c.cover_reason) + " · " : ""}Архив на дату: ${c.archive_ok === false ? "нет" : (c.archive_ok ? "да" : "—")}${c.distance_m != null ? "<br>До места: " + c.distance_m + " м" : ""}`;
  hideLivePanel();
}
function renderCameraList(cams) {
  const list = $("cameraList");
  list.replaceChildren();
  if (!cams.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "Камеры по фильтру не найдены.";
    list.append(empty);
    return;
  }
  cams.forEach(c => {
    const kind = camFilterKey(c);
    const row = document.createElement("button");
    row.type = "button";
    row.className = "camera-row" + (selectedCamId === c.id ? " selected" : "");
    const dot = document.createElement("i");
    dot.className = "camera-state-dot " + kind;
    const text = document.createElement("span");
    const title = document.createElement("strong");
    title.textContent = c.name || c.id;
    const detail = document.createElement("small");
    const archiveText = c.archive_ok ? "архив доступен" : "архив не подтверждён";
    detail.textContent = `${c.id} · ${kind === "primary" ? "подходит" : kind === "nearby" ? "рядом" : "прочая"} · ${archiveText}`;
    text.append(title, detail);
    const distance = document.createElement("span");
    distance.className = "camera-distance";
    distance.textContent = c.distance_m == null ? "" : `${Math.round(c.distance_m)} м`;
    row.append(dot, text, distance);
    row.addEventListener("click", () => selectCamera(c));
    list.append(row);
  });
}
function paintMap(payload, { fit = true } = {}) {
  ensureMap(); markersLayer.clearLayers(); fovLayer.clearLayers();
  const sel = selectedId ? requests.find(r => r.id === selectedId) : null;
  const query = ($("streetSearch").value || "").trim().toLocaleLowerCase("ru");
  const cams = [...(payload.cameras || [])].filter(c => {
    const matchesFilter = c.lat != null && mapFilterOn(camFilterKey(c));
    const haystack = `${c.name || ""} ${c.id || ""} ${c.address || ""}`.toLocaleLowerCase("ru");
    return matchesFilter && (!query || haystack.includes(query));
  });
  const sort = $("cameraSort").value;
  cams.sort((a, b) => {
    if (sort === "name") return String(a.name || a.id).localeCompare(String(b.name || b.id), "ru");
    if (sort === "distance") return (a.distance_m ?? Number.POSITIVE_INFINITY) - (b.distance_m ?? Number.POSITIVE_INFINITY);
    return camSortRank(a) - camSortRank(b) || (a.distance_m ?? Number.POSITIVE_INFINITY) - (b.distance_m ?? Number.POSITIVE_INFINITY);
  });
  renderCameraList(cams);
  const bounds = [];
  cams.forEach(c => {
    const kind = c.match || "none";
    const color = kind === "primary" ? "#2563eb" : (kind === "nearby" || kind === "no_archive" ? "#7c3aed" : "#64748b");
    const m = L.circleMarker([c.lat, c.lon], {
      radius: kind === "primary" ? 10 : (kind === "nearby" || kind === "no_archive" ? 8 : 7),
      color: "#fff",
      fillColor: color,
      fillOpacity: 1,
      weight: 2,
    }).addTo(markersLayer);
    m.bindTooltip((c.name || c.id) + " · " + (kind === "primary" ? "подходит" : kind === "nearby" || kind === "no_archive" ? "рядом" : "прочая"));
    m.on("click", () => selectCamera(c));
    L.polygon(fovPolygon(c.lat, c.lon, c.bearing_deg || 0, c.fov_deg || 70, c.range_m || 80), {
      color,
      weight: kind === "primary" ? 2 : 1,
      fillColor: color,
      fillOpacity: kind === "primary" ? 0.22 : (kind === "nearby" ? 0.12 : 0.05),
    }).addTo(fovLayer);
    bounds.push([c.lat, c.lon]);
  });
  if (payload.lat && payload.lon) {
    L.circleMarker([payload.lat, payload.lon], {
      radius: 8, color: "#fff", fillColor: "#7c3aed", fillOpacity: 1, weight: 2,
    }).addTo(markersLayer).bindTooltip("Место из запроса");
    bounds.push([payload.lat, payload.lon]);
  }
  if (fit) {
    if (sel && bounds.length) map.fitBounds(bounds, { padding: [48, 48], maxZoom: 16, animate: false });
    else map.fitBounds(KGD_BOUNDS, { padding: [8, 8], animate: false });
  }
  lockOblastView();
}
async function refreshMap() {
  const sel = selectedId ? requests.find(r => r.id === selectedId) : null;
  let payload = (sel && sel.camera_match) ? sel.camera_match : await api("/api/cameras");
  if (!(payload.cameras || []).length) payload = await api("/api/cameras");
  mapPayload = payload;
  paintMap(payload, { fit: true });
}
$("saveCamera").onclick = async () => {
  try {
    const body = {
      id: $("newCamId").value.trim(), name: $("newCamName").value.trim(),
      address: $("newCamAddress").value.trim(), lat: Number($("newCamLat").value),
      lon: Number($("newCamLon").value), owner: $("newCamOwner").value.trim() || "Не указан",
      bearing_deg: Number($("newCamBearing").value), fov_deg: Number($("newCamFov").value),
      range_m: Number($("newCamRange").value),
      source: $("newCamSource").value.trim() || "manual",
    };
    await api("/api/cameras", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    ["newCamId", "newCamName", "newCamAddress", "newCamLat", "newCamLon", "newCamBearing", "newCamFov", "newCamRange"].forEach(id => $(id).value = "");
    toast("Камера добавлена в локальный реестр");
    await refreshMap();
  } catch (e) { toast(String(e.message || e)); }
};
document.querySelectorAll("#mapFilters input:not([data-shops])").forEach(inp => {
  inp.onchange = () => { if (mapPayload) paintMap(mapPayload, { fit: false }); };
});
$("cameraSort").addEventListener("change", () => { if (mapPayload) paintMap(mapPayload, { fit: false }); });

function hideStreetSuggest() {
  const box = $("streetSuggest");
  if (!box) return;
  box.classList.remove("open");
  box.hidden = true;
  box.replaceChildren();
  streetSuggestItems = [];
}
function showSuggestPanel() {
  const box = $("streetSuggest");
  if (!box) return;
  box.hidden = false;
  box.classList.add("open");
}
function renderStreetSuggest(items) {
  const box = $("streetSuggest");
  if (!box) return;
  streetSuggestItems = items || [];
  box.replaceChildren();
  if (!streetSuggestItems.length) {
    const empty = document.createElement("div");
    empty.className = "suggest-empty";
    empty.textContent = "Ничего не найдено в области — уточните название";
    box.append(empty);
    showSuggestPanel();
    return;
  }
  streetSuggestItems.forEach((it, i) => {
  const btn = document.createElement("button");
  btn.type = "button";
    btn.setAttribute("role", "option");
    // бэкенд уже даёт «Ул. Фрунзе, 4, Калининград»
    const short = it.label || (it.full_label || "").split(",").slice(0, 3).join(",").trim();
    btn.textContent = short;
    btn.title = it.full_label || short;
    btn.addEventListener("click", (ev) => { ev.preventDefault(); ev.stopPropagation(); pickStreet(it); });
    if (i === 0) btn.classList.add("active");
    box.append(btn);
  });
  showSuggestPanel();
}
function pickStreet(it) {
  hideStreetSuggest();
  const short = it.label || (it.full_label || "").split(",").slice(0, 2).join(",").trim();
  if ($("streetSearch")) $("streetSearch").value = short;
  if (mapPayload) paintMap(mapPayload, { fit: false });
  ensureMap();
  const z = Math.max(map.getZoom(), it.kind === "house" || it.house_number ? 18 : 15);
  map.flyTo([it.lat, it.lon], z, { animate: !reduceMotion(), duration: 0.6 });
  if (streetPin) { map.removeLayer(streetPin); streetPin = null; }
  streetPin = L.circleMarker([it.lat, it.lon], {
    radius: 9, color: "#e8eaee", fillColor: "#c8ccd4", fillOpacity: 1, weight: 2,
  }).addTo(map).bindTooltip(short).openTooltip();
  $("camInfo").textContent = (it.house_number ? "Адрес: " : "Улица: ") + short;
}
async function queryStreets(q) {
  const data = await api(`/api/geo/search?q=${encodeURIComponent(q)}`);
  return data.results || [];
}
function scheduleStreetSuggest(q) {
  clearTimeout(streetSuggestTimer);
  if (q.length < 2) { hideStreetSuggest(); return; }
  const box = $("streetSuggest");
  if (box) {
    box.replaceChildren();
    const wait = document.createElement("div");
    wait.className = "suggest-wait";
    wait.textContent = "Ищем по области…";
    box.append(wait);
    showSuggestPanel();
  }
  streetSuggestTimer = setTimeout(async () => {
    try {
      renderStreetSuggest(await queryStreets(q));
    } catch (e) {
      const b = $("streetSuggest");
      if (b) {
        b.replaceChildren();
        const err = document.createElement("div");
        err.className = "suggest-empty";
        err.textContent = "Ошибка поиска — попробуйте ещё раз";
        b.append(err);
        showSuggestPanel();
      }
    }
  }, 220);
}
$("streetSearch").addEventListener("input", () => {
  const q = ($("streetSearch").value || "").trim();
  scheduleStreetSuggest(q);
  if (mapPayload) paintMap(mapPayload, { fit: false });
});
$("streetSearch").addEventListener("keydown", (e) => {
  if (e.key === "Escape") { hideStreetSuggest(); return; }
  if (e.key === "Enter" && streetSuggestItems[0]) {
    e.preventDefault();
    pickStreet(streetSuggestItems[0]);
  }
});
document.addEventListener("click", (e) => {
  if (!e.target.closest?.(".map-street-search")) hideStreetSuggest();
});

async function loadShopsLayer(on) {
  ensureMap();
  if (!on) {
    map.removeLayer(shopsLayer);
    shopsLayer.clearLayers();
    return;
  }
  if (!map.hasLayer(shopsLayer)) shopsLayer.addTo(map);
  if (shopsLoaded || shopsLoading) return;
  shopsLoading = true;
  try {
    const data = await api("/api/geo/shops");
    shopsLayer.clearLayers();
    (data.shops || []).forEach(s => {
      L.circleMarker([s.lat, s.lon], {
        radius: 4, color: "#d0d4da", fillColor: "#8b919a",
        fillOpacity: 0.95, weight: 1, opacity: 0.9,
      }).addTo(shopsLayer).bindTooltip(s.name + (s.shop ? ` · ${s.shop}` : ""));
    });
    shopsLoaded = true;
  } catch (e) {
    toast("Не удалось загрузить магазины");
    $("shopsToggle").checked = false;
    map.removeLayer(shopsLayer);
  } finally {
    shopsLoading = false;
  }
}
$("shopsToggle").addEventListener("change", () => {
  loadShopsLayer($("shopsToggle").checked);
});

$("fitMap").onclick = async () => {
  document.querySelectorAll("#mapFilters input:not([data-shops])").forEach(inp => { inp.checked = true; });
  ensureMap();
  await ensureRegionMask();
  if (mapPayload) paintMap(mapPayload, { fit: true });
  else {
    map.fitBounds(KGD_BOUNDS, { padding: [8, 8], animate: false });
    lockOblastView();
    await refreshMap();
  }
};

function setLiveStatus(kind, text) {
  const el = $("liveStatus");
  el.className = "nvr-status" + (kind ? " " + kind : "");
  el.innerHTML = `<i></i><span>${esc(text)}</span>`;
  const badge = $("liveBadge");
  badge.className = "nvr-badge" + (kind === "online" ? " live" : kind === "wait" ? " wait" : "");
  badge.textContent = kind === "online" ? "LIVE" : kind === "wait" ? "CFG" : "OFFLINE";
}
function tickLiveClock() {
  const d = new Date();
  $("liveOsdClock").textContent = d.toLocaleString("ru-RU", { hour12: false });
}
function buildRtspUrl(c) {
  const host = ($("liveHost").value || "").trim();
  const port = ($("livePort").value || "554").trim();
  const path = ($("livePath").value || "/").trim() || "/";
  const user = ($("liveUser").value || "").trim();
  const pass = $("livePass").value || "";
  const p = path.startsWith("/") ? path : "/" + path;
  if (!host) return "rtsp://<host>:" + port + p;
  const auth = user ? `${encodeURIComponent(user)}:${encodeURIComponent(pass)}@` : "";
  return `rtsp://${auth}${host}:${port}${p}`;
}
function buildHttpUrl() {
  const direct = ($("liveHttp").value || "").trim();
  if (direct) return direct;
  const host = ($("liveHost").value || "").trim();
  const port = ($("livePort").value || "80").trim();
  const path = ($("livePath").value || "/").trim() || "/";
  if (!host) return "";
  const p = path.startsWith("/") ? path : "/" + path;
  return `http://${host}:${port}${p}`;
}
function updateUrlPreview() {
  const mode = $("liveMode").value;
  if (mode === "rtsp") $("liveUrlPreview").textContent = buildRtspUrl();
  else if (mode === "http") $("liveUrlPreview").textContent = buildHttpUrl() || "http://…";
  else $("liveUrlPreview").textContent = "device://local";
}
function hideLivePanel() {
  stopLive();
  $("livePanel").style.display = "none";
  liveCam = null;
  if (liveClockTimer) { clearInterval(liveClockTimer); liveClockTimer = null; }
}
function stopLive() {
  if (liveStream) {
    liveStream.getTracks().forEach(t => t.stop());
    liveStream = null;
  }
  const v = $("liveVideo");
  v.srcObject = null;
  v.removeAttribute("src");
  v.style.display = "none";
  const img = $("liveImg");
  img.removeAttribute("src");
  img.style.display = "none";
  $("livePlaceholder").style.display = "";
  setLiveStatus("", "Нет сигнала");
}
async function refreshDevices() {
  const sel = $("liveDevice");
  sel.replaceChildren();
  try {
    const tmp = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    tmp.getTracks().forEach(t => t.stop());
  } catch (_) { /* list anyway */ }
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cams = devices.filter(d => d.kind === "videoinput");
  if (!cams.length) {
    const o = document.createElement("option");
    o.value = ""; o.textContent = "Нет видеоустройств";
    sel.append(o);
    refreshSelect(sel);
    return;
  }
  cams.forEach((d, i) => {
    const o = document.createElement("option");
    o.value = d.deviceId;
    o.textContent = d.label || ("Камера " + (i + 1));
    sel.append(o);
  });
  const prefer = (liveCam && liveCam.connect && liveCam.connect.device_id) || "";
  if (prefer && [...sel.options].some(o => o.value === prefer)) sel.value = prefer;
  refreshSelect(sel);
}
function syncLiveModeUi() {
  const mode = $("liveMode").value;
  $("liveDeviceWrap").style.display = mode === "device" ? "" : "none";
  $("liveNetWrap").style.display = mode === "device" ? "none" : "";
  $("liveHttpWrap").style.display = mode === "http" ? "" : "none";
  if (mode === "rtsp" && !$("livePort").value) $("livePort").value = "554";
  if (mode === "http" && (!$("livePort").value || $("livePort").value === "554")) $("livePort").value = "8080";
  updateUrlPreview();
}
async function showLivePanel(c) {
  liveCam = c;
  $("livePanel").style.display = "";
  $("liveCh").textContent = "CH-" + String(c.channel || 1).padStart(2, "0");
  $("liveAddr").textContent = c.address || c.name || c.id;
  $("liveOsdId").textContent = c.id || "CAM";
  const conn = c.connect || {};
  let mode = conn.mode || "device";
  if (mode === "ip") mode = "http";
  $("liveMode").value = mode;
  refreshSelect($("liveMode"));
  $("liveHost").value = conn.host || "";
  $("livePort").value = conn.port || (mode === "rtsp" ? "554" : "8080");
  $("livePath").value = conn.path || "";
  $("liveUser").value = conn.user || "";
  $("livePass").value = conn.password || "";
  $("liveHttp").value = conn.http_url || conn.ip_url || "";
  syncLiveModeUi();
  setLiveStatus("", "Нет сигнала");
  tickLiveClock();
  if (liveClockTimer) clearInterval(liveClockTimer);
  liveClockTimer = setInterval(tickLiveClock, 1000);
  await refreshDevices();
}
$("liveMode").onchange = syncLiveModeUi;
["liveHost", "livePort", "livePath", "liveUser", "livePass", "liveHttp"].forEach(id => {
  $(id).addEventListener("input", updateUrlPreview);
});
$("liveStop").onclick = () => stopLive();
$("liveConnect").onclick = async () => {
  if (!liveCam) return;
  const mode = $("liveMode").value;
  const payload = {
    mode,
    device_id: $("liveDevice").value || "",
    host: $("liveHost").value.trim(),
    port: $("livePort").value.trim(),
    path: $("livePath").value.trim(),
    user: $("liveUser").value.trim(),
    password: $("livePass").value,
    http_url: $("liveHttp").value.trim(),
  };
  try {
    const updated = await api("/api/cameras/" + encodeURIComponent(liveCam.id) + "/connect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    liveCam = updated;
  } catch (e) { toast(String(e.message || e)); return; }

  stopLive();
  try {
    if (mode === "device") {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: payload.device_id ? { deviceId: { exact: payload.device_id } } : true,
        audio: false,
      });
      liveStream = stream;
      $("livePlaceholder").style.display = "none";
      const v = $("liveVideo");
      v.style.display = "block";
      v.srcObject = stream;
      await v.play().catch(() => {});
      setLiveStatus("online", "Онлайн · устройство");
      toast("Канал подключён (локальное устройство)");
    } else if (mode === "http") {
      const url = buildHttpUrl();
      if (!url) { toast("Укажите хост или полный HTTP URL"); setLiveStatus("", "Нет сигнала"); return; }
      $("livePlaceholder").style.display = "none";
      if (/\.m3u8(\?|$)/i.test(url) || /\.(mp4|webm)(\?|$)/i.test(url)) {
        const v = $("liveVideo");
        v.style.display = "block";
        v.src = url;
        await v.play().catch(() => {});
      } else {
        const img = $("liveImg");
        img.style.display = "block";
        img.src = url + (url.includes("?") ? "&" : "?") + "t=" + Date.now();
      }
      setLiveStatus("online", "Онлайн · HTTP");
      toast("Канал подключён (HTTP)");
    } else {
      // RTSP: config saved for gateway; show standby state
      $("livePlaceholder").style.display = "";
      $("livePlaceholder").textContent = "RTSP сохранён: " + buildRtspUrl() + " · нужен шлюз MediaMTX/go2rtc для просмотра в браузере";
      setLiveStatus("wait", "Конфиг RTSP · ждёт шлюз");
      toast("Параметры RTSP сохранены");
    }
  } catch (e) {
    $("livePlaceholder").style.display = "";
    setLiveStatus("", "Ошибка");
    toast("Не удалось подключить: " + (e.message || e));
  }
};

async function loadVideos(preferReqId) {
  const filter = $("videoReqFilter");
  const wantId = preferReqId || filter.value || "";
  // для конкретного запроса — его список (сразу после выбора камеры)
  let videos;
  if (wantId) {
    const one = await api("/api/videos?request_id=" + encodeURIComponent(wantId));
    videos = (one.videos || []).map(v => ({ ...v, request_id: v.request_id || wantId }));
  } else {
    videos = (await api("/api/videos")).videos || [];
  }
  const reqIds = [...new Set([
    ...requests.filter(r => (r.videos || []).length).map(r => r.id),
    ...videos.map(v => v.request_id).filter(Boolean),
    ...(wantId ? [wantId] : []),
  ])];
  filter.innerHTML = `<option value="">Все обращения с видео</option>` + reqIds.map(id => {
    const req = requests.find(r => r.id === id);
    const label = req ? (req.organization || id.slice(0, 8) + "…") : (id.slice(0, 8) + "…");
    return `<option value="${esc(id)}">${esc(label)}</option>`;
  }).join("");
  if (wantId) filter.value = wantId;
  refreshSelect(filter);
  let shown = filter.value
    ? videos.filter(v => (v.request_id || wantId) === filter.value)
    : videos;
  // страховка: уникальные media id (если API вернул копии)
  const seen = new Set();
  shown = shown.filter(v => {
    const k = v.id || v.media_url;
    if (!k || seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  const box = $("videoList"); box.replaceChildren();
  const currentRequest = requests.find(r => r.id === wantId);
  const savedZipUrl = currentRequest?.export_package?.zip_url
    || (currentRequest?.status === "completed" ? `/api/requests/${wantId}/export.zip` : null);
  const savedZip = $("downloadVideoZip");
  if (savedZip) {
    savedZip.hidden = !savedZipUrl;
    if (savedZipUrl) {
      savedZip.href = savedZipUrl;
      bindZipDownloadModal(savedZip);
    }
  }
  if (!shown.length) { box.innerHTML = `<div class="empty">Нет привязанных записей. Выберите камеру в карточке запроса.</div>`; return; }
  const evRank = e => e === "dtp" ? 0 : (e === "road_crack" || e === "road_damage" ? 1 : e === "fire" || e === "smoke" ? 2 : e === "fight" ? 3 : 4);
  shown.forEach((v) => {
    const job = analyzeJobs.get(v.id);
    if (job) {
      v.analysis_status = job.status === "ready" ? (v.analysis_status || "matched") : (job.status === "error" ? "error" : "analyzing");
      v.analysis_progress = job.progress ?? v.analysis_progress;
    }
  });
  shown.sort((a, b) => {
    const ar = (a.analysis_status === "analyzing" || analyzeJobs.get(a.id)?.status === "running") ? 0 : 1;
    const br = (b.analysis_status === "analyzing" || analyzeJobs.get(b.id)?.status === "running") ? 0 : 1;
    if (ar !== br) return ar - br;
    return evRank(a.event) - evRank(b.event);
  });
  shown.forEach(v => {
    const el = document.createElement("article");
    const analyzing = v.analysis_status === "analyzing" || analyzeJobs.get(v.id)?.status === "running";
    el.className = "row" + (selectedVideo && selectedVideo.id === v.id ? " selected" : "") + (analyzing ? " analyzing" : "");
    el.dataset.requestId = v.request_id || "";
    el.dataset.videoId = v.id || "";
    const from = shortHm(v.clip_from || v.time_from);
    const to = shortHm(v.clip_to || v.time_to);
    const when = [v.date, from && to ? `${from}–${to}` : (from || to)].filter(Boolean).join(" · ");
    const badge = videoEventBadge(v);
    const badgeCls = analyzing ? "badge wait" : (v.event === "dtp" ? "badge dtp" : "badge");
    const title = v.uploaded ? (v.label || "Загруженный ролик") : (v.camera_id || v.camera_name || "Камера");
    el.innerHTML = `<div>
      <h3 title="${esc(v.camera_name || title)}">${esc(title)}</h3>
      <div class="meta" title="${esc(when)}">${esc(when)}${analyzing ? " · анализ ИИ" : ""}</div>
    </div>${badge ? `<span class="${badgeCls}" data-progress-badge>${esc(badge)}</span>` : ""}`;
    el.onclick = () => showVideo(v); box.append(el);
  });
}
function refreshAnalyzeBadges() {
  document.querySelectorAll("#videoList .row[data-video-id]").forEach((el) => {
    const id = el.dataset.videoId;
    const job = analyzeJobs.get(id);
    if (!job) return;
    const badge = el.querySelector("[data-progress-badge]");
    if (badge && job.status === "running") {
      badge.textContent = `ИИ ${Math.round(job.progress || 0)}%`;
      badge.className = "badge wait";
      el.classList.add("analyzing");
    }
  });
  if (selectedVideo && analyzeJobs.get(selectedVideo.id)?.status === "running") {
    const p = Math.round(analyzeJobs.get(selectedVideo.id).progress || 0);
    setDetectHud(`<span class="pill wait">анализ ИИ</span> <b>${p}%</b> · ролик обрабатывается в фоне`);
  }
}
$("videoReqFilter").onchange = () => loadVideos();
$("videoUploadInput")?.addEventListener("change", async (ev) => {
  const input = ev.target;
  const file = input.files && input.files[0];
  input.value = "";
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    toast("Загружаю ролик…");
    const out = await api("/api/videos/upload", { method: "POST", body: fd });
    const v = out.video;
    if (!v) throw new Error("сервер не вернул видео");
    v.analysis_status = "analyzing";
    v.analysis_progress = 0;
    $("videoReqFilter").value = "";
    refreshSelect($("videoReqFilter"));
    await loadVideos();
    startBackgroundAnalyze(v);
    await showVideo(v);
    toast("Ролик в очереди — анализ ИИ в фоне");
  } catch (e) {
    toast(String(e.message || e));
  }
});
function startBackgroundAnalyze(v) {
  if (!v?.id) return;
  const mediaUrl = annotateUrl(v);
  const prev = analyzeJobs.get(v.id);
  if (prev?.status === "running") return;
  analyzeJobs.set(v.id, { mediaUrl, progress: 0, status: "running", timer: null });
  const fd = new FormData();
  fd.append("media_url", mediaUrl);
  fd.append("threshold", "0.08");
  fd.append("event", (v.uploaded || v.auto_detect || !v.event) ? "all" : String(v.event));
  fetch("/api/detect/annotate", { method: "POST", body: fd }).catch(() => {});
  const timer = setInterval(async () => {
    try {
      const q = await fetch("/api/detect/annotate/status?media_url=" + encodeURIComponent(mediaUrl)).then((r) => r.json());
      const job = analyzeJobs.get(v.id) || {};
      job.progress = q.progress ?? job.progress ?? 0;
      job.status = q.status || job.status;
      analyzeJobs.set(v.id, job);
      refreshAnalyzeBadges();
      if (q.status === "ready" && q.timeline_url) {
        clearInterval(timer);
        job.status = "ready";
        job.progress = 100;
        job.timer = null;
        analyzeJobs.set(v.id, job);
        v.analysis_status = "matched";
        v.analysis_progress = 100;
        if (detectVideoId === v.id || selectedVideo?.id === v.id) {
          await attachTimeline(v, q.timeline_url);
        }
        await loadVideos(selectedVideo?.request_id || "");
        toast("Анализ ИИ готов");
      } else if (q.status === "error") {
        clearInterval(timer);
        job.status = "error";
        job.timer = null;
        analyzeJobs.set(v.id, job);
        v.analysis_status = "error";
        if (selectedVideo?.id === v.id) {
          setDetectHud(`<span class="pill">ошибка разметки</span> ${esc(q.error || "")}`);
        }
        refreshAnalyzeBadges();
      }
    } catch (_) { /* poll */ }
  }, 1000);
  analyzeJobs.get(v.id).timer = timer;
}

let detectVideoId = null, timelineData = null, annotatePoll = null, mediaMode = "photo";
let liveDetectTimer = null, overlayRaf = null;
function stopDetectLoop() {
  if (annotatePoll) { clearInterval(annotatePoll); annotatePoll = null; }
  if (liveDetectTimer) { clearInterval(liveDetectTimer); liveDetectTimer = null; }
  if (overlayRaf) { cancelAnimationFrame(overlayRaf); overlayRaf = null; }
  detectVideoId = null; timelineData = null; mediaMode = "photo";
  const c = $("archOverlay");
  if (c) { const ctx = c.getContext("2d"); ctx && ctx.clearRect(0, 0, c.width, c.height); c.style.display = "none"; }
  const tabs = $("mediaTabs"); if (tabs) tabs.hidden = true;
  const track = $("detectTrack");
  if (track) { track.hidden = true; const bar = $("detectTrackBar"); if (bar) bar.innerHTML = ""; }
}
function setDetectHud(html) { const el = $("detectHud"); if (el) el.innerHTML = html; }
function fmtSec(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  const m = Math.floor(s / 60);
  return `${m}:${String(s % 60).padStart(2, "0")}`;
}
function detectionHits() {
  const rows = timelineData?.seconds || [];
  const hits = [];
  for (const row of rows) {
    const dets = row.detections || [];
    if (!dets.length) continue;
    const top = dets.reduce((a, b) => ((a.confidence || 0) >= (b.confidence || 0) ? a : b));
    hits.push({
      t: Number(row.t) || 0,
      class: top.class || "",
      label: top.label_ru || top.class || "объект",
      confidence: top.confidence || 0,
      count: dets.length,
    });
  }
  return hits;
}
function seekToDetect(t) {
  const video = $("archVideo");
  if (!video) return;
  try {
    video.currentTime = Math.max(0, Number(t) || 0);
    if (mediaMode !== "video") setMediaMode("video");
    video.play?.().catch(() => {});
  } catch (_) { /* seek */ }
  refreshDetectHud();
  renderDetectTrack();
}
function renderDetectTrack() {
  const track = $("detectTrack"), bar = $("detectTrackBar"), video = $("archVideo");
  if (!track || !bar) return;
  const hits = detectionHits();
  const dur = Math.max(
    Number(video?.duration) || 0,
    hits.length ? Math.max(...hits.map(h => h.t)) + 1 : 0,
    Number(timelineData?.duration) || 0,
  );
  if (mediaMode !== "video" || !hits.length || dur <= 0) {
    track.hidden = true;
    bar.innerHTML = "";
    return;
  }
  track.hidden = false;
  const now = Math.floor(video?.currentTime || 0);
  const peak = timelineData?.best_t != null ? Number(timelineData.best_t) : null;
  bar.querySelectorAll(".detect-mark").forEach((el) => el.remove());
  hits.forEach(h => {
    const btn = document.createElement("button");
    btn.type = "button";
    const nearNow = Math.abs(h.t - now) <= 1;
    const nearPeak = peak != null && Math.abs(h.t - peak) <= 1;
    btn.className = "detect-mark" + (nearNow || nearPeak ? " is-active" : "");
    btn.style.left = `${(h.t / dur) * 100}%`;
    btn.title = `${h.label} ${Math.round(h.confidence * 100)}% · ${fmtSec(h.t)}`;
    btn.setAttribute("aria-label", btn.title);
    btn.onclick = () => seekToDetect(h.t);
    bar.appendChild(btn);
  });
}
function refreshDetectHud() {
  if (mediaMode !== "video") return;
  const video = $("archVideo");
  const hits = detectionHits();
  if (!hits.length) {
    setDetectHud(`<span class="pill ok">архив</span> запись без меток ИИ`);
    renderDetectTrack();
    return;
  }
  const now = Math.floor(video?.currentTime || 0);
  const dur = Math.max(Number(video?.duration) || 0, hits[hits.length - 1].t);
  const here = detectionsAtTime(now);
  const top = here[0] || hits.find(h => Math.abs(h.t - now) <= 1) || hits[0];
  const t0 = hits[0].t, t1 = hits[hits.length - 1].t;
  const label = (here[0] && (here[0].label_ru || here[0].class)) || top.label || top.label_ru || top.class || "объект";
  const confVal = here[0]?.confidence ?? top.confidence;
  const conf = confVal != null ? ` ${Math.round(confVal * 100)}%` : "";
  const nowTxt = here.length
    ? `<span class="pill warn">${esc(String(label))}${conf}</span> <b>сейчас ${fmtSec(now)}</b>`
    : `<span class="pill">нет объекта в кадре</span> <b>${fmtSec(now)}</b>`;
  const jumpBest = timelineData?.best_t != null
    ? `<button type="button" class="jump" data-seek="${Number(timelineData.best_t)}">Кадр вещественного обнаружения проблемы · ${fmtSec(timelineData.best_t)}</button>`
    : `<button type="button" class="jump" data-seek="${t0}">Кадр вещественного обнаружения проблемы · ${fmtSec(t0)}</button>`;
  setDetectHud(
    `${nowTxt} · длина ${fmtSec(dur)} · метки ИИ: <b>${hits.length}</b> · интервал ${fmtSec(t0)}–${fmtSec(t1)} · ${jumpBest}`
  );
  const hud = $("detectHud");
  hud?.querySelectorAll("[data-seek]").forEach(btn => {
    btn.onclick = () => seekToDetect(btn.getAttribute("data-seek"));
  });
  renderDetectTrack();
}
function fitOverlayToVideo() {
  const video = $("archVideo"), overlay = $("archOverlay"), stage = $("playerStage");
  if (!video || !overlay || video.style.display === "none") return;
  const rect = video.getBoundingClientRect();
  const stageRect = stage.getBoundingClientRect();
  overlay.width = video.clientWidth || Math.round(rect.width);
  overlay.height = video.clientHeight || Math.round(rect.height);
  overlay.style.display = "block";
  overlay.style.left = (rect.left - stageRect.left) + "px";
  overlay.style.top = (rect.top - stageRect.top) + "px";
  overlay.style.width = overlay.width + "px";
  overlay.style.height = overlay.height + "px";
}
function detectionsAtTime(tSec) {
  const rows = timelineData?.seconds || [];
  if (!rows.length) return [];
  const t = Math.max(0, Math.floor(tSec));
  let row = rows.find(r => r.t === t);
  if (!row) {
    // только соседняя секунда — иначе бокс «прилипает» к старому месту при панораме
    for (let i = rows.length - 1; i >= 0; i--) {
      if (rows[i].t <= t && t - rows[i].t <= 1) { row = rows[i]; break; }
    }
  }
  return row?.detections || [];
}
let _hudSec = -1;
function drawLiveOverlay() {
  const video = $("archVideo"), overlay = $("archOverlay");
  if (!video || !overlay || mediaMode !== "video" || video.style.display === "none") return;
  fitOverlayToVideo();
  const ctx = overlay.getContext("2d");
  if (!ctx) return;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const tw = timelineData?.width || video.videoWidth || overlay.width;
  const th = timelineData?.height || video.videoHeight || overlay.height;
  const sx = overlay.width / Math.max(tw, 1);
  const sy = overlay.height / Math.max(th, 1);
  const dets = detectionsAtTime(video.currentTime || 0);
  dets.forEach(d => {
    const b = d.bbox || [];
    if (b.length < 4) return;
    const [x1, y1, x2, y2] = b;
    // fight-модель иногда даёт рамку на весь кадр — не рисуем
    if (d.class === "fight" && tw > 0 && th > 0 && ((x2 - x1) * (y2 - y1)) / (tw * th) >= 0.45) return;
    ctx.strokeStyle = "#DA683B";
    ctx.lineWidth = 2;
    ctx.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy);
    const label = `${d.label_ru || d.class} ${Math.round((d.confidence || 0) * 100)}%`;
    ctx.fillStyle = "rgba(218,104,59,.92)";
    ctx.fillRect(x1 * sx, Math.max(0, y1 * sy - 18), Math.min(160, overlay.width), 18);
    ctx.fillStyle = "#fff";
    ctx.font = "12px IBM Plex Sans, sans-serif";
    ctx.fillText(label, x1 * sx + 4, Math.max(12, y1 * sy - 5));
  });
  const sec = Math.floor(video.currentTime || 0);
  if (sec !== _hudSec) { _hudSec = sec; refreshDetectHud(); }
}
function startOverlayLoop() {
  if (overlayRaf) cancelAnimationFrame(overlayRaf);
  const tick = () => {
    drawLiveOverlay();
    overlayRaf = requestAnimationFrame(tick);
  };
  overlayRaf = requestAnimationFrame(tick);
}
function setMediaMode(mode) {
  mediaMode = mode;
  const video = $("archVideo"), snap = $("archSnap"), overlay = $("archOverlay");
  document.querySelectorAll("#mediaTabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.media === mode);
  });
  if (mode === "photo") {
    video.pause();
    video.style.display = "none";
    snap.style.display = "block";
    if (overlay) { overlay.style.display = "none"; overlay.getContext("2d")?.clearRect(0, 0, overlay.width, overlay.height); }
    renderDetectTrack();
    const hits = detectionHits();
    const bc = timelineData?.best_confidence;
    const kind = hits.some(h => h.class === "road_crack" || h.class === "road_damage")
      ? "трещина" : (hits.some(h => h.class === "fire" || h.class === "smoke") ? "дым/пожар" : (hits.some(h => h.class === "fight") ? "драка" : (hits[0]?.label_ru || hits[0]?.label || "событие")));
    const span = hits.length ? ` · метки ${fmtSec(hits[0].t)}–${fmtSec(hits[hits.length - 1].t)}` : "";
    setDetectHud(
      (bc || 0) > 0 || hits.length
        ? `<span class="pill">кадр ситуации</span> <b>${esc(kind)}${(bc || 0) > 0 ? ` ${Math.round((bc || 0) * 100)}%` : ""}</b>${span} · <button type="button" class="jump" data-seek="${hits[0]?.t ?? timelineData?.best_t ?? 0}">смотреть на видео</button>`
        : `<span class="pill ok">фото ситуации</span>`
    );
    $("detectHud")?.querySelectorAll("[data-seek]").forEach(btn => {
      btn.onclick = () => seekToDetect(btn.getAttribute("data-seek"));
    });
  } else {
    snap.style.display = "none";
    video.style.display = "block";
    fitOverlayToVideo();
    startOverlayLoop();
    const hasLive = Array.isArray(timelineData?.seconds) && timelineData.seconds.some(s => (s.detections || []).length);
    if (hasLive && timelineData?.best_t != null && timelineData.best_t >= 0) {
      try {
        const t = Math.max(0, Number(timelineData.best_t) - 1);
        if (Number.isFinite(t) && Math.abs((video.currentTime || 0) - t) > 2) video.currentTime = t;
      } catch (_) { /* seek after metadata */ }
    }
    if (hasLive) refreshDetectHud();
    else {
      renderDetectTrack();
      setDetectHud(`<span class="pill ok">архив</span> запись · ждём разметку ИИ`);
    }
  }
}
document.querySelectorAll("#mediaTabs button").forEach(btn => {
  btn.onclick = () => setMediaMode(btn.dataset.media);
});
async function attachTimeline(v, timelineUrl) {
  const tl = await fetch(timelineUrl).then(r => {
    if (!r.ok) throw new Error("таймлайн не загрузился");
    return r.json();
  });
  if (detectVideoId !== v.id) return;
  timelineData = tl;
  // после авторазметки загрузки — выставить найденный класс для бейджа
  if ((v.uploaded || v.auto_detect) && !v.event) {
    const hits = [];
    for (const row of tl.seconds || []) {
      for (const d of row.detections || []) {
        if (d?.class) hits.push(d);
      }
    }
    if (hits.length) {
      hits.sort((a, b) => (b.confidence || 0) - (a.confidence || 0));
      v.event = hits[0].class;
      if (selectedVideo && selectedVideo.id === v.id) selectedVideo.event = v.event;
    }
  }
  const tabs = $("mediaTabs");
  if (tabs) tabs.hidden = false;
  const snap = $("archSnap");
  const snapUrl = tl.snapshot_url || "";
  if (snap && snapUrl) {
    snap.style.display = "block";
    snap.alt = "Кадр ситуации";
    snap.onerror = () => {
      if (detectVideoId === v.id) {
        setDetectHud(`<span class="pill">нет кадра</span> snapshot не загрузился`);
      }
    };
    snap.onload = () => {
      if (detectVideoId === v.id) setMediaMode("photo");
    };
    snap.src = snapUrl + (snapUrl.includes("?") ? "&" : "?") + "t=" + Date.now();
  } else if (snap) {
    snap.removeAttribute("src");
    snap.style.display = "none";
  }
  setMediaMode(snapUrl ? "photo" : "video");
  renderDetectTrack();
  if (!snapUrl) {
    const hasLive = Array.isArray(tl.seconds) && tl.seconds.some(s => (s.detections || []).length);
    if (hasLive) refreshDetectHud();
    else setDetectHud(`<span class="pill">разметка</span> детекций нет`);
  }
}
function mediaStem(url) {
  return (url || "").split("/").pop().replace(/\.(mp4|jpe?g|png|webp)$/i, "");
}
function annotateUrl(v) {
  const u = v.source_media_url || v.media_url || "";
  // свой загруженный ролик — без подмены на демо
  if (v.uploaded || v.camera_id === "UPLOAD") return u;
  // демо-слоты LEN/MIR = копия dtp_video_2 — иначе короткие клипы/плейсхолдеры дают чёрный экран и «детекций нет»
  if (/dtp_video_2\.mp4/i.test(u)) return "/fixtures/videos/dtp_video_2.mp4";
  if (/fight_pobedy\.mp4/i.test(u) || (v.event === "fight" && /fight_pobedy|KGD-POB-01/i.test(`${u} ${v.camera_id || ""}`))) {
    return "/fixtures/videos/fight_pobedy.mp4";
  }
  if (/fire_chern\.mp4/i.test(u)
      || /demo_archive\/KGD-CHR-05/i.test(u)
      || (v.demo && v.event === "fire" && /KGD-CHR-05|fire_chern/i.test(`${u} ${v.camera_id || ""}`))
      || (/\/uploads\/clips\//i.test(u) && v.demo && (/KGD-CHR-05/i.test(v.camera_id || "") || v.event === "fire"))) {
    return "/fixtures/videos/fire_chern.mp4";
  }
  if (/smoke_sov_01/i.test(u) || (v.event === "smoke" && /KGD-SOV-22|smoke_sov/i.test(`${u} ${v.camera_id || ""}`))) {
    return "/fixtures/photos/smoke_sov_01.jpg";
  }
  if (/\/uploads\/clips\//i.test(u) && v.demo && /KGD-CHR-05/i.test(v.camera_id || "")) {
    return "/fixtures/videos/fire_chern.mp4";
  }
  if ((/demo_archive\/KGD-LEN-30|demo_archive\/KGD-MIR-20/i.test(u)
      || /KGD-LEN-30|KGD-MIR-20/i.test(v.camera_id || "")
      || /dtp_video_2/i.test(v.source_media_url || ""))
      && (v.event === "dtp" || !v.event || /\/uploads\/clips\//i.test(u) || /demo_archive\//i.test(u))) {
    return "/fixtures/videos/dtp_video_2.mp4";
  }
  if (/\/uploads\/clips\//i.test(u) && v.demo && (/KGD-POB-01/i.test(v.camera_id || "") || v.event === "fight")) {
    return "/fixtures/videos/fight_pobedy.mp4";
  }
  return u;
}
function timelineCandidates(v) {
  const mediaUrl = annotateUrl(v);
  const stems = [];
  const push = (s) => { if (s && !stems.includes(s)) stems.push(s); };
  // загруженный «левый» ролик — только свой таймлайн, без демо-кеша
  if (v.uploaded || v.camera_id === "UPLOAD") {
    push(mediaStem(mediaUrl));
    push(mediaStem(v.media_url));
    push(mediaStem(v.source_media_url));
  } else {
    // готовый таймлайн с боксами ДТП — раньше пустых hashed tl_*
    if (/dtp_video_2/i.test(mediaUrl) || v.camera_id === "KGD-LEN-30" || v.camera_id === "KGD-MIR-20") push("dtp_video_2");
    if (/fight_pobedy/i.test(mediaUrl) || v.event === "fight" || v.camera_id === "KGD-POB-01") push("fight_pobedy");
    if (/fire_chern/i.test(mediaUrl) || v.event === "fire" || v.camera_id === "KGD-CHR-05") push("fire_chern");
    if (/smoke_sov_01/i.test(mediaUrl)) push("smoke_sov_01");
    push(mediaStem(mediaUrl));
    push(mediaStem(v.media_url));
    push(mediaStem(v.source_media_url));
  }
  const out = [];
  for (const stem of stems) {
    out.push(`/fixtures/videos/annotated/tl_${stem}.json`);
    out.push(`/fixtures/photos/annotated/tl_${stem}.json`);
  }
  return out;
}
async function ensureTimeline(v) {
  detectVideoId = v.id;
  const mediaUrl = annotateUrl(v);
  const bg = analyzeJobs.get(v.id);
  if (bg?.status === "running") {
    setMediaMode("video");
    setDetectHud(`<span class="pill wait">анализ ИИ</span> <b>${Math.round(bg.progress || 0)}%</b> · в фоне`);
    return;
  }
  if (bg?.status === "ready") {
    const st = await fetch("/api/detect/annotate/status?media_url=" + encodeURIComponent(mediaUrl)).then(r => r.json()).catch(() => ({}));
    if (st.timeline_url) { await attachTimeline(v, st.timeline_url); return; }
  }
  setDetectHud(`<span class="pill wait">анализ кадров ИИ…</span>`);
  try {
    for (const direct of timelineCandidates(v)) {
      try {
        const probe = await fetch(direct, { cache: "no-store" });
        if (probe.ok) { await attachTimeline(v, direct); return; }
      } catch (_) { /* next */ }
    }
    if ((v.media_type || "") === "photo") {
      const snap = $("archSnap");
      const tabs = $("mediaTabs");
      if (tabs) tabs.hidden = false;
      snap.src = v.media_url + (v.media_url.includes("?") ? "&" : "?") + "t=" + Date.now();
      timelineData = { best_t: 0, best_confidence: 0, snapshot_url: v.media_url, mode: "photo" };
      setMediaMode("photo");
      return;
    }
    // загрузки и auto — фоновый джоб (карточка не пропадает)
    if (v.uploaded || v.auto_detect) {
      startBackgroundAnalyze(v);
      setMediaMode("video");
      setDetectHud(`<span class="pill wait">анализ ИИ</span> <b>0%</b> · в фоне`);
      return;
    }
    const st = await fetch("/api/detect/annotate/status?media_url=" + encodeURIComponent(mediaUrl)).then(r => r.json());
    if (st.status === "ready" && st.timeline_url) {
      await attachTimeline(v, st.timeline_url);
      return;
    }
    const fd = new FormData();
    fd.append("media_url", mediaUrl);
    fd.append("threshold", "0.08");
    if (v.event) fd.append("event", String(v.event));
    else fd.append("event", "all");
    const started = await fetch("/api/detect/annotate", { method: "POST", body: fd }).then(r => r.json());
    if (started.status === "ready" && started.timeline_url) {
      await attachTimeline(v, started.timeline_url);
      return;
    }
    annotatePoll = setInterval(async () => {
      try {
        const q = await fetch("/api/detect/annotate/status?media_url=" + encodeURIComponent(mediaUrl)).then(r => r.json());
        if (q.status === "running" && detectVideoId === v.id) {
          setDetectHud(`<span class="pill wait">анализ ИИ</span> <b>${Math.round(q.progress || 0)}%</b>`);
        }
        if (q.status === "ready" && q.timeline_url && detectVideoId === v.id) {
          clearInterval(annotatePoll); annotatePoll = null;
          await attachTimeline(v, q.timeline_url);
        } else if (q.status === "error") {
          clearInterval(annotatePoll); annotatePoll = null;
          setDetectHud(`<span class="pill">ошибка разметки</span> ${esc(q.error || "")}`);
        }
      } catch (_) { /* poll */ }
    }, 1000);
  } catch (_) {
    setDetectHud(`<span class="pill">ошибка</span>`);
  }
}

function showVideo(v) {
  selectedVideo = v; loadVideos(v.request_id);
  stopDetectLoop();
  const empty = $("playerEmpty"), video = $("archVideo"), snap = $("archSnap"), overlay = $("archOverlay");
  const evTag = v.event === "dtp"
    ? " · <span style='color:#DA683B'>ДТП</span>"
    : (v.event === "road_crack" || v.event === "road_damage"
      ? " · <span style='color:#059669'>трещина</span>"
      : (v.event === "fire" || v.event === "smoke"
        ? " · <span style='color:#DA683B'>огонь/дым</span>"
        : (v.event === "fight" ? " · <span style='color:#DA683B'>драка</span>" : "")));
  const analysisNote = v.analysis_note || v.analysis_status || "";
  $("videoMeta").innerHTML = `<b>${esc(v.camera_name || v.camera_id)}</b> · ${esc(v.camera_id)}${evTag}<br>
    ${esc(v.date)} ${esc(v.clip_from || v.time_from)}–${esc(v.clip_to || v.time_to)}
    ${v.analysis_skipped ? `<br><span class="muted">Автоанализ события не выполнялся (режим периода)</span>` : ""}
    ${v.analysis_status ? `<br><span class="muted">Статус анализа: ${esc(v.analysis_status)}${v.analysis_note ? " — " + esc(v.analysis_note) : ""}</span>` : ""}`;
  // событие с YOLO: matched + клип; фото ситуации — без клипа
  const gated = ["matched", "not_found", "unavailable", "error"].includes(v.analysis_status || "");
  const photoReady = (v.media_type || "") === "photo" || /\.(jpe?g|png|webp)$/i.test(v.media_url || v.source_media_url || "");
  const canConfirm = !!v.request_id && !v.demo && (
    !gated || (v.analysis_status === "matched" && (v.event_clip_status === "ok" || photoReady))
  );
  $("confirmVideo").disabled = !canConfirm;
  const downloadZip = $("downloadVideoZip");
  const linkedRequest = requests.find(r => r.id === v.request_id);
   const savedZip = linkedRequest?.export_package?.zip_url
     || (linkedRequest?.status === "completed" ? `/api/requests/${linkedRequest.id}/export.zip` : null);
  if (downloadZip) {
    downloadZip.hidden = !savedZip;
    if (savedZip) {
      downloadZip.href = savedZip;
      downloadZip.setAttribute("download", "videosled-materialy.zip");
      downloadZip.textContent = "Скачать ZIP с материалами";
      bindZipDownloadModal(downloadZip);
    }
  }
  $("confirmVideo").title = canConfirm
    ? "Подтвердить результат и собрать пакет материалов"
    : (v.demo || !v.request_id
      ? "Сначала откройте эпизод из обращения (раздел «Запросы» → камера → «Видео»)"
      : (analysisNote ? String(analysisNote) : "Нужен успешный анализ модели"));
  const isPhoto = (v.media_type || "") === "photo" || /\.(jpe?g|png|webp)$/i.test(v.media_url || "");
  const isIncident = v.uploaded || v.auto_detect
    || ["dtp", "road_crack", "road_damage", "fire", "smoke", "fight"].includes(v.event)
    || /дтп|трещ|пожар|дым|огонь|драк|потасов/i.test(v.label || "")
    || v.camera_id === "KGD-CHR-05" || v.camera_id === "KGD-POB-01";
  if (empty) empty.style.display = "none";
  if (overlay) { overlay.style.display = "none"; overlay.getContext("2d")?.clearRect(0, 0, overlay.width, overlay.height); }
  mediaMode = "photo";
  document.querySelectorAll("#mediaTabs button").forEach(b => b.classList.toggle("active", b.dataset.media === "photo"));
  if (isPhoto) {
    video.pause();
    video.removeAttribute("src");
    video.style.display = "none";
    document.querySelectorAll('#mediaTabs button[data-media="video"]').forEach(b => { b.hidden = true; });
    const tabs = $("mediaTabs"); if (tabs) tabs.hidden = false;
    if (snap) { snap.src = v.snapshot_url || v.media_url; snap.style.display = "block"; }
    if (isIncident) ensureTimeline(v);
    else setDetectHud(`<span class="pill ok">фото</span>`);
    return;
  }
  document.querySelectorAll('#mediaTabs button[data-media="video"]').forEach(b => { b.hidden = false; });
  if ((v.media_type || "image") !== "video" && !/\.mp4$/i.test(v.media_url || "")) {
    if (empty) { empty.style.display = ""; empty.textContent = "Нет медиа"; }
    setDetectHud("");
    return;
  }
  const tabs = $("mediaTabs"); if (tabs) tabs.hidden = false;
  // playUrl = тот же файл, по которому строится таймлайн боксов
  let playUrl = annotateUrl(v) || v.media_url || v.source_media_url;
  const timelineEvent = v.event || (v.camera_id === "KGD-CHR-05" ? "fire" : v.camera_id === "KGD-POB-01" ? "fight" : null);
  if (!v.uploaded && v.camera_id !== "UPLOAD" && (timelineEvent === "fire" || timelineEvent === "fight")) {
    const prefix = timelineEvent === "fire" ? "fire_chern" : "fight_pobedy";
    const candidate = `/fixtures/videos/annotated/tl_${prefix}.json`;
    fetch(candidate, { method: "HEAD" }).then(response => {
      if (response.ok) {
        v = { ...v, event: timelineEvent, annotation_url: candidate };
        timelineData = null;
        detectVideoId = null;
        ensureTimeline(v);
      }
    }).catch(() => {});
  }
  video.pause();
  video.src = playUrl;
  video.removeAttribute("autoplay");
  video.onloadeddata = () => {
    if (mediaMode === "video") { fitOverlayToVideo(); renderDetectTrack(); refreshDetectHud(); }
  };
  video.ondurationchange = () => { renderDetectTrack(); };
  video.ontimeupdate = () => { if (mediaMode === "video") drawLiveOverlay(); };
  // кадр ситуации + эфир боксов ИИ (демо DTP/пожар всегда; иначе если event/label)
  const wantAi = isIncident
    || /KGD-LEN-30|KGD-MIR-20/i.test(v.camera_id || "")
    || /dtp_video|fire_chern|fight_pobedy/i.test(playUrl || "");
  video.style.display = "none";
  if (snap) {
    snap.removeAttribute("src");
    snap.style.display = wantAi ? "block" : "none";
    if (wantAi) setDetectHud(`<span class="pill wait">загрузка кадра ситуации…</span>`);
  }
  if (wantAi) {
    ensureTimeline(v);
  } else {
    setMediaMode("video");
    setDetectHud(`<span class="pill ok">запись</span>`);
  }
}
$("confirmVideo").onclick = async () => {
  if (!selectedVideo || !selectedVideo.request_id) return;
  const btn = $("confirmVideo");
  btn.disabled = true;
  try {
    const out = await api("/api/requests/" + selectedVideo.request_id + "/confirm-video", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: selectedVideo.id,
        video_ids: [selectedVideo.id],
      }),
    });
    await loadRequests();
    const zip = out.export?.zip_url || out.export_package?.zip_url || `/api/requests/${selectedVideo.request_id}/export.zip`;
    $("videoMeta").innerHTML = `<b>Готово</b> · обращение завершено<br>
      ${esc(selectedVideo.camera_name || selectedVideo.camera_id)} · ${esc(selectedVideo.date || "")}
      ${out.report ? `<br>Отчёт: ${esc(out.report.id || "создан")}` : ""}
      ${zip ? `<br><a class="btn zip-download-link" href="${esc(zip)}" download>Скачать ZIP с материалами</a>` : "<br>ZIP не сформирован — повторите подтверждение."}
      ${out.response_docx?.url ? `<br><a href="${esc(out.response_docx.url)}" download>Скачать проект ответа (DOCX)</a>` : ""}`;
    if (zip && $("downloadVideoZip")) {
      $("downloadVideoZip").href = zip;
      $("downloadVideoZip").hidden = false;
      bindZipDownloadModal($("downloadVideoZip"));
    }
    $("videoMeta").querySelectorAll(".zip-download-link").forEach(bindZipDownloadModal);
    setDetectHud(`<span class="pill ok">подтверждено</span> оператор зафиксировал результат`);
    toast(zip ? "Пакет сохранён локально" : "Обращение закрыто");
    await activateTab("ops");
  } catch (e) {
    btn.disabled = false;
    toast(String(e.message || e));
  }
};

async function refreshArchivePanel() {
  const line = $("archiveStatsLine"), gaps = $("archiveGaps"), list = $("archiveSourcesList");
  if (!line) return;
  try {
    const st = await api("/api/archive/stats");
    const mode = st.mode || "demo";
    const modeEl = $("archiveMode");
    if (modeEl && modeEl.value !== mode) {
      modeEl.value = mode;
      refreshSelect(modeEl);
    }
    const active = (st.sources || []).filter(s => s.enabled !== false).map(s => s.name || s.id).join(", ") || "—";
    line.textContent = `Режим: ${mode === "connected" ? "подключённый архив" : "встроенный архив"} · записей: ${st.count ?? 0} · активны: ${active} · ${st.updated_at || "—"}`;
    const idx = await api("/api/archive/index");
    const g = (idx.gaps || []).slice(0, 6);
    gaps.innerHTML = g.length
      ? `<div class="muted"><b>Пропуски:</b></div>` + g.map(x => `<div class="muted">${esc(x.camera_id)} ${esc(x.date)}: ${esc(x.minutes)} мин</div>`).join("")
      : `<div class="muted">Пропусков в индексе не отмечено.</div>`;
    if (list) {
      list.innerHTML = (st.sources || []).map(s =>
        `<div class="muted">${esc(s.name || s.id)} · <code>${esc(s.root)}</code> · ${esc(s.layout)} ${s.enabled === false ? "· выкл" : "· вкл"}</div>`
      ).join("") || "";
    }
    const connectBox = $("archiveConnect")?.closest(".actions");
    const fields = $("archSrcRoot")?.closest(".fields");
    if (fields) fields.style.opacity = mode === "connected" ? "1" : "0.55";
    if (connectBox) connectBox.style.opacity = mode === "connected" ? "1" : "0.55";
  } catch (e) {
    line.textContent = "Индекс архива недоступен";
  }
}
$("archiveReindex")?.addEventListener("click", async () => {
  try {
    toast("Индексация…");
    await api("/api/archive/reindex", { method: "POST" });
    await refreshArchivePanel();
    toast("Индекс обновлён");
  } catch (e) { toast(String(e.message || e)); }
});
if ($("archSrcLayout")) enhanceSelect($("archSrcLayout"), { block: true });
if ($("archiveMode")) {
  enhanceSelect($("archiveMode"), { block: true });
  $("archiveMode").addEventListener("change", async () => {
    try {
      toast("Переключение режима архива…");
      await api("/api/archive/mode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: $("archiveMode").value }),
      });
      await refreshArchivePanel();
      toast($("archiveMode").value === "demo" ? "Включён встроенный архив" : "Режим подключённого архива");
    } catch (e) { toast(String(e.message || e)); refreshArchivePanel(); }
  });
}
$("archiveConnect")?.addEventListener("click", async () => {
  const id = ($("archSrcId").value || "").trim();
  const name = ($("archSrcName").value || "").trim();
  const root = ($("archSrcRoot").value || "").trim();
  const layout = $("archSrcLayout").value || "camera_date_file";
  const seg = Number($("archSrcSeg").value || 180);
  if (!id || !root) { toast("Укажите ID и путь к корню архива"); return; }
  try {
    toast("Подключение архива…");
    await api("/api/archive/sources", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id, name: name || id, root, layout,
        default_segment_minutes: seg,
        demo: false,
        name_regex: layout === "flat_regex"
          ? "^(?P<camera>[A-Za-z0-9_-]+)_(?P<date>\\d{4}-\\d{2}-\\d{2})_(?P<time>\\d{2}-\\d{2}-\\d{2})"
          : null,
      }),
    });
    await refreshArchivePanel();
    toast("Архив подключён и проиндексирован");
  } catch (e) { toast(String(e.message || e)); }
});

async function loadOps() {
  refreshArchivePanel();
  const s = await api("/api/stats");
  const by = s.by_status || {};
  $("opsStats").innerHTML = `
    <div class="stat card"><div class="n">${s.total || 0}</div><div class="l">Всего запросов</div></div>
    <div class="stat card"><div class="n">${s.in_queue || 0}</div><div class="l">В обработке</div></div>
    <div class="stat card"><div class="n">${s.completed || 0}</div><div class="l">Обработано</div></div>
    <div class="stat card"><div class="n">${by.needs_clarification || 0}</div><div class="l">На уточнении</div></div>
    <div class="stat card"><div class="n">${by.ready_for_review || 0}</div><div class="l">К проверке</div></div>`;
  const status = $("opsStatus").value, q = $("opsSearch").value.trim().toLowerCase();
  const rows = await api("/api/requests" + (status ? "?status=" + encodeURIComponent(status) : ""));
  const tbody = $("opsTable").querySelector("tbody"); tbody.replaceChildren();
  (rows.requests || []).filter(r => !q || JSON.stringify(r).toLowerCase().includes(q)).forEach(r => {
    const tr = document.createElement("tr");
    tr.style.cursor = "pointer";
    tr.innerHTML = `<td>${esc(fmtDate(r.created_at))}</td><td>${esc(r.organization || "—")}</td>
      <td>${esc((r.extracted || {}).address || "—")}</td>
      <td><span class="badge ${esc(r.status)}">${esc(r.status_ru || STATUS_RU[r.status])}</span></td>`;
    tr.onclick = () => { selectedId = r.id; document.querySelector('[data-tab="requests"]').click(); loadRequests(); };
    tbody.append(tr);
  });
  if (!tbody.children.length) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td colspan="4" class="muted" style="text-align:center;padding:20px">Очередь пуста</td>`;
    tbody.append(tr);
  }
  const hist = await api("/api/history?limit=50");
  const box = $("opsHistory"); box.replaceChildren();
  const EVENT_RU = { created: "Создано", status: "Статус", updated: "Обновление", camera: "Камера", video: "Видео" };
  (hist.history || []).forEach(h => {
    const el = document.createElement("article");
    el.className = "row";
    const title = EVENT_RU[h.event] || h.event || "Событие";
    const st = h.status ? STATUS_RU[h.status] || h.status : "";
    el.innerHTML = `<div><h3>${esc(title)}${st ? " · " + esc(st) : ""}</h3>
      <div class="meta">${esc(fmtDate(h.at))}${h.detail ? " · " + esc(h.detail) : ""}</div></div>`;
    box.append(el);
  });
  if (!(hist.history || []).length) box.innerHTML = `<div class="empty">История пока пуста</div>`;
}
$("opsStatus").onchange = () => loadOps();
let opsT; $("opsSearch").oninput = () => { clearTimeout(opsT); opsT = setTimeout(loadOps, 250); };

["reqStatus", "opsStatus", "videoReqFilter", "liveMode", "liveDevice", "cameraSort", "deskPeriod", "deskStatus"].forEach(id => {
  const el = $(id);
  if (el) enhanceSelect(el, {
    block: id === "liveDevice" || id === "videoReqFilter" || id === "reqStatus" || id === "cameraSort" || id === "deskPeriod" || id === "deskStatus",
  });
});
$("deskPeriod")?.addEventListener("change", () => renderDesk());
$("deskStatus")?.addEventListener("change", () => renderDesk());
let deskSearchT;
$("deskSearch")?.addEventListener("input", () => {
  clearTimeout(deskSearchT);
  deskSearchT = setTimeout(renderDesk, 200);
});
$("deskUploadBtn")?.addEventListener("click", () => {
  activateTab("requests");
  $("pdfInput")?.click();
});


const THEME_KEY = "videosled-theme";
function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  try { localStorage.setItem(THEME_KEY, next); } catch (_) {}
  document.querySelectorAll("[data-theme-set]").forEach((btn) => {
    btn.setAttribute("aria-pressed", btn.getAttribute("data-theme-set") === next ? "true" : "false");
  });
}
document.querySelectorAll("[data-theme-set]").forEach((btn) => {
  btn.addEventListener("click", () => applyTheme(btn.getAttribute("data-theme-set")));
});
applyTheme(document.documentElement.getAttribute("data-theme") || "light");

$("zipModalClose")?.addEventListener("click", hideZipDownloadedModal);
$("zipDownloadedModal")?.addEventListener("click", (e) => {
  if (e.target === $("zipDownloadedModal")) hideZipDownloadedModal();
});
bindZipDownloadModal($("downloadVideoZip"));
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") hideZipDownloadedModal();
});

loadRequests();
refreshDesk();

