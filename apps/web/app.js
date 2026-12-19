const API = "/api/v1";

let state = {
  templates: [],
  classes: [],
  students: [],
  quizzes: [],
  activeQuizId: null,
  activeQuizData: null,
  selectedScanId: null,
  cameraStream: null,
  autoShutterTimer: null,
  lockStreak: 0,
  wizardSections: [
    { section_type: "MULTIPLE_CHOICE", question_count: 15, choices: ["A", "B", "C", "D", "E"], label: "Part A" },
    { section_type: "NUMERIC_GRID", question_count: 1, numeric_columns: 4, allow_negative: true, allow_fraction: true, label: "Grid-In" },
  ],
};

// --- IndexedDB Offline Outbox (Dexie-style lightweight wrapper) ---
function openOfflineDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("optigrade_offline_db", 1);
    req.onupgradeneeded = (e) => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains("sync_outbox")) {
        db.createObjectStore("sync_outbox", { keyPath: "id" });
      }
      if (!db.objectStoreNames.contains("cached_quizzes")) {
        db.createObjectStore("cached_quizzes", { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function queueOfflineScan(quizId, blob, sensitivity) {
  const db = await openOfflineDb();
  const id = crypto.randomUUID ? crypto.randomUUID() : String(Date.now());
  await new Promise((res, rej) => {
    const tx = db.transaction("sync_outbox", "readwrite");
    tx.objectStore("sync_outbox").put({ id, quizId, blob, sensitivity, createdAt: new Date().toISOString() });
    tx.oncomplete = res;
    tx.onerror = rej;
  });
  await updateQueueCount();
}

async function updateQueueCount() {
  const db = await openOfflineDb();
  const items = await new Promise((res) => {
    const tx = db.transaction("sync_outbox", "readonly");
    const req = tx.objectStore("sync_outbox").getAll();
    req.onsuccess = () => res(req.result || []);
  });
  document.getElementById("queue-count").textContent = String(items.length);
  document.getElementById("net-status").textContent = navigator.onLine ? "Online" : "Offline";
}

async function flushOfflineQueue() {
  if (!navigator.onLine) return alert("Still offline — queued scans remain safe in IndexedDB.");
  const db = await openOfflineDb();
  const items = await new Promise((res) => {
    const tx = db.transaction("sync_outbox", "readonly");
    const req = tx.objectStore("sync_outbox").getAll();
    req.onsuccess = () => res(req.result || []);
  });
  for (const item of items) {
    const fd = new FormData();
    fd.append("quiz_id", item.quizId);
    fd.append("scan_id", item.id);
    fd.append("sensitivity", item.sensitivity);
    fd.append("image", item.blob, "offline_scan.jpg");
    const resp = await fetch(`${API}/scan`, { method: "POST", body: fd });
    if (resp.ok) {
      await new Promise((res) => {
        const tx = db.transaction("sync_outbox", "readwrite");
        tx.objectStore("sync_outbox").delete(item.id);
        tx.oncomplete = res;
      });
    }
  }
  await updateQueueCount();
  await selectQuiz(state.activeQuizId);
}

// --- Navigation & Bootstrap ---
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "analytics") loadAnalytics();
    if (btn.dataset.tab === "pv") refreshAll().then(() => renderEstablishment());
  });
});

window.addEventListener("online", () => { updateQueueCount(); flushOfflineQueue(); });
window.addEventListener("offline", updateQueueCount);

if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}

async function refreshAll() {
  const [tmpls, classes, quizzes] = await Promise.all([
    fetch(`${API}/templates`).then((r) => r.json()),
    fetch(`${API}/classes`).then((r) => r.json()),
    fetch(`${API}/quizzes`).then((r) => r.json()),
  ]);
  state.templates = tmpls;
  state.classes = classes;
  state.quizzes = quizzes;

  const qSel = document.getElementById("global-quiz-select");
  qSel.innerHTML = quizzes.map((q) => `<option value="${q.id}">${q.title}</option>`).join("");

  const tSel = document.getElementById("new-quiz-template");
  tSel.innerHTML = tmpls.map((t) => `<option value="${t.id}">${t.name} (${t.question_count}Q)</option>`).join("");

  const cSel = document.getElementById("roster-class-select");
  cSel.innerHTML = `<option value="">All Students</option>` + classes.map((c) => `<option value="${c.id}">${c.name}</option>`).join("");

  const pvSel = document.getElementById("pv-quiz-select");
  if (pvSel) {
    pvSel.innerHTML = `<option value="">— Sans quiz (saisie 100% manuelle) —</option>` +
      quizzes.map((q) => `<option value="${q.id}" ${state.activeQuizId === q.id ? "selected" : ""}>${q.title}</option>`).join("");
  }

  if (!state.activeQuizId && quizzes.length > 0) {
    const pbi = quizzes.find((q) => q.id === "quiz-fsjes-powerbi-40");
    state.activeQuizId = pbi ? pbi.id : quizzes[0].id;
  }
  if (state.activeQuizId) {
    qSel.value = state.activeQuizId;
    await selectQuiz(state.activeQuizId);
  }
  await loadStudents();
  renderWizardSections();
  await updateQueueCount();
}

async function selectQuiz(quizId) {
  if (!quizId) return;
  state.activeQuizId = quizId;
  const data = await fetch(`${API}/quizzes/${quizId}`).then((r) => r.json());
  state.activeQuizData = data;
  const tmpl = state.templates.find((t) => t.id === data.quiz.sheet_template_id);
  document.getElementById("active-quiz-title").textContent = data.quiz.title;
  document.getElementById("active-quiz-meta").textContent =
    `Template: ${tmpl ? tmpl.name : data.quiz.sheet_template_id} | Date: ${data.quiz.quiz_date}` +
    (data.quiz.portal_access_code ? ` | Portal Code: ${data.quiz.portal_access_code}` : "");

  renderKeyEditor();
  renderScanList();
  await loadAnalytics();
}

// --- Camera & Auto-Shutter ---
async function toggleCamera() {
  const btn = document.getElementById("btn-cam-toggle");
  const snapBtn = document.getElementById("btn-snap");
  const video = document.getElementById("camera-video");
  if (state.cameraStream) {
    clearInterval(state.autoShutterTimer);
    state.cameraStream.getTracks().forEach((t) => t.stop());
    state.cameraStream = null;
    video.srcObject = null;
    btn.textContent = "Start Camera";
    snapBtn.disabled = true;
    document.getElementById("vf-hud").textContent = "Camera stopped";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } },
    });
    state.cameraStream = stream;
    video.srcObject = stream;
    btn.textContent = "Stop Camera";
    snapBtn.disabled = false;
    document.getElementById("vf-hud").textContent = "Align 4 sheet corners inside target brackets";
    startCornerAutoLockLoop();
  } catch (err) {
    alert("Camera requires HTTPS (Coolify TLS) or localhost permission: " + err.message);
  }
}

function startCornerAutoLockLoop() {
  const video = document.getElementById("camera-video");
  const canvas = document.getElementById("capture-canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  state.lockStreak = 0;

  state.autoShutterTimer = setInterval(() => {
    if (!video.videoWidth) return;
    canvas.width = 480;
    canvas.height = Math.round((video.videoHeight / video.videoWidth) * 480);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    // Check darkness presence in the 4 outer corner zones (simplified luma fiducial check)
    const zones = [
      [18, 18], [canvas.width - 68, 18], [canvas.width - 68, canvas.height - 68], [18, canvas.height - 68]
    ];
    let lockedCount = 0;
    zones.forEach(([zx, zy], idx) => {
      const data = ctx.getImageData(zx, zy, 50, 50).data;
      let dark = 0;
      for (let i = 0; i < data.length; i += 16) {
        const y = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
        if (y < 95) dark++;
      }
      const isCornerDark = dark > 14 && dark < 180;
      document.querySelectorAll(".corner-box")[idx].classList.toggle("locked", isCornerDark);
      if (isCornerDark) lockedCount++;
    });
    if (lockedCount >= 4) {
      state.lockStreak++;
      document.getElementById("vf-hud").textContent = `Corners locked (${state.lockStreak}/4)...`;
      if (state.lockStreak >= 4) {
        state.lockStreak = 0;
        captureAndGradeFrame();
      }
    } else {
      state.lockStreak = 0;
      document.getElementById("vf-hud").textContent = `Align 4 corner markers (${lockedCount}/4 locked)`;
    }
  }, 180);
}

async function captureAndGradeFrame() {
  const video = document.getElementById("camera-video");
  if (!video.videoWidth) return;
  const canvas = document.getElementById("capture-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  const blob = await new Promise((res) => canvas.toBlob(res, "image/jpeg", 0.92));
  await submitScanBlob(blob, "MOBILE_OMR");
}

async function handleFileUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  await submitScanBlob(file, "MOBILE_OMR");
  event.target.value = "";
}

function playBeep(ok = true) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    osc.type = "sine";
    osc.frequency.value = ok ? 880 : 320;
    osc.connect(ctx.destination);
    osc.start();
    setTimeout(() => { osc.stop(); ctx.close(); }, 110);
  } catch {}
}

async function submitScanBlob(blob, source) {
  const quizId = state.activeQuizId;
  const sensitivity = document.getElementById("scan-sensitivity").value;
  const mode = document.getElementById("scan-mode").value;
  const fd = new FormData();
  fd.append("quiz_id", quizId);
  fd.append("sensitivity", sensitivity);
  fd.append("source", source);
  if (mode.startsWith("key_")) fd.append("as_key_version", mode.split("_")[1]);
  fd.append("image", blob, "scan.jpg");

  try {
    const resp = await fetch(`${API}/scan`, { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      playBeep(false);
      document.getElementById("last-scan-result").innerHTML = `<div class="badge red">Scan Error: ${data.detail}</div>`;
      return;
    }
    playBeep(true);
    if (data.mode === "SCAN_AS_KEY") {
      document.getElementById("last-scan-result").innerHTML =
        `<div class="badge green">Master Key ${data.answer_key.version_code} updated (${data.answer_key.items.length} questions)!</div>`;
    } else {
      renderLastScanCard(data);
    }
    await selectQuiz(quizId);
  } catch (err) {
    await queueOfflineScan(quizId, blob, sensitivity);
    playBeep(true);
    document.getElementById("last-scan-result").innerHTML =
      `<div class="badge amber">Offline: scan queued in IndexedDB and will auto-sync when online.</div>`;
  }
}

function renderLastScanCard(scan) {
  const box = document.getElementById("last-scan-result");
  const imgSrc = scan.annotated_image_base64 || scan.image_url;
  box.innerHTML = `
    <div style="border-top:1px solid var(--border);padding-top:12px">
      <div class="row" style="justify-content:space-between">
        <div>
          <strong>${scan.student_name || "Unmatched Student"}</strong>
          <div style="font-size:0.8rem;color:var(--muted)">OMR ID: ${scan.detected_omr_id || "?"} | Ver: ${scan.detected_version} | ${scan.diagnostics.processing_ms || "-"} ms</div>
        </div>
        <div style="text-align:right">
          <div style="font-size:1.35rem;font-weight:700;color:var(--success)">${scan.raw_score} / ${scan.max_score} (${scan.percentage}%)</div>
          ${scan.needs_review ? '<span class="badge amber">Needs Review</span>' : '<span class="badge green">High Confidence</span>'}
        </div>
      </div>
      ${imgSrc ? `<img src="${imgSrc}" class="scan-preview" style="margin-top:10px;max-height:360px" />` : ""}
    </div>
  `;
}

async function runSimulatedScan() {
  const quiz = state.activeQuizData.quiz;
  const ver = document.getElementById("sim-version").value || "A";
  const keyObj = state.activeQuizData.keys[ver] || state.activeQuizData.keys["A"];
  const answers = {};
  (keyObj?.items || []).forEach((it, idx) => {
    // Intentionally miss ~15% so green/red/amber overlay is visible
    const wrong = it.primary_choices[0] === "A" ? ["B"] : ["A"];
    answers[String(it.question_number)] = (idx % 7 === 6) ? wrong : it.primary_choices;
  });
  const payload = {
    template_id: quiz.sheet_template_id,
    omr_student_id: document.getElementById("sim-omr-id").value || (quiz.sheet_template_id === "zg-s2-cd-2425-40q" ? "24003504" : "042189"),
    key_version: ver,
    answers,
    full_2up_page: document.getElementById("sim-2up").checked,
    perspective_warp: document.getElementById("sim-warp").checked,
    scale_factor: document.getElementById("sim-scale").checked ? 0.90 : 1.0,
    shadow_gradient: document.getElementById("sim-shadow").checked,
    erasure_noise: document.getElementById("sim-erase").checked,
    occlude_corner: document.getElementById("sim-staple").checked ? "br" : null,
  };
  const imgResp = await fetch(`${API}/sheets/simulate-scan-image`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const blob = await imgResp.blob();
  await submitScanBlob(blob, "SIMULATED");
}

async function seedCohortScans() {
  const quiz = state.activeQuizData.quiz;
  const isPbi = quiz.sheet_template_id === "zg-s2-cd-2425-40q";
  const ids = isPbi ? ["24003501", "24003502", "24003503", "24003504", "24003505"] : ["042189", "042190", "042191", "042192", "042193"];
  const versions = isPbi ? ["A", "B", "C", "D", "E"] : ["A"];
  for (let i = 0; i < 12; i++) {
    const omrId = ids[i % ids.length];
    const ver = versions[i % versions.length];
    const keyObj = state.activeQuizData.keys[ver] || state.activeQuizData.keys["A"];
    const answers = {};
    (keyObj?.items || []).forEach((it, qIdx) => {
      const choices = isPbi ? ["A", "B", "C", "D"] : ["A", "B", "C", "D", "E"];
      const ability = (i % 5) * 0.16 + 0.30;
      const right = ((qIdx * 7 + i * 3) % 10) / 10.0 < ability;
      answers[String(it.question_number)] = right ? it.primary_choices : [choices[(qIdx + i) % choices.length]];
    });
    const imgResp = await fetch(`${API}/sheets/simulate-scan-image`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        template_id: quiz.sheet_template_id,
        omr_student_id: omrId,
        key_version: ver,
        answers,
        full_2up_page: isPbi && (i % 3 === 0),
        perspective_warp: i % 2 === 0,
      }),
    });
    const blob = await imgResp.blob();
    const fd = new FormData();
    fd.append("quiz_id", quiz.id);
    fd.append("source", "SIMULATED");
    fd.append("image", blob, `cohort_${i}.jpg`);
    await fetch(`${API}/scan`, { method: "POST", body: fd });
  }
  await selectQuiz(quiz.id);
  alert("Simulated and graded 12 student papers! Check Paper Review and Item Analysis.");
}

// --- Quizzes & Key Editor ---
async function createQuiz() {
  const title = document.getElementById("new-quiz-title").value.trim();
  const sheet_template_id = document.getElementById("new-quiz-template").value;
  if (!title) return alert("Enter a quiz title");
  const created = await fetch(`${API}/quizzes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      title,
      sheet_template_id,
      use_multi_version: document.getElementById("new-quiz-multiver").checked,
      portal_enabled: document.getElementById("new-quiz-portal").checked,
    }),
  }).then((r) => r.json());
  state.activeQuizId = created.id;
  document.getElementById("new-quiz-title").value = "";
  await refreshAll();
}

function renderKeyEditor() {
  if (!state.activeQuizData) return;
  const ver = document.getElementById("key-version-select").value;
  const key = state.activeQuizData.keys[ver] || state.activeQuizData.keys["A"];
  const items = key ? key.items : [];
  const body = document.getElementById("key-editor-body");
  const choices = ["A", "B", "C", "D", "E"];
  body.innerHTML = items.map((it) => `
    <div class="row" style="padding:6px 0;border-bottom:1px solid var(--border);justify-content:space-between">
      <strong style="width:36px">Q${it.question_number}</strong>
      <div class="row" style="gap:5px">
        ${choices.map((c) => `
          <button class="bubble-btn ${it.primary_choices.includes(c) ? "selected" : ""}"
            onclick="toggleKeyChoice(${it.question_number}, '${c}')">${c}</button>
        `).join("")}
      </div>
      <input type="number" step="0.5" value="${it.primary_points}" style="width:64px"
        onchange="updateKeyField(${it.question_number}, 'primary_points', parseFloat(this.value))" title="Points" />
      <input value="${(it.tags || []).join(', ')}" placeholder="Tags (e.g. UNIT-1)" style="width:130px"
        onchange="updateKeyField(${it.question_number}, 'tags', this.value.split(',').map(s=>s.trim()).filter(Boolean))" />
    </div>
  `).join("");
}

function toggleKeyChoice(qNum, choice) {
  const ver = document.getElementById("key-version-select").value;
  const key = state.activeQuizData.keys[ver] || state.activeQuizData.keys["A"];
  const it = key.items.find((x) => x.question_number === qNum);
  if (it) {
    it.primary_choices = [choice];
    renderKeyEditor();
  }
}

function updateKeyField(qNum, field, val) {
  const ver = document.getElementById("key-version-select").value;
  const key = state.activeQuizData.keys[ver] || state.activeQuizData.keys["A"];
  const it = key.items.find((x) => x.question_number === qNum);
  if (it) it[field] = val;
}

async function saveCurrentKey() {
  const ver = document.getElementById("key-version-select").value;
  const key = state.activeQuizData.keys[ver] || state.activeQuizData.keys["A"];
  await fetch(`${API}/quizzes/${state.activeQuizId}/keys`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      version_code: ver,
      is_primary: ver === "A",
      question_mapping: key.question_mapping,
      items: key.items,
    }),
  });
  await selectQuiz(state.activeQuizId);
  alert(`Answer key ${ver} saved!`);
}

async function handleKeysCsvUpload(event) {
  const file = event.target.files[0];
  if (!file || !state.activeQuizId) return;
  const csv_text = await file.text();
  const res = await fetch(`${API}/quizzes/${state.activeQuizId}/keys/import-csv`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv_text }),
  }).then((r) => r.json());
  event.target.value = "";
  await selectQuiz(state.activeQuizId);
  alert(`Imported versions: ${(res.versions_imported || []).join(", ")} (${res.total_items} items)`);
}

// --- Paper Review & Manual Overrides ---
function renderScanList() {
  if (!state.activeQuizData) return;
  const onlyReview = document.getElementById("filter-needs-review").checked;
  const scans = state.activeQuizData.scans.filter((s) => !onlyReview || s.needs_review);
  document.getElementById("review-count").textContent = String(scans.length);
  document.getElementById("scan-list-tbody").innerHTML = scans.map((s) => `
    <tr>
      <td><strong>${s.student_name || "Unmatched"}</strong><br/><small style="color:var(--muted)">ID: ${s.detected_omr_id || "?"}</small></td>
      <td>${s.detected_version}</td>
      <td><strong>${s.raw_score}/${s.max_score}</strong> (${s.percentage}%)</td>
      <td>${s.needs_review ? '<span class="badge amber">Review</span>' : '<span class="badge green">OK</span>'}</td>
      <td><button class="btn secondary sm" onclick="inspectScan('${s.id}')">Inspect</button></td>
    </tr>
  `).join("");
}

function inspectScan(scanId) {
  state.selectedScanId = scanId;
  const scan = state.activeQuizData.scans.find((s) => s.id === scanId);
  if (!scan) return;
  const choices = ["A", "B", "C", "D", "E"];
  document.getElementById("paper-detail-card").innerHTML = `
    <div class="row" style="justify-content:space-between;margin-bottom:10px">
      <h3 style="margin:0">${scan.student_name || "Unmatched"} — ${scan.raw_score}/${scan.max_score} (${scan.percentage}%)</h3>
      <button class="btn danger sm" onclick="deleteScan('${scan.id}')">Delete</button>
    </div>
    ${scan.image_url ? `<img src="${scan.image_url}?t=${Date.now()}" class="scan-preview" style="max-height:300px;margin-bottom:12px" />` : ""}
    <div style="max-height:280px;overflow-y:auto">
      ${scan.responses.map((r) => {
        const eff = r.manual_override_choices ?? r.detected_choices;
        return `
          <div class="row" style="justify-content:space-between;padding:5px 0;border-bottom:1px solid var(--border)">
            <span><strong>Q${r.question_number}</strong> ${r.needs_review ? '<span class="badge amber">?</span>' : ''}</span>
            <div class="row" style="gap:4px">
              ${choices.map((c) => `
                <button class="bubble-btn ${eff.includes(c) ? (r.is_correct ? 'correct' : 'wrong') : ''}"
                  onclick="overrideBubble('${scan.id}', ${r.question_number}, '${c}')">${c}</button>
              `).join("")}
            </div>
            <span style="width:60px;text-align:right">${r.points_awarded} pts</span>
          </div>
        `;
      }).join("")}
    </div>
  `;
}

async function overrideBubble(scanId, qNum, choice) {
  await fetch(`${API}/scans/${scanId}/override`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ overrides: [{ question_number: qNum, choices: [choice] }] }),
  });
  await selectQuiz(state.activeQuizId);
  inspectScan(scanId);
}

async function deleteScan(scanId) {
  await fetch(`${API}/scans/${scanId}`, { method: "DELETE" });
  document.getElementById("paper-detail-card").innerHTML = `<p style="color:var(--muted)">Scan deleted.</p>`;
  await selectQuiz(state.activeQuizId);
}

// --- Rosters & PDFs ---
async function createClass() {
  const name = document.getElementById("new-class-name").value.trim();
  if (!name) return;
  await fetch(`${API}/classes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name }),
  });
  document.getElementById("new-class-name").value = "";
  await refreshAll();
}

async function loadStudents() {
  const cid = document.getElementById("roster-class-select").value;
  const students = await fetch(`${API}/students${cid ? `?class_id=${cid}` : ""}`).then((r) => r.json());
  state.students = students;
  document.getElementById("students-tbody").innerHTML = students.map((s) => `
    <tr><td>${s.last_name}, ${s.first_name}</td><td><code>${s.omr_student_id}</code></td><td>${s.external_sis_id || "-"}</td></tr>
  `).join("");
}

async function importRosterCsv() {
  const csv_text = document.getElementById("csv-import-text").value.trim();
  const class_id = document.getElementById("roster-class-select").value || null;
  if (!csv_text) return;
  const res = await fetch(`${API}/rosters/import-csv`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ csv_text, class_id, has_header: true }),
  }).then((r) => r.json());
  alert(`Imported ${res.imported} student(s).`);
  await loadStudents();
}

async function downloadPdf(prefillRoster) {
  const quiz = state.activeQuizData.quiz;
  const class_id = prefillRoster ? (document.getElementById("roster-class-select").value || state.classes[0]?.id) : null;
  const paper_size = document.getElementById("pdf-paper-size").value;
  const resp = await fetch(`${API}/sheets/render-pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ template_id: quiz.sheet_template_id, class_id, paper_size, quiz_title: quiz.title }),
  });
  const blob = await resp.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = prefillRoster ? "roster_answer_packet.pdf" : "blank_answer_sheet.pdf";
  a.click();
  URL.revokeObjectURL(url);
}

// --- Custom Sheet Wizard ---
function renderWizardSections() {
  document.getElementById("wiz-sections").innerHTML = state.wizardSections.map((sec, idx) => `
    <div class="row" style="background:var(--surface-2);padding:10px;border-radius:8px;border:1px solid var(--border)">
      <span class="badge blue">${sec.section_type}</span>
      <input value="${sec.label}" style="width:130px" onchange="state.wizardSections[${idx}].label=this.value" />
      <label style="margin:0">Questions:</label>
      <input type="number" min="1" max="50" value="${sec.question_count}" style="width:72px"
        onchange="state.wizardSections[${idx}].question_count=parseInt(this.value)||1" />
      <button class="btn danger sm" onclick="state.wizardSections.splice(${idx},1);renderWizardSections()">Remove</button>
    </div>
  `).join("");
}

function addWizardSection(type) {
  state.wizardSections.push({
    section_type: type,
    question_count: type === "NUMERIC_GRID" || type === "OCR_SCORE_BOX" ? 1 : 10,
    choices: type === "RUBRIC" ? ["0", "1", "2", "3", "4"] : ["A", "B", "C", "D", "E"],
    numeric_columns: 4,
    allow_negative: true,
    allow_fraction: true,
    label: type,
  });
  renderWizardSections();
}

async function publishCustomTemplate() {
  const payload = {
    name: document.getElementById("wiz-name").value || "Custom Sheet",
    paper_size: document.getElementById("wiz-paper").value,
    multi_up: parseInt(document.getElementById("wiz-multiup").value),
    student_id_digits: parseInt(document.getElementById("wiz-id-digits").value),
    key_version_count: 5,
    sections: state.wizardSections,
  };
  const tmpl = await fetch(`${API}/templates/custom`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((r) => r.json());
  await refreshAll();
  const pdfResp = await fetch(`${API}/sheets/render-pdf`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ template_id: tmpl.id, paper_size: payload.paper_size, quiz_title: tmpl.name }),
  });
  const blob = await pdfResp.blob();
  const url = URL.createObjectURL(blob);
  document.getElementById("wiz-result").innerHTML =
    `<div class="badge green">Published template "${tmpl.name}" (${tmpl.question_count}Q)!</div> <a href="${url}" download="custom_${tmpl.id}.pdf" style="color:#93c5fd;margin-left:10px">Download Custom PDF</a>`;
}

// --- Analytics & Exports ---
async function loadAnalytics() {
  if (!state.activeQuizId) return;
  const rep = await fetch(`${API}/quizzes/${state.activeQuizId}/analytics`).then((r) => r.json());
  document.getElementById("analytics-kpis").innerHTML = `
    <div class="kpi"><div class="label">Graded Papers</div><div class="value">${rep.scan_count}</div></div>
    <div class="kpi"><div class="label">Mean Score</div><div class="value">${rep.mean_percentage}%</div></div>
    <div class="kpi"><div class="label">KR-20 Reliability</div><div class="value">${rep.kr20 ?? "—"}</div></div>
    <div class="kpi"><div class="label">Cronbach's Alpha</div><div class="value">${rep.cronbach_alpha ?? "—"}</div></div>
  `;

  const maxBucket = Math.max(1, ...(rep.histogram || []).map((h) => h.count));
  document.getElementById("analytics-histogram").innerHTML = `
    <div style="display:flex;gap:8px;align-items:flex-end;height:90px;padding-top:10px">
      ${(rep.histogram || []).map((h) => `
        <div style="flex:1;text-align:center">
          <div style="height:${Math.max(4, Math.round((h.count / maxBucket) * 65))}px;background:var(--primary);border-radius:4px 4px 0 0"></div>
          <small style="font-size:0.68rem;color:var(--muted)">${h.range.replace("%", "")}</small>
        </div>
      `).join("")}
    </div>
  `;

  document.getElementById("analytics-items-tbody").innerHTML = (rep.items || []).map((it) => `
    <tr>
      <td><strong>Q${it.question_number}</strong></td>
      <td>${it.primary_choices.join(",")}</td>
      <td>${Math.round(it.facility_index * 100)}%</td>
      <td>${it.discrimination_27 !== null ? it.discrimination_27.toFixed(2) : "—"}</td>
      <td>${it.point_biserial !== null ? it.point_biserial.toFixed(2) : "—"}</td>
      <td><small>${Object.entries(it.distractors_all).map(([k, v]) => `${k}:${v}%`).join(" ")}</small></td>
      <td>${it.flags.map((f) => `<span class="badge ${f === 'CHECK_KEY' ? 'red' : 'amber'}">${f}</span>`).join(" ")}</td>
    </tr>
  `).join("");

  document.getElementById("analytics-tags-tbody").innerHTML = (rep.tag_mastery || []).map((t) => `
    <tr>
      <td><span class="badge blue">${t.tag}</span></td>
      <td>${t.question_count}</td>
      <td>
        <div class="row" style="gap:8px">
          <div class="bar-track" style="flex:1"><div class="bar-fill" style="width:${t.average_mastery_pct}%"></div></div>
          <strong>${t.average_mastery_pct}%</strong>
        </div>
      </td>
    </tr>
  `).join("");
}

function exportQuiz(fmt) {
  window.open(`${API}/quizzes/${state.activeQuizId}/export?format=${fmt}`, "_blank");
}

// --- Student Portal ---
async function submitPortal() {
  let answers = {};
  try {
    answers = JSON.parse(document.getElementById("portal-answers").value);
  } catch {
    return alert("Invalid JSON in answers field");
  }
  const resp = await fetch(`${API}/portal/submissions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      access_code: document.getElementById("portal-code").value,
      omr_student_id: document.getElementById("portal-omr-id").value,
      version_code: "A",
      answers,
    }),
  });
  const data = await resp.json();
  if (!resp.ok) {
    document.getElementById("portal-result").innerHTML = `<div class="badge red">${data.detail}</div>`;
    return;
  }
  document.getElementById("portal-result").innerHTML =
    `<div class="badge green">Submitted! Score for ${data.student_name}: ${data.raw_score}/${data.max_score} (${data.percentage}%)</div>`;
  await selectQuiz(state.activeQuizId);
}

refreshAll();

// --- Establishment (Apogée) PV Import / Rajout ---
state.establishment = null;

function pvStatus(msg, isError) {
  const el = document.getElementById("pv-import-status");
  el.innerHTML = `<span style="color:${isError ? "var(--red, #ef4444)" : "inherit"}">${msg}</span>`;
}

async function importEstablishment() {
  const fileInput = document.getElementById("pv-file");
  if (!fileInput.files.length) { pvStatus("Sélectionnez d'abord le PV Apogée (.xls).", true); return; }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  const rajoutFile = document.getElementById("pv-rajout-file").files[0];
  if (rajoutFile) fd.append("rajout_file", rajoutFile);
  const quizId = document.getElementById("pv-quiz-select").value;
  if (quizId) fd.append("quiz_id", quizId);
  fd.append("bareme", document.getElementById("pv-bareme").value || 20);
  fd.append("fill_note_finale", document.getElementById("pv-fill-valfin").checked);
  fd.append("module_name", document.getElementById("pv-module").value);
  fd.append("professeur", document.getElementById("pv-prof").value);
  pvStatus("Import en cours…");
  const resp = await fetch(`${API}/establishment/import`, { method: "POST", body: fd });
  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: "Import failed" }));
    pvStatus(`Erreur: ${err.detail}`, true);
    return;
  }
  state.establishment = await resp.json();
  pvStatus(`✅ Importé : ${state.establishment.rows.length} étudiants détectés.`);
  renderEstablishment();
}

function renderEstablishment() {
  const d = state.establishment;
  if (!d) return;
  const pvMeta = (d.metadata || {}).pv || {};
  const quizTitle = (state.quizzes.find((q) => q.id === d.quiz_id) || {}).title || "—";
  document.getElementById("pv-meta").innerHTML = `
    <div><strong>${d.file_name}</strong></div>
    ${pvMeta.code ? `<div>Code épreuve : <strong>${pvMeta.code}</strong></div>` : ""}
    ${pvMeta.diplome ? `<div>Filière : ${pvMeta.diplome}</div>` : ""}
    ${pvMeta.titre ? `<div>${pvMeta.titre}</div>` : ""}
    <div>Année ${pvMeta.annee || "?"} · Session ${pvMeta.session || "?"} (${d.quiz_id ? `quiz: ${quizTitle}` : "sans quiz"}) · Barème ${d.bareme}</div>
    ${pvMeta.export ? `<div>${pvMeta.export}</div>` : ""}
    <div>${pvMeta.n_students} étudiants dans le PV · ${d.has_rajout_template ? "fiche Rajouts liée ✅" : "fiche Rajouts générée automatiquement"}</div>`;

  const matched = d.rows.filter((r) => r.source === "pv" && r.matched_student_id && r.note);
  const unmatched = d.rows.filter((r) => r.source === "pv" && (!r.matched_student_id || !r.note));
  const rajouts = d.rows.filter((r) => r.source === "rajout");
  document.getElementById("pv-count").textContent = d.rows.length;
  document.getElementById("pv-summary").textContent =
    `${matched.length} matchés automatiquement · ${unmatched.length} non trouvées · ${rajouts.length} rajout(s)`;

  const noteCell = (r) =>
    `<input class="pv-note" data-row-id="${r.id}" value="${(r.note || "").replace(/"/g, "&quot;")}" style="width:90px" />`;
  document.getElementById("pv-matched-tbody").innerHTML = matched
    .map((r) => `<tr><td>${r.apogee}</td><td>${r.last_name}</td><td>${r.first_name}</td><td>${noteCell(r)}</td></tr>`)
    .join("");
  document.getElementById("pv-unmatched-tbody").innerHTML = unmatched
    .map((r) => `<tr><td>${r.apogee}</td><td>${r.last_name}</td><td>${r.first_name}</td><td>${noteCell(r)}</td></tr>`)
    .join("");
  document.getElementById("pv-rajout-tbody").innerHTML = rajouts
    .map(
      (r) =>
        `<tr><td>${r.apogee}</td><td>${r.last_name}</td><td>${r.first_name}</td><td>${noteCell(r)}</td>` +
        `<td><button class="btn secondary sm" onclick="deleteRajoutRow('${r.id}')">✕</button></td></tr>`
    )
    .join("");
}

async function savePvNotes() {
  const d = state.establishment;
  if (!d) return;
  const notes = Array.from(document.querySelectorAll(".pv-note"))
    .map((el) => ({ row_id: el.dataset.rowId, note: el.value.trim() || null }))
    .filter((n) => n.note !== null);
  const resp = await fetch(`${API}/establishment/${d.id}/notes`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ notes }),
  });
  if (!resp.ok) return alert("Erreur lors de l'enregistrement.");
  state.establishment = await resp.json();
  renderEstablishment();
  pvStatus("💾 Notes enregistrées.");
}

async function rematchEstablishment() {
  const d = state.establishment;
  if (!d) return;
  const resp = await fetch(`${API}/establishment/${d.id}/rematch`, { method: "POST" });
  if (!resp.ok) return alert("Erreur lors du re-matching.");
  state.establishment = await resp.json();
  renderEstablishment();
  pvStatus("🔄 Matching relancé — les notes des scans sont reprises (les notes saisies manuellement sont conservées).");
}

async function addRajoutRow() {
  const d = state.establishment;
  if (!d) return alert("Importez d'abord un PV.");
  const apogee = document.getElementById("rajout-apogee").value.trim();
  if (!apogee) return alert("Numéro Apogée requis.");
  const resp = await fetch(`${API}/establishment/${d.id}/rajout`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      apogee,
      last_name: document.getElementById("rajout-nom").value.trim(),
      first_name: document.getElementById("rajout-prenom").value.trim(),
      note: document.getElementById("rajout-note").value.trim() || null,
    }),
  });
  if (!resp.ok) return alert("Erreur lors de l'ajout.");
  state.establishment = await resp.json();
  ["rajout-apogee", "rajout-nom", "rajout-prenom", "rajout-note"].forEach((id) => (document.getElementById(id).value = ""));
  renderEstablishment();
}

async function deleteRajoutRow(rowId) {
  await fetch(`${API}/establishment/rows/${rowId}`, { method: "DELETE" });
  state.establishment = await fetch(`${API}/establishment/${state.establishment.id}`).then((r) => r.json());
  renderEstablishment();
}

function downloadPv() {
  if (!state.establishment) return alert("Importez d'abord un PV.");
  window.open(`${API}/establishment/${state.establishment.id}/export/pv`, "_blank");
}

function downloadRajout() {
  if (!state.establishment) return alert("Importez d'abord un PV.");
  window.open(`${API}/establishment/${state.establishment.id}/export/rajout`, "_blank");
}
