const textTab = document.getElementById("textTab");
const fileTab = document.getElementById("fileTab");
const textPanel = document.getElementById("textPanel");
const filePanel = document.getElementById("filePanel");
const resultBox = document.getElementById("resultBox");
const resultContent = document.getElementById("resultContent");

function switchTab(mode) {
  if (mode === "text") {
    textTab.classList.add("active");
    fileTab.classList.remove("active");
    textPanel.classList.add("active");
    filePanel.classList.remove("active");
  } else {
    fileTab.classList.add("active");
    textTab.classList.remove("active");
    filePanel.classList.add("active");
    textPanel.classList.remove("active");
  }
  resultBox.classList.add("hidden");
}

textTab.addEventListener("click", () => switchTab("text"));
fileTab.addEventListener("click", () => switchTab("file"));

document.getElementById("loadSample").addEventListener("click", () => {
  document.getElementById("smilesInput").value = "CC(=O)OC1=CC=CC=C1C(=O)O";
  document.getElementById("proteinInput").value = "MKTIIALSYIFCLVFADYKDDDDKGLVPRGSHMSRQLERLGLEEVQAPILSRGDQRG";
});

function showError(message) {
  resultBox.classList.remove("hidden");
  resultContent.innerHTML = `<div class="metric"><div class="name">Error</div><div class="value" style="color:#dc2626;font-size:16px;line-height:1.5;">${message}</div></div>`;
}

function renderSingleResult(r) {
  resultBox.classList.remove("hidden");
  const labelClass = r.label === 1 ? "green" : "blue";
  resultContent.innerHTML = `
    <div class="metric-grid">
      <div class="metric"><div class="name">XGBoost Probability</div><div class="value">${r.p_xgb.toFixed(4)}</div></div>
      <div class="metric"><div class="name">LightGBM Probability</div><div class="value">${r.p_lgb.toFixed(4)}</div></div>
      <div class="metric"><div class="name">Ensemble Probability</div><div class="value blue">${r.p_ensemble.toFixed(4)}</div></div>
      <div class="metric"><div class="name">Predicted Label</div><div class="value ${labelClass}">${r.label}</div></div>
    </div>
  `;
}

function renderFileResult(r) {
  resultBox.classList.remove("hidden");
  resultContent.innerHTML = `
    <div class="metric-grid">
      <div class="metric"><div class="name">Rows</div><div class="value">${r.rows}</div></div>
      <div class="metric"><div class="name">Predicted Positive</div><div class="value green">${r.positive}</div></div>
      <div class="metric"><div class="name">Predicted Negative</div><div class="value blue">${r.negative}</div></div>
      <div class="metric"><div class="name">Result File</div><div class="value" style="font-size:15px;word-break:break-all;">${r.file_name}</div></div>
    </div>
    <a class="download-link" href="/download/${r.file_name}">Download prediction CSV</a>
  `;
}

document.getElementById("submitText").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  const smiles = document.getElementById("smilesInput").value.trim();
  const protein = document.getElementById("proteinInput").value.trim();
  if (!smiles || !protein) {
    showError("Please input both SMILES and protein sequence.");
    return;
  }
  btn.disabled = true;
  btn.textContent = "Predicting...";
  try {
    const res = await fetch("/api/predict_text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles, protein }),
    });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Prediction failed.");
    renderSingleResult(data.result);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit";
  }
});

document.getElementById("submitFile").addEventListener("click", async (e) => {
  const fileInput = document.getElementById("csvFile");
  if (!fileInput.files.length) {
    showError("Please choose a CSV file first.");
    return;
  }
  const btn = e.currentTarget;
  btn.disabled = true;
  btn.textContent = "Predicting...";
  try {
    const form = new FormData();
    form.append("file", fileInput.files[0]);
    const res = await fetch("/api/predict_csv", { method: "POST", body: form });
    const data = await res.json();
    if (!data.ok) throw new Error(data.error || "Batch prediction failed.");
    renderFileResult(data.result);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit";
  }
});
