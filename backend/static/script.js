const API_URL = "http://127.0.0.1:8000/analyze";

function startAnalysis() {
  document.getElementById("videoInput").click();
}

document.getElementById("videoInput").addEventListener("change", async () => {
  const file = document.getElementById("videoInput").files[0];
  if (!file) return;

  document.getElementById("timeline-card").style.display = "block";
  updateTimeline(1);

  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(API_URL, {
    method: "POST",
    body: formData
  });

  const data = await response.json();
  updateTimeline(5);
  renderResults(data.result);
});

function updateTimeline(step) {
  const progress = (step / 5) * 100;
  document.getElementById("timeline-progress").style.width = progress + "%";

  for (let i = 1; i <= 5; i++) {
    const el = document.getElementById("step-" + i);
    if (i < step) el.className = "timeline-step completed";
    else if (i === step) el.className = "timeline-step active";
    else el.className = "timeline-step";
  }
}

function renderResults(result) {
  document.getElementById("final-verdict").style.display = "block";
  document.getElementById("results-grid").style.display = "grid";

  const authenticity = (100 - result.deepfake_analysis.avg_score * 100).toFixed(1);
  document.getElementById("confidence-value").innerText = authenticity + "%";
  document.getElementById("confidence-fill").style.width = authenticity + "%";
  document.getElementById("visual-verdict-text").innerText =
    result.deepfake_analysis.verdict;

  document.getElementById("verdict-badge").innerText =
    result.deepfake_analysis.verdict;

  const container = document.getElementById("claims-container");
  container.innerHTML = "";

  result.semantic_verification.forEach(c => {
    const div = document.createElement("div");
    div.className = "claim-item";
    div.innerHTML = `
      <p><strong>${c.claim}</strong></p>
      <p>Verdict: ${c.verdict} (confidence: ${c.confidence})</p>
      <a href="${c.supporting_source.url}" target="_blank">Evidence</a>
    `;
    container.appendChild(div);
  });
}
