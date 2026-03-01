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
  renderResults(data.result, data.video_id);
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

function renderResults(result, videoId) {
  document.getElementById("final-verdict").style.display = "block";
  document.getElementById("results-grid").style.display = "grid";

  // --- UNIFIED INTEGRITY REPORT ---
  const integrity = result.video_integrity_report;

  const scoreEl = document.getElementById("trust-score-value");
  scoreEl.innerText = integrity.trust_score_percent + "%";

  if (integrity.trust_score_percent >= 70) scoreEl.style.color = "#4CAF50";
  else if (integrity.trust_score_percent >= 40) scoreEl.style.color = "#FF9800";
  else scoreEl.style.color = "#F44336";

  document.getElementById("verdict-badge").innerText = integrity.primary_verdict;
  document.getElementById("final-description").innerText = integrity.short_summary;

  const authenticity = (100 - result.deepfake_analysis.avg_score * 100).toFixed(1);
  document.getElementById("confidence-value").innerText = authenticity + "% Authentic";
  document.getElementById("confidence-fill").style.width = authenticity + "%";
  document.getElementById("visual-verdict-text").innerText = `Model Verdict: ${result.deepfake_analysis.verdict}`;

  // --- FACTUAL CLAIMS ---
  const container = document.getElementById("claims-container");
  container.innerHTML = "";

  result.semantic_verification.forEach(c => {
    const div = document.createElement("div");
    div.className = "claim-item";
    div.innerHTML = `
      <p><strong>${c.claim}</strong></p>
      <p>Verdict: <span style="font-weight:bold; color:${c.verdict === 'TRUE' ? '#4CAF50' : c.verdict === 'UNVERIFIED' ? '#FF9800' : '#F44336'}">${c.verdict}</span> (Confidence: ${c.confidence})</p>
      ${c.supporting_source && c.supporting_source.url ? `<a href="${c.supporting_source.url}" target="_blank">View Evidence</a>` : ''}
    `;
    container.appendChild(div);
  });
}
