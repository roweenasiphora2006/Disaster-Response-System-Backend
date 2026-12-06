const eventSelect = document.querySelector("#event-select");
const analyseButton = document.querySelector("#analyse-button");
const statusMessage = document.querySelector("#status-message");
const results = document.querySelector("#results");

const numberFormat = new Intl.NumberFormat();

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function setStatus(message, kind = "") {
  statusMessage.textContent = message;
  statusMessage.className = `status-message ${kind}`.trim();
}

async function loadEvents() {
  try {
    const response = await fetch("/api/events");
    if (!response.ok) throw new Error(`Could not load events (${response.status}).`);
    const payload = await response.json();
    eventSelect.replaceChildren(new Option("Choose a disaster event…", ""));
    for (const event of payload.events) {
      eventSelect.add(new Option(event.name, event.id));
    }
    eventSelect.disabled = false;
    analyseButton.disabled = true;
    if (!payload.events.length) {
      setStatus("No disaster assessments are currently available.", "warning");
    }
  } catch (error) {
    setStatus(error.message, "error");
  }
}

function formatDate(source) {
  const date = source?.acquisition_date;
  if (!date) return "Not recorded";
  return date.slice(0, 10);
}

function metaCell(label, value) {
  return `<div class="meta-item"><strong>${escapeHtml(label)}</strong>${escapeHtml(value || "Not recorded")}</div>`;
}

function patchCard(patch) {
  const acquisition = patch.acquisition || {};
  const loc = patch.localization || {};
  const links = [
    ["Damage GeoTIFF", patch.damage_map_tif_url],
    ["Localization mask GeoTIFF", patch.localization_mask_url],
    ["Run summary", `/files/${patch.output_dir}/run_summary.json`],
    ["Acquisition metadata", `/files/${patch.output_dir}/acquisition_metadata.json`],
    ["Execution log", `/files/${patch.output_dir}/execution.log`],
  ];
  const validLinks = links.filter(([, href]) => href);
  return `
    <article class="patch-panel">
      <div class="panel-heading patch-title">
        <code>${escapeHtml(patch.uid)}</code>
        <span class="tier-pill">${escapeHtml(patch.event_split || "split unknown")} · ${escapeHtml(patch.tier || "tier unknown")}</span>
      </div>
      <div class="patch-map-wrap"><img class="patch-map" src="${escapeHtml(patch.damage_map_url)}" alt="Predicted damage map for ${escapeHtml(patch.uid)}"></div>
      <div class="legend">
        <span class="legend-item"><i class="swatch background"></i>Background</span>
        <span class="legend-item"><i class="swatch intact"></i>Intact buildings</span>
        <span class="legend-item"><i class="swatch damaged"></i>Damaged buildings</span>
      </div>
      <div class="patch-stats">
        <div class="patch-stat">Background<strong>${numberFormat.format(patch.pixel_counts.background)}</strong></div>
        <div class="patch-stat">Intact<strong>${numberFormat.format(patch.pixel_counts.intact)}</strong></div>
        <div class="patch-stat">Damaged<strong>${numberFormat.format(patch.pixel_counts.damaged)}</strong></div>
      </div>
      <div class="supporting-visuals">
        <figure class="support-figure">
          <img src="${escapeHtml(patch.localization_mask_png_url || patch.localization_mask_url)}" alt="Building localization mask for ${escapeHtml(patch.uid)}">
          <figcaption>Building localization mask · ${numberFormat.format(loc.building_pixels || 0)} pixels</figcaption>
        </figure>
        <figure class="support-figure">
          <img src="${escapeHtml(patch.localization_probability_url)}" alt="Localization probability visualization for ${escapeHtml(patch.uid)}">
          <figcaption>Localization probability · max ${Number(loc.maximum_probability || 0).toFixed(3)}</figcaption>
        </figure>
      </div>
      <details class="patch-meta">
        <summary>Acquisition details</summary>
        <div class="meta-grid">
          ${metaCell("Sentinel-1 · pre", `${formatDate(acquisition.s1_pre)} · orbit ${acquisition.s1_pre?.orbit ?? "unknown"} ${acquisition.s1_pre?.direction || ""}`)}
          ${metaCell("Sentinel-1 · post", `${formatDate(acquisition.s1_post)} · orbit ${acquisition.s1_post?.orbit ?? "unknown"} ${acquisition.s1_post?.direction || ""}`)}
          ${metaCell("Sentinel-2 · pre", `${formatDate(acquisition.s2_pre)} · cloud score ${acquisition.s2_pre?.cloud_score ?? "unknown"} · tile ${acquisition.s2_pre?.tile_id || "unknown"}`)}
          ${metaCell("Sentinel-2 · post", `${formatDate(acquisition.s2_post)} · cloud score ${acquisition.s2_post?.cloud_score ?? "unknown"} · tile ${acquisition.s2_post?.tile_id || "unknown"}`)}
          ${metaCell("Inference runtime", patch.runtime_seconds == null ? "Not recorded" : `${Number(patch.runtime_seconds).toFixed(2)} seconds`)}
        </div>
      </details>
      <nav class="patch-links" aria-label="Patch files">
        ${validLinks.map(([label, href]) => `<a href="${escapeHtml(href)}" target="_blank" rel="noopener">${escapeHtml(label)}</a>`).join("")}
      </nav>
    </article>`;
}

function renderAssessment(data) {
  const first = data.results[0];
  if (!first) {
    results.innerHTML = `
      <section class="map-panel">
        <div class="panel-heading"><h3>No assessment results available</h3></div>
        <div style="padding:20px;color:#526b7a;font-size:13px">
          ${data.patches_found
            ? `No assessment results are available for ${escapeHtml(data.event_name)}.`
            : "No patches were found for this disaster."}
        </div>
      </section>`;
  } else {
    results.innerHTML = `
      <div class="results-heading">
        <div><h2>${escapeHtml(data.event_name)} assessment</h2><p>${numberFormat.format(data.processed_count)} patch assessments</p></div>
      </div>
      <section class="overview">
        <article class="map-panel">
          <div class="panel-heading"><h3>Damage prediction map</h3><span>${escapeHtml(first.uid)}</span></div>
          <div class="main-map-wrap"><img class="main-map" src="${escapeHtml(first.damage_map_url)}" alt="Predicted damage map for ${escapeHtml(first.uid)}"></div>
          <div class="legend">
            <span class="legend-item"><i class="swatch background"></i>Background</span>
            <span class="legend-item"><i class="swatch intact"></i>Intact buildings</span>
            <span class="legend-item"><i class="swatch damaged"></i>Damaged buildings</span>
          </div>
        </article>
        <aside class="stats-panel">
          <h3>Combined predicted pixels</h3>
          <div class="stat-row"><span class="stat-label"><i class="swatch background"></i>Background</span><span class="stat-value">${numberFormat.format(data.combined_pixel_counts.background)}</span></div>
          <div class="stat-row"><span class="stat-label"><i class="swatch intact"></i>Intact buildings</span><span class="stat-value">${numberFormat.format(data.combined_pixel_counts.intact)}</span></div>
          <div class="stat-row"><span class="stat-label"><i class="swatch damaged"></i>Damaged buildings</span><span class="stat-value">${numberFormat.format(data.combined_pixel_counts.damaged)}</span></div>
          ${data.combined_pixel_counts.masked ? `<div class="stat-row"><span class="stat-label">Masked / NoData</span><span class="stat-value">${numberFormat.format(data.combined_pixel_counts.masked)}</span></div>` : ""}
          <p class="stat-total">Across ${numberFormat.format(data.processed_count)} processed patch${data.processed_count === 1 ? "" : "es"}. Totals are pixels, not buildings.</p>
          <div class="notice">${escapeHtml(data.accuracy_notice)}</div>
        </aside>
      </section>
      <h3 class="patches-title">Individual patch results</h3>
      <section class="patch-grid">${data.results.map(patchCard).join("")}</section>`;
  }

}

async function analyseSelectedEvent() {
  const eventId = eventSelect.value;
  if (!eventId) {
    setStatus("Select a disaster event before starting the assessment.", "warning");
    return;
  }
  analyseButton.disabled = true;
  eventSelect.disabled = true;
  results.replaceChildren();
  setStatus("Preparing disaster assessment…");
  try {
    const response = await fetch("/api/analyse", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event_id: eventId }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || `Assessment request failed (${response.status}).`);
    renderAssessment(payload);
    setStatus(
      `${payload.event_name}: ${numberFormat.format(payload.processed_count)} patch assessments displayed.`,
      payload.processed_count ? "" : "warning",
    );
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    analyseButton.disabled = false;
    eventSelect.disabled = false;
  }
}

analyseButton.addEventListener("click", analyseSelectedEvent);
eventSelect.addEventListener("change", () => {
  results.replaceChildren();
  analyseButton.disabled = !eventSelect.value;
  setStatus("");
});
loadEvents();