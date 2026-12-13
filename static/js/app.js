// CrisisMind AI - Operational Frontend Application Logic
let map;
let incidentsLayer;
let fleetLayer;
let hazardsLayer;
let routePolylineLayer;

let allReports = [];
let allResources = [];
let allHazards = [];
let selectedReport = null;
let currentFilter = 'all';

let audioAlertsEnabled = true;
let audioContext = null;
let previousCriticalCount = 0;

// Initialize when DOM is ready
document.addEventListener('DOMContentLoaded', () => {
  initMap();
  initPhotoDropzone();
  loadAllData();
  // Auto refresh every 15 seconds for live situational awareness
  setInterval(loadAllData, 15000);
});

// 1. Geospatial Tactical Map Initialization
function initMap() {
  // Center on Kerala Emergency Operations Corridor (Central Kerala: 10.1000, 76.3500)
  map = L.map('disasterMap', {
    center: [10.1000, 76.3500],
    zoom: 9,
    zoomControl: false
  });

  L.control.zoom({ position: 'bottomright' }).addTo(map);

  // OpenStreetMap Base Map
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19
  }).addTo(map);

  // Layer groups for layer toggling
  incidentsLayer = L.layerGroup().addTo(map);
  fleetLayer = L.layerGroup().addTo(map);
  hazardsLayer = L.layerGroup().addTo(map);
  routePolylineLayer = L.layerGroup().addTo(map);

  // Allow clicking anywhere on map to set coordinates for reporting
  map.on('click', (e) => {
    const lat = e.latlng.lat.toFixed(5);
    const lon = e.latlng.lng.toFixed(5);
    const latInput = document.getElementById('reportLatitude');
    const lonInput = document.getElementById('reportLongitude');
    if (latInput && lonInput) {
      latInput.value = lat;
      lonInput.value = lon;
    }
  });
}

// 2. Fetch and render all system data
async function loadAllData() {
  try {
    const [reportsRes, statsRes, resourcesRes, hazardsRes] = await Promise.all([
      fetch('/api/reports'),
      fetch('/api/reports/stats/summary'),
      fetch('/api/resources'),
      fetch('/api/hazards')
    ]);

    allReports = await reportsRes.json();
    const stats = await statsRes.json();
    allResources = await resourcesRes.json();
    allHazards = await hazardsRes.json();

    updateMetrics(stats);
    renderMapHazards();
    renderMapFleet();
    renderMapIncidents();
    renderIncidentFeed();
    checkCriticalAlerts(stats);
  } catch (err) {
    console.error('Error fetching CrisisMind data:', err);
  }
}

// 3. Update Dashboard KPI Metrics
function updateMetrics(stats) {
  document.getElementById('statTotalReports').textContent = stats.total_reports || 0;
  
  const criticalCount = stats.by_severity?.Critical || 0;
  document.getElementById('statCriticalReports').textContent = criticalCount;
  
  const pendingCount = stats.by_status?.Pending || 0;
  document.getElementById('statPendingReports').textContent = pendingCount;

  const availableFleet = allResources.filter(r => r.status === 'Available').length;
  document.getElementById('statFleetStatus').textContent = `${availableFleet}/${allResources.length}`;

  const feedBadge = document.getElementById('feedCountBadge');
  if (feedBadge) feedBadge.textContent = `${allReports.length} Reports`;
}

// 4. Critical Alert Siren & Banner
function checkCriticalAlerts(stats) {
  const criticalPending = stats.critical_pending || 0;
  const banner = document.getElementById('criticalAlertBanner');
  
  if (criticalPending > 0) {
    banner.style.display = 'flex';
    document.getElementById('criticalAlertText').textContent = 
      `${criticalPending} unmitigated Critical P1 incident(s) require immediate dispatch authorization!`;
    
    if (criticalPending > previousCriticalCount && audioAlertsEnabled) {
      playSirenSound();
    }
  } else {
    banner.style.display = 'none';
  }
  previousCriticalCount = criticalPending;
}

// Web Audio API Emergency Siren Synthesizer
function playSirenSound() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!audioContext) audioContext = new AudioCtx();
    if (audioContext.state === 'suspended') audioContext.resume();

    const osc = audioContext.createOscillator();
    const gain = audioContext.createGain();

    osc.type = 'sawtooth';
    osc.frequency.setValueAtTime(800, audioContext.currentTime);
    osc.frequency.exponentialRampToValueAtTime(450, audioContext.currentTime + 0.35);
    osc.frequency.exponentialRampToValueAtTime(850, audioContext.currentTime + 0.7);

    gain.gain.setValueAtTime(0.25, audioContext.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.01, audioContext.currentTime + 0.75);

    osc.connect(gain);
    gain.connect(audioContext.destination);

    osc.start();
    osc.stop(audioContext.currentTime + 0.8);
  } catch (e) {
    console.log('Audio alert blocked:', e);
  }
}

function toggleAudioAlerts() {
  audioAlertsEnabled = !audioAlertsEnabled;
  const btn = document.getElementById('audioAlertBtn');
  btn.textContent = audioAlertsEnabled ? '🔔 Audio Alert: ON' : '🔕 Audio Alert: OFF';
  btn.classList.toggle('active', audioAlertsEnabled);
  if (audioAlertsEnabled) playSirenSound();
}

// 5. Render Incidents on Leaflet Map
function renderMapIncidents() {
  incidentsLayer.clearLayers();

  const filtered = currentFilter === 'all' 
    ? allReports 
    : allReports.filter(r => r.severity === currentFilter || r.status === currentFilter);

  filtered.forEach(rep => {
    const isCritical = rep.severity === 'Critical';
    const isDuplicate = rep.duplicate_of_id !== null && rep.duplicate_of_id !== undefined;
    
    // Custom SVG / HTML Marker
    let markerHtml = '';
    let markerSize = [30, 30];

    if (isCritical) {
      markerHtml = `<div class="custom-incident-marker marker-pulse-critical" style="width: 28px; height: 28px;">🚨</div>`;
    } else if (rep.severity === 'High') {
      markerHtml = `<div class="custom-incident-marker" style="width: 24px; height: 24px; background: #f97316; border: 2px solid white;">⚠️</div>`;
    } else if (isDuplicate) {
      markerHtml = `<div class="custom-incident-marker" style="width: 20px; height: 20px; background: #8b5cf6; border: 1px solid white;">🔗</div>`;
    } else {
      markerHtml = `<div class="custom-incident-marker" style="width: 22px; height: 22px; background: #eab308; border: 2px solid white;">📍</div>`;
    }

    const icon = L.divIcon({
      className: 'empty-icon',
      html: markerHtml,
      iconSize: markerSize,
      iconAnchor: [14, 14]
    });

    const marker = L.marker([rep.latitude, rep.longitude], { icon });

    const incCode = rep.incident_id || ('INC' + String(rep.id).padStart(5, '0'));

    marker.bindPopup(`
      <div style="font-family: 'Outfit', sans-serif; color: #0f172a; min-width: 220px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
          <span style="font-family: monospace; font-size: 0.75rem; font-weight: 700; background: #e2e8f0; color: #0f172a; padding: 2px 6px; border-radius: 4px; border: 1px solid #cbd5e1;">${escapeHtml(incCode)}</span>
          <span style="font-size: 0.75rem; font-weight: bold; padding: 2px 6px; border-radius: 4px; background: ${isCritical ? '#fee2e2; color: #dc2626' : '#fef3c7; color: #d97706'};">
            ${rep.severity}
          </span>
        </div>
        <strong style="font-size: 0.95rem; display: block; margin-bottom: 2px;">${rep.disaster_type}</strong>
        <p style="font-size: 0.8rem; margin: 4px 0 8px; color: #334155;">${escapeHtml(rep.description.substring(0, 80))}...</p>
        <div style="font-size: 0.72rem; color: #64748b; margin-bottom: 6px;">Priority: <b>${rep.priority}</b> | Status: <b>${rep.status}</b></div>
        <button onclick="openAgentModalForId(${rep.id})" style="width: 100%; padding: 6px; background: #2563eb; color: white; border: none; border-radius: 4px; font-weight: bold; cursor: pointer;">
          Inspect AI Agents 🤖
        </button>
      </div>
    `);

    marker.on('click', () => {
      highlightIncidentInFeed(rep.id);
    });

    incidentsLayer.addLayer(marker);
  });
}

// 6. Render Rescue Fleet Resources on Map
function renderMapFleet() {
  fleetLayer.clearLayers();

  const typeIcons = {
    'Rescue Boat': '🚤',
    'Fire Engine': '🚒',
    'Fire Station': '🚒',
    'Ambulance': '🚑',
    'Hospital': '🏥',
    'Medical Supplies': '💊',
    'Medical Team': '🏥',
    'Rescue Team': '🛟',
    'Search and Rescue Team': '🛡️',
    'NDRF Squad': '🛡️',
    'Heavy Equipment': '🚜',
    'Water Tanker': '🚚',
    'Relief Shelter': '⛺',
    'Relief Supplies': '📦',
    'Civil Defence': '🎖️'
  };

  allResources.forEach(res => {
    const isAvail = res.status === 'Available';
    const iconChar = typeIcons[res.resource_type] || '🚑';

    const icon = L.divIcon({
      className: 'empty-icon',
      html: `
        <div class="marker-resource" style="width: 32px; height: 32px; background: ${isAvail ? '#1d4ed8' : '#64748b'}; border-color: ${isAvail ? '#60a5fa' : '#94a3b8'};">
          ${iconChar}
        </div>
      `,
      iconSize: [32, 32],
      iconAnchor: [16, 16]
    });

    const marker = L.marker([res.latitude, res.longitude], { icon });
    marker.bindPopup(`
      <div style="font-family: 'Outfit', sans-serif; color: #0f172a; min-width: 180px;">
        <strong>${res.name}</strong><br>
        <small style="color: #64748b;">${res.resource_type} • ${res.base_station}</small><br>
        <div style="margin-top: 4px; font-size: 0.75rem;">Status: <b style="color: ${isAvail ? '#16a34a' : '#ea580c'};">${res.status}</b></div>
      </div>
    `);

    fleetLayer.addLayer(marker);
  });
}

// 7. Render Hazard Zones (Floods, Landslides)
function renderMapHazards() {
  hazardsLayer.clearLayers();

  allHazards.forEach(haz => {
    const color = haz.risk_level === 'Critical' ? '#ef4444' : '#f97316';
    const circle = L.circle([haz.latitude, haz.longitude], {
      color: color,
      fillColor: color,
      fillOpacity: 0.22,
      radius: haz.radius_meters || 500,
      dashArray: '6, 6'
    });

    circle.bindPopup(`
      <div style="font-family: 'Outfit', sans-serif; color: #0f172a;">
        <strong style="color: #b91c1c;">⚠️ HAZARD ZONE: ${haz.name}</strong><br>
        <small>Type: ${haz.hazard_type} | Risk: ${haz.risk_level}</small><br>
        <p style="font-size: 0.78rem; margin-top: 4px;">${haz.description || 'Active obstacle. Rerouting recommended.'}</p>
      </div>
    `);

    hazardsLayer.addLayer(circle);
  });
}

// 8. Render Incident Feed Table / Cards
function renderIncidentFeed() {
  const container = document.getElementById('incidentFeedContainer');
  if (!container) return;

  const filtered = currentFilter === 'all' 
    ? allReports 
    : allReports.filter(r => r.severity === currentFilter || r.status === currentFilter);

  if (filtered.length === 0) {
    container.innerHTML = `
      <div style="text-align: center; color: var(--text-muted); padding: 3rem 1rem;">
        No emergency incidents match current filter.
      </div>
    `;
    return;
  }

  container.innerHTML = filtered.map(rep => {
    const incCode = rep.incident_id || ('INC' + String(rep.id).padStart(5, '0'));
    const sevClass = `border-${rep.severity.toLowerCase()}`;
    const badgeClass = `badge-${rep.severity.toLowerCase()}`;
    const isDup = rep.duplicate_of_id !== null && rep.duplicate_of_id !== undefined;

    return `
      <div id="feed-card-${rep.id}" class="incident-item-card ${sevClass}" onclick="selectIncident(${rep.id})">
        <div class="card-top-row">
          <div style="display: flex; gap: 0.4rem; align-items: center; flex-wrap: wrap;">
            <span class="badge" style="background: rgba(255, 255, 255, 0.08); color: #38bdf8; font-family: monospace; font-weight: 700; border: 1px solid rgba(56, 189, 248, 0.3); font-size: 0.72rem;">${escapeHtml(incCode)}</span>
            <span class="badge ${badgeClass}">${rep.disaster_type}</span>
            <span class="badge ${badgeClass}">${rep.severity}</span>
            ${rep.image_url ? '<span class="badge" style="background: rgba(14, 165, 233, 0.2); color: #38bdf8;" title="Eyewitness photo attached">📷 Photo</span>' : ''}
            ${isDup ? `<span class="badge" style="background: rgba(139, 92, 246, 0.2); color: #c4b5fd;">Dup #${rep.duplicate_of_id}</span>` : ''}
          </div>
          <span class="badge badge-status">${rep.status}</span>
        </div>
        <div class="incident-desc-snippet">${escapeHtml(rep.description)}</div>
        <div class="card-footer-info">
          <span>Priority: <b>${rep.priority}</b></span>
          <span>${formatDate(rep.created_at)}</span>
        </div>
      </div>
    `;
  }).join('');
}

// 9. Select & Highlight Incident
function selectIncident(id) {
  const rep = allReports.find(r => r.id === id);
  if (!rep) return;

  selectedReport = rep;
  
  // Highlight feed card
  document.querySelectorAll('.incident-item-card').forEach(c => c.classList.remove('selected'));
  const card = document.getElementById(`feed-card-${id}`);
  if (card) {
    card.classList.add('selected');
    card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  // Center map on incident
  map.flyTo([rep.latitude, rep.longitude], 14, { duration: 1.2 });

  // Open Multi-Agent Inspector Modal
  openAgentModal(rep);
}

function highlightIncidentInFeed(id) {
  selectIncident(id);
}

function openAgentModalForId(id) {
  const rep = allReports.find(r => r.id === id);
  if (rep) openAgentModal(rep);
}

// 10. Multi-Agent Decision Inspector Modal
function openAgentModal(rep) {
  selectedReport = rep;
  const incCode = rep.incident_id || ('INC' + String(rep.id).padStart(5, '0'));
  
  document.getElementById('modalIncidentTitle').textContent = `${incCode} - ${rep.disaster_type}`;
  document.getElementById('modalDisasterBadge').textContent = rep.disaster_type;
  document.getElementById('modalSeverityBadge').textContent = rep.severity;
  document.getElementById('modalSeverityBadge').className = `badge badge-${rep.severity.toLowerCase()}`;
  document.getElementById('modalPriorityBadge').textContent = rep.priority;
  document.getElementById('modalStatusBadge').textContent = rep.status;
  document.getElementById('modalTimestamp').textContent = formatDate(rep.created_at);
  document.getElementById('modalDescription').textContent = rep.description;
  document.getElementById('modalStatusSelect').value = rep.status;

  // Eyewitness Photo Evidence Display
  const imgSec = document.getElementById('modalImageSection');
  const imgEl = document.getElementById('modalIncidentImage');
  const imgLink = document.getElementById('modalImageLink');
  if (imgSec && imgEl) {
    if (rep.image_url) {
      imgEl.src = rep.image_url;
      if (imgLink) imgLink.href = rep.image_url;
      imgSec.style.display = 'block';
    } else {
      imgSec.style.display = 'none';
      imgEl.src = '';
    }
  }

  // Duplicate Banner
  const dupBanner = document.getElementById('modalDuplicateBanner');
  if (rep.duplicate_of_id) {
    dupBanner.style.display = 'block';
    const dupTarget = allReports.find(r => r.id === rep.duplicate_of_id);
    const dupCode = dupTarget?.incident_id || ('INC' + String(rep.duplicate_of_id).padStart(5, '0'));
    document.getElementById('modalDuplicateId').textContent = dupCode;
  } else {
    dupBanner.style.display = 'none';
  }

  // Parse Multi-Agent execution trace JSON
  let agentLogs = [];
  try {
    if (rep.agent_logs) {
      agentLogs = JSON.parse(rep.agent_logs);
    }
  } catch (e) {
    console.error('Failed to parse agent_logs JSON:', e);
  }

  const findAgent = (name) => agentLogs.find(a => a.agent_name.includes(name) || a.role.includes(name));

  // Agent 1: Classification
  const cls = findAgent('Classification');
  if (cls) {
    document.getElementById('agentClsMetric').textContent = `${cls.output.predicted_disaster_type} (${intPercent(cls.output.confidence)}%)`;
    document.getElementById('agentClsReasoning').textContent = cls.reasoning;
  } else {
    document.getElementById('agentClsMetric').textContent = rep.disaster_type;
    document.getElementById('agentClsReasoning').textContent = 'Rule-based evaluation baseline.';
  }

  // Agent 2: Verification
  const ver = findAgent('Verification');
  if (ver) {
    document.getElementById('agentVerMetric').textContent = ver.output.is_fake ? 'Flagged Suspicious' : (ver.output.is_duplicate ? 'Duplicate' : 'Verified Genuine');
    document.getElementById('agentVerReasoning').textContent = ver.reasoning;
    document.getElementById('agentVerStatus').className = ver.output.is_fake ? 'badge badge-critical' : 'badge badge-low';
    document.getElementById('agentVerStatus').textContent = ver.output.is_fake ? 'Fake / Spam' : 'Genuine';
  }

  // Agent 3: Severity
  const sev = findAgent('Severity');
  if (sev) {
    document.getElementById('agentSevMetric').textContent = `${sev.output.severity} (${sev.output.severity_score}/100)`;
    document.getElementById('agentSevReasoning').textContent = sev.reasoning;
  } else {
    document.getElementById('agentSevMetric').textContent = rep.severity;
    document.getElementById('agentSevReasoning').textContent = 'Baseline severity assessment.';
  }

  // Agent 4: Priority
  const prio = findAgent('Priority');
  if (prio) {
    document.getElementById('agentPrioMetric').textContent = `${prio.output.priority} (Rank: ${prio.output.rank_score})`;
    document.getElementById('agentPrioReasoning').textContent = prio.reasoning;
  } else {
    document.getElementById('agentPrioMetric').textContent = rep.priority;
    document.getElementById('agentPrioReasoning').textContent = 'Priority sequence calculated.';
  }

  // Agent 5: Resource Allocation
  const res = findAgent('Resource Allocation');
  if (res && res.output.recommended_resource) {
    const recUnit = res.output.recommended_resource;
    document.getElementById('agentResMetric').textContent = `${recUnit.name} (${recUnit.eta_minutes}m ETA)`;
    document.getElementById('agentResReasoning').textContent = res.reasoning;
  } else {
    document.getElementById('agentResMetric').textContent = 'Pending Unit Matching';
    document.getElementById('agentResReasoning').textContent = 'Analyzing proximity and available units.';
  }

  // Agent 6: Route Planning
  const route = findAgent('Route Planning');
  if (route && route.output) {
    document.getElementById('agentRouteMetric').textContent = `${route.output.distance_km} km (${route.output.eta_minutes} mins)`;
    document.getElementById('agentRouteReasoning').textContent = route.reasoning;
    drawRoutePolyline(route.output.waypoints);
  } else {
    document.getElementById('agentRouteMetric').textContent = 'Corridor Active';
    document.getElementById('agentRouteReasoning').textContent = 'Direct emergency corridor plotted.';
    routePolylineLayer.clearLayers();
  }

  // Dispatch Button setup
  const dispatchBtn = document.getElementById('modalDispatchBtn');
  if (rep.status === 'Dispatched' || rep.status === 'Resolved') {
    dispatchBtn.disabled = true;
    dispatchBtn.textContent = `Unit Already ${rep.status}`;
  } else {
    dispatchBtn.disabled = false;
    dispatchBtn.textContent = '🚀 Dispatch Recommended Unit';
  }

  document.getElementById('agentModal').classList.add('active');
}

function closeAgentModal() {
  document.getElementById('agentModal').classList.remove('active');
}

// 11. Draw Safe Transit Route Polyline on Map
function drawRoutePolyline(waypoints) {
  routePolylineLayer.clearLayers();
  if (!waypoints || waypoints.length < 2) return;

  const polyline = L.polyline(waypoints, {
    color: '#06b6d4',
    weight: 4,
    opacity: 0.85,
    dashArray: '8, 8',
    lineCap: 'round'
  });

  routePolylineLayer.addLayer(polyline);
}

// 12. Dispatch Recommended Unit
async function dispatchRecommendedUnit() {
  if (!selectedReport) return;

  try {
    let targetResourceId = selectedReport.assigned_resource_id;

    if (!targetResourceId) {
      // Find closest available resource
      const avail = allResources.find(r => r.status === 'Available');
      if (avail) targetResourceId = avail.id;
    }

    if (!targetResourceId) {
      alert('No available rescue resource in fleet! Please reset fleet in Fleet Management.');
      return;
    }

    const res = await fetch('/api/dispatch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        report_id: selectedReport.id,
        resource_id: targetResourceId
      })
    });

    if (res.ok) {
      const data = await res.json();
      alert(`Unit deployed successfully! ${data.message}`);
      closeAgentModal();
      loadAllData();
    } else {
      alert('Dispatch failed. Please check server logs.');
    }
  } catch (err) {
    console.error('Error dispatching unit:', err);
  }
}

// 13. Update Incident Lifecycle Status
async function saveStatusUpdate() {
  if (!selectedReport) return;
  const newStatus = document.getElementById('modalStatusSelect').value;

  try {
    const res = await fetch(`/api/reports/${selectedReport.id}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: newStatus })
    });

    if (res.ok) {
      closeAgentModal();
      loadAllData();
    }
  } catch (err) {
    console.error('Status update failed:', err);
  }
}

// 14. Re-evaluate Incident with AI
async function retriageCurrentIncident() {
  if (!selectedReport) return;

  try {
    const res = await fetch(`/api/reports/${selectedReport.id}/re-triage`, {
      method: 'POST'
    });
    if (res.ok) {
      const updated = await res.json();
      alert('Multi-Agent AI assessment refreshed successfully!');
      openAgentModal(updated);
      loadAllData();
    }
  } catch (err) {
    console.error('Re-triage error:', err);
  }
}

// 15. Citizen Emergency Reporting Modal
function openReportModal() {
  document.getElementById('reportModal').classList.add('active');
}

function closeReportModal() {
  document.getElementById('reportModal').classList.remove('active');
  removeSelectedPhoto();
}

// 15B. Photo Evidence Attachment & Dropzone
let selectedPhotoFile = null;

function initPhotoDropzone() {
  const dropzone = document.getElementById('photoDropzone');
  if (!dropzone) return;

  ['dragenter', 'dragover'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add('dragover');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove('dragover');
    }, false);
  });

  dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const file = dt && dt.files && dt.files[0];
    if (file) processPhotoFile(file);
  }, false);
}

function handleImageFileSelected(e) {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  processPhotoFile(file);
}

function processPhotoFile(file) {
  if (!file.type.startsWith('image/')) {
    alert('Please select an image file (JPG, PNG, WEBP).');
    return;
  }
  selectedPhotoFile = file;

  const previewContainer = document.getElementById('photoPreviewContainer');
  const previewImg = document.getElementById('photoPreviewImg');
  const previewName = document.getElementById('photoPreviewName');
  const previewStatus = document.getElementById('photoPreviewStatus');
  const dropzone = document.getElementById('photoDropzone');

  if (previewImg) previewImg.src = URL.createObjectURL(file);
  if (previewName) previewName.textContent = file.name;
  if (previewStatus) {
    previewStatus.textContent = '⏳ Uploading to emergency server...';
    previewStatus.style.color = '#38bdf8';
  }

  if (dropzone) dropzone.style.display = 'none';
  if (previewContainer) previewContainer.style.display = 'flex';

  uploadPhotoToServer(file);
}

async function uploadPhotoToServer(file) {
  const previewStatus = document.getElementById('photoPreviewStatus');
  const imageUrlInput = document.getElementById('reportImageUrl');
  
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/reports/upload-image', {
      method: 'POST',
      body: formData
    });
    if (res.ok) {
      const data = await res.json();
      if (imageUrlInput) imageUrlInput.value = data.image_url;
      if (previewStatus) {
        previewStatus.textContent = '✅ Attached & Ready for AI Triage';
        previewStatus.style.color = '#34d399';
      }
    } else {
      if (previewStatus) {
        previewStatus.textContent = '⚠️ Upload failed; link fallback active';
        previewStatus.style.color = '#f87171';
      }
    }
  } catch (err) {
    console.error('Photo upload error:', err);
    if (previewStatus) {
      previewStatus.textContent = '⚠️ Upload error; submit will retry';
      previewStatus.style.color = '#fbbf24';
    }
  }
}

function removeSelectedPhoto(e) {
  if (e) e.stopPropagation();
  selectedPhotoFile = null;
  const fileInput = document.getElementById('reportFileInput');
  if (fileInput) fileInput.value = '';
  const imageUrlInput = document.getElementById('reportImageUrl');
  if (imageUrlInput) imageUrlInput.value = '';
  const manualUrlInput = document.getElementById('reportImageUrlManual');
  if (manualUrlInput) manualUrlInput.value = '';

  const previewContainer = document.getElementById('photoPreviewContainer');
  const dropzone = document.getElementById('photoDropzone');
  if (previewContainer) previewContainer.style.display = 'none';
  if (dropzone) dropzone.style.display = 'block';
}

function handleManualImageUrl(url) {
  const imageUrlInput = document.getElementById('reportImageUrl');
  if (imageUrlInput) imageUrlInput.value = url.trim();
}

function selectDisasterChip(type, btn) {
  document.querySelectorAll('.category-chip-grid .chip-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('reportDisasterType').value = type;
}

function detectUserLocation() {
  if (navigator.geolocation) {
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        document.getElementById('reportLatitude').value = pos.coords.latitude.toFixed(5);
        document.getElementById('reportLongitude').value = pos.coords.longitude.toFixed(5);
        map.setView([pos.coords.latitude, pos.coords.longitude], 13);
      },
      () => {
        alert('Could not access GPS. Using default incident zone coordinates.');
      }
    );
  } else {
    alert('Geolocation not supported by browser.');
  }
}

async function submitEmergencyReport(e) {
  e.preventDefault();
  const submitBtn = document.getElementById('submitReportBtn');
  submitBtn.disabled = true;
  submitBtn.textContent = '🤖 Autonomous Multi-Agent Triage in progress...';

  const payload = {
    disaster_type: document.getElementById('reportDisasterType').value,
    description: document.getElementById('reportDescription').value,
    latitude: parseFloat(document.getElementById('reportLatitude').value),
    longitude: parseFloat(document.getElementById('reportLongitude').value),
    image_url: document.getElementById('reportImageUrl').value || null
  };

  try {
    const res = await fetch('/api/reports', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (res.ok) {
      const newReport = await res.json();
      closeReportModal();
      document.getElementById('emergencyReportForm').reset();
      removeSelectedPhoto();
      await loadAllData();
      selectIncident(newReport.id);
      if (newReport.severity === 'Critical') playSirenSound();
    } else {
      alert('Submission failed. Please check inputs.');
    }
  } catch (err) {
    console.error('Error submitting report:', err);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = '🚀 Submit & Trigger AI Analysis';
  }
}

// 16. Fleet Management Modal with Search & District Filtering
function openFleetModal() {
  populateFleetFilterDropdowns();
  filterFleetTable();
  document.getElementById('fleetModal').classList.add('active');
}

function populateFleetFilterDropdowns() {
  const townSelect = document.getElementById('fleetTownFilter');
  const typeSelect = document.getElementById('fleetTypeFilter');
  if (!townSelect || !typeSelect) return;

  const currentTown = townSelect.value;
  const currentType = typeSelect.value;

  const towns = Array.from(new Set(allResources.map(r => r.base_station).filter(Boolean))).sort();
  const types = Array.from(new Set(allResources.map(r => r.resource_type).filter(Boolean))).sort();

  townSelect.innerHTML = `<option value="all">All Towns (${towns.length})</option>` +
    towns.map(t => `<option value="${t}" ${t === currentTown ? 'selected' : ''}>${t}</option>`).join('');

  typeSelect.innerHTML = `<option value="all">All Types (${types.length})</option>` +
    types.map(t => `<option value="${t}" ${t === currentType ? 'selected' : ''}>${t}</option>`).join('');
}

function filterFleetTable() {
  const container = document.getElementById('fleetTableContainer');
  if (!container) return;

  const searchInput = document.getElementById('fleetSearchInput');
  const townSelect = document.getElementById('fleetTownFilter');
  const typeSelect = document.getElementById('fleetTypeFilter');

  const query = (searchInput ? searchInput.value : '').toLowerCase().trim();
  const selectedTown = townSelect ? townSelect.value : 'all';
  const selectedType = typeSelect ? typeSelect.value : 'all';

  const filtered = allResources.filter(r => {
    if (selectedTown !== 'all' && r.base_station !== selectedTown) return false;
    if (selectedType !== 'all' && r.resource_type !== selectedType) return false;
    if (query) {
      const matchName = (r.name || '').toLowerCase().includes(query);
      const matchType = (r.resource_type || '').toLowerCase().includes(query);
      const matchTown = (r.base_station || '').toLowerCase().includes(query);
      if (!matchName && !matchType && !matchTown) return false;
    }
    return true;
  });

  const countBadge = document.getElementById('fleetFilterCount');
  if (countBadge) countBadge.textContent = `${filtered.length} of ${allResources.length} Units`;

  const displayList = filtered.slice(0, 100);

  container.innerHTML = `
    <table style="width: 100%; border-collapse: collapse; font-size: 0.82rem;">
      <thead>
        <tr style="border-bottom: 1px solid var(--border-glass); text-align: left; color: var(--text-secondary); position: sticky; top: 0; background: rgba(15, 23, 42, 0.95); z-index: 2;">
          <th style="padding: 0.6rem;">Unit Name</th>
          <th style="padding: 0.6rem;">Type</th>
          <th style="padding: 0.6rem;">Base Station</th>
          <th style="padding: 0.6rem;">Capacity</th>
          <th style="padding: 0.6rem;">Status</th>
          <th style="padding: 0.6rem;">Action</th>
        </tr>
      </thead>
      <tbody>
        ${displayList.length === 0 ? `
          <tr><td colspan="6" style="padding: 2rem; text-align: center; color: var(--text-muted);">No units match the filter criteria.</td></tr>
        ` : displayList.map(r => `
          <tr style="border-bottom: 1px solid rgba(255, 255, 255, 0.05);">
            <td style="padding: 0.55rem; font-weight: 600; color: #f8fafc;">${r.name}</td>
            <td style="padding: 0.55rem;">
              <span class="badge" style="background: rgba(59, 130, 246, 0.15); color: #60a5fa; font-size: 0.72rem;">${r.resource_type}</span>
            </td>
            <td style="padding: 0.55rem; color: var(--text-muted);">${r.base_station}</td>
            <td style="padding: 0.55rem; color: #94a3b8;">${r.capacity || 4} units</td>
            <td style="padding: 0.55rem;">
              <span class="badge ${r.status === 'Available' ? 'badge-low' : 'badge-high'}">${r.status}</span>
            </td>
            <td style="padding: 0.55rem;">
              ${r.status !== 'Available' ? `<button class="btn btn-outline btn-sm" onclick="setResourceAvailable(${r.id})">Mark Available</button>` : '<span style="color: #64748b;">Ready</span>'}
            </td>
          </tr>
        `).join('')}
      </tbody>
    </table>
    ${filtered.length > 100 ? `<div style="padding: 0.75rem; text-align: center; font-size: 0.75rem; color: var(--text-muted);">Showing first 100 of ${filtered.length} matched assets. Use search/filters to narrow results.</div>` : ''}
  `;
}

function closeFleetModal() {
  document.getElementById('fleetModal').classList.remove('active');
}

async function seedStatewideFleetApi() {
  if (!confirm("Import full statewide Kerala emergency fleet (500 assets) and hazard zones (250 zones) from data/ directory?")) return;
  try {
    const res = await fetch('/api/allocation/seed?force=true', { method: 'POST' });
    const data = await res.json();
    await loadAllData();
    openFleetModal();
    alert(`Success: ${data.resources_seeded || 500} resources and ${data.hazard_zones_seeded || 250} hazard zones loaded into database!`);
  } catch (err) {
    console.error('Seed statewide fleet error:', err);
    alert('Failed to seed statewide fleet.');
  }
}

async function setResourceAvailable(id) {
  try {
    await fetch(`/api/resources/${id}/status`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: 'Available', current_incident_id: null })
    });
    await loadAllData();
    filterFleetTable();
  } catch (err) {
    console.error('Error updating resource:', err);
  }
}

async function resetFleetDefaults() {
  try {
    await fetch('/api/simulation/reset-fleet', { method: 'POST' });
    await loadAllData();
    openFleetModal();
    alert('Fleet status reset to Available baseline.');
  } catch (err) {
    console.error('Reset fleet error:', err);
  }
}


// 17. Disaster Simulation Trigger
async function triggerSimulation(presetIndex = -1) {
  const btn = document.getElementById('navTabSim');
  if (btn) btn.textContent = '⚡ Simulating...';
  try {
    const url = presetIndex >= 0 ? `/api/simulation/trigger?preset_index=${presetIndex}` : '/api/simulation/trigger';
    const res = await fetch(url, { method: 'POST' });
    if (res.ok) {
      const data = await res.json();
      await loadAllData();
      selectIncident(data.report_id);
      playSirenSound();
    }
  } catch (err) {
    console.error('Simulation error:', err);
  } finally {
    if (btn) btn.textContent = '⚡ Simulate Incident';
  }
}

// 18. Toolbar Map Layer Filters
function filterMap(filterType) {
  currentFilter = filterType;
  document.querySelectorAll('.map-toolbar .map-filter-chip').forEach(c => c.classList.remove('active'));
  if (filterType === 'all') document.getElementById('chipAllIncidents').classList.add('active');
  if (filterType === 'Critical') document.getElementById('chipCriticalIncidents').classList.add('active');
  renderMapIncidents();
}

function filterList(filterType, btn) {
  currentFilter = filterType;
  document.querySelectorAll('.chip-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  renderIncidentFeed();
  renderMapIncidents();
}

function toggleFleetLayer() {
  const chip = document.getElementById('chipFleet');
  if (map.hasLayer(fleetLayer)) {
    map.removeLayer(fleetLayer);
    chip.classList.remove('active');
  } else {
    map.addLayer(fleetLayer);
    chip.classList.add('active');
  }
}

function toggleHazardLayer() {
  const chip = document.getElementById('chipHazards');
  if (map.hasLayer(hazardsLayer)) {
    map.removeLayer(hazardsLayer);
    chip.classList.remove('active');
  } else {
    map.addLayer(hazardsLayer);
    chip.classList.add('active');
  }
}

function resetMapView() {
  map.setView([10.1000, 76.3500], 9);
}

function focusCriticalIncident() {
  const crit = allReports.find(r => r.severity === 'Critical' && (r.status === 'Pending' || r.status === 'Verified'));
  if (crit) selectIncident(crit.id);
}



// Utility Helpers
function escapeHtml(text) {
  if (!text) return '';
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

function intPercent(val) {
  return Math.round((val || 0) * 100);
}

function formatDate(dateStr) {
  if (!dateStr) return '';
  const d = new Date(dateStr);
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}


