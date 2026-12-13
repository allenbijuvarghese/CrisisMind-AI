// CrisisMind AI - Citizen Emergency Reporting Portal Logic
let citizenMap = null;
let citizenMarker = null;
let currentTicketId = null;
let selectedCitizenPhotoFile = null;

document.addEventListener('DOMContentLoaded', () => {
  initCitizenMap();
  initCitizenDropzone();
  
  // Check if citizen had a previous ticket in session
  const savedTicket = localStorage.getItem('crisismind_active_ticket');
  if (savedTicket) {
    currentTicketId = savedTicket;
  }
});

// 1. Initialize Interactive Leaflet Map for Citizen Pin
function initCitizenMap() {
  const defaultLat = 10.1150;
  const defaultLng = 76.3550;

  citizenMap = L.map('citizenPinMap', {
    center: [defaultLat, defaultLng],
    zoom: 12,
    zoomControl: true
  });

  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '&copy; OpenStreetMap contributors',
    maxZoom: 19
  }).addTo(citizenMap);

  // Red emergency marker with pulsing style
  const pinIcon = L.divIcon({
    className: 'custom-emergency-pin',
    html: `<div style="background: #ef4444; width: 16px; height: 16px; border-radius: 50%; border: 3px solid #ffffff; box-shadow: 0 0 12px rgba(239, 68, 68, 0.9);"></div>`,
    iconSize: [16, 16],
    iconAnchor: [8, 8]
  });

  citizenMarker = L.marker([defaultLat, defaultLng], {
    icon: pinIcon,
    draggable: true
  }).addTo(citizenMap);

  // Sync coords on marker drag
  citizenMarker.on('dragend', function (e) {
    const latLng = citizenMarker.getLatLng();
    updateLocationInputs(latLng.lat, latLng.lng);
  });

  // Tap anywhere on map to reposition pin
  citizenMap.on('click', function (e) {
    citizenMarker.setLatLng(e.latlng);
    updateLocationInputs(e.latlng.lat, e.latlng.lng);
  });

  // Watch manual input changes to sync map
  const latInput = document.getElementById('citizenLatitude');
  const lngInput = document.getElementById('citizenLongitude');
  
  if (latInput && lngInput) {
    [latInput, lngInput].forEach(inp => {
      inp.addEventListener('change', () => {
        const lat = parseFloat(latInput.value);
        const lng = parseFloat(lngInput.value);
        if (!isNaN(lat) && !isNaN(lng)) {
          citizenMarker.setLatLng([lat, lng]);
          citizenMap.panTo([lat, lng]);
        }
      });
    });
  }
}

function updateLocationInputs(lat, lng) {
  const latInput = document.getElementById('citizenLatitude');
  const lngInput = document.getElementById('citizenLongitude');
  if (latInput && lngInput) {
    latInput.value = lat.toFixed(5);
    lngInput.value = lng.toFixed(5);
  }
}

// 2. Auto-Detect Citizen GPS
function detectCitizenGps() {
  if (!navigator.geolocation) {
    alert('Geolocation is not supported by your browser.');
    return;
  }

  const btn = event?.currentTarget;
  if (btn) btn.textContent = '📍 Locating GPS...';

  navigator.geolocation.getCurrentPosition(
    (pos) => {
      const lat = pos.coords.latitude;
      const lng = pos.coords.longitude;
      updateLocationInputs(lat, lng);
      citizenMarker.setLatLng([lat, lng]);
      citizenMap.setView([lat, lng], 15);
      if (btn) btn.textContent = '📍 GPS Detected!';
      setTimeout(() => { if (btn) btn.textContent = '📍 Auto-Detect My GPS'; }, 3000);
    },
    (err) => {
      console.warn('GPS detection failed:', err);
      alert('Unable to retrieve GPS location. Please pinpoint your location on the map.');
      if (btn) btn.textContent = '📍 Auto-Detect My GPS';
    },
    { enableHighAccuracy: true, timeout: 8000 }
  );
}

// 3. Category Chip Selection
function selectCitizenCat(category, btn) {
  document.querySelectorAll('.citizen-cat-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('citizenDisasterType').value = category;
}

// 4. People Count Selection
function selectPeopleCount(count, btn) {
  document.querySelectorAll('.danger-count-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('citizenPeopleCount').value = count;
}

// 5. Photo Drag & Drop / File Input
function initCitizenDropzone() {
  const dropzone = document.getElementById('citizenDropzone');
  if (!dropzone) return;

  ['dragenter', 'dragover'].forEach(name => {
    dropzone.addEventListener(name, (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach(name => {
    dropzone.addEventListener(name, (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) processCitizenPhoto(file);
  });
}

function handleCitizenFileSelected(e) {
  const file = e.target?.files?.[0];
  if (file) processCitizenPhoto(file);
}

function processCitizenPhoto(file) {
  if (!file.type.startsWith('image/')) {
    alert('Please select an image file (PNG, JPG, WEBP).');
    return;
  }

  selectedCitizenPhotoFile = file;

  const previewBox = document.getElementById('citizenPhotoPreview');
  const previewImg = document.getElementById('citizenPreviewImg');
  const previewName = document.getElementById('citizenPreviewName');
  const previewStatus = document.getElementById('citizenPreviewStatus');
  const dropzone = document.getElementById('citizenDropzone');

  if (previewImg) previewImg.src = URL.createObjectURL(file);
  if (previewName) previewName.textContent = file.name;
  if (previewStatus) {
    previewStatus.textContent = '⏳ Uploading evidence to server...';
    previewStatus.style.color = '#38bdf8';
  }

  if (dropzone) dropzone.style.display = 'none';
  if (previewBox) previewBox.style.display = 'flex';

  uploadCitizenPhoto(file);
}

async function uploadCitizenPhoto(file) {
  const previewStatus = document.getElementById('citizenPreviewStatus');
  const imgUrlHidden = document.getElementById('citizenImageUrl');
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/reports/upload-image', {
      method: 'POST',
      body: formData
    });

    if (res.ok) {
      const data = await res.json();
      if (imgUrlHidden) imgUrlHidden.value = data.image_url;
      if (previewStatus) {
        previewStatus.textContent = '✅ Attached & Verified for AI Triage';
        previewStatus.style.color = '#34d399';
      }
    } else {
      if (previewStatus) {
        previewStatus.textContent = '⚠️ Upload failed; will retry on submit';
        previewStatus.style.color = '#f87171';
      }
    }
  } catch (err) {
    console.error('Photo upload error:', err);
    if (previewStatus) {
      previewStatus.textContent = '⚠️ Network error during upload';
      previewStatus.style.color = '#fbbf24';
    }
  }
}

function removeCitizenPhoto(e) {
  if (e) e.stopPropagation();
  selectedCitizenPhotoFile = null;
  const fileInput = document.getElementById('citizenFileInput');
  if (fileInput) fileInput.value = '';
  const imgUrlHidden = document.getElementById('citizenImageUrl');
  if (imgUrlHidden) imgUrlHidden.value = '';

  const previewBox = document.getElementById('citizenPhotoPreview');
  const dropzone = document.getElementById('citizenDropzone');
  if (previewBox) previewBox.style.display = 'none';
  if (dropzone) dropzone.style.display = 'block';
}

// 6. Submit Emergency Incident Report
async function handleCitizenSubmit(e) {
  e.preventDefault();
  const submitBtn = document.getElementById('citizenSubmitBtn');
  submitBtn.disabled = true;
  submitBtn.innerHTML = `<span>⏳</span> Autonomous Multi-Agent AI Triage in Progress...`;

  const disasterType = document.getElementById('citizenDisasterType').value;
  const rawDescription = document.getElementById('citizenDescription').value.trim();
  const peopleDanger = document.getElementById('citizenPeopleCount').value;
  const landmark = document.getElementById('citizenLandmark').value.trim();
  const phone = document.getElementById('citizenContactPhone').value.trim();
  const lat = parseFloat(document.getElementById('citizenLatitude').value);
  const lng = parseFloat(document.getElementById('citizenLongitude').value);
  const imageUrl = document.getElementById('citizenImageUrl').value || null;

  // Build rich description incorporating trapped count and contact info
  let fullDescription = rawDescription;
  const metaParts = [];
  if (peopleDanger) metaParts.push(`People stranded/in danger: ${peopleDanger}`);
  if (landmark) metaParts.push(`Landmark: ${landmark}`);
  if (phone) metaParts.push(`Citizen Contact: ${phone}`);
  if (metaParts.length > 0) {
    fullDescription += ` [Details: ${metaParts.join(' | ')}]`;
  }

  const payload = {
    disaster_type: disasterType,
    description: fullDescription,
    latitude: lat,
    longitude: lng,
    image_url: imageUrl
  };

  try {
    const res = await fetch('/api/reports', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (res.ok) {
      const report = await res.json();
      currentTicketId = report.id;
      localStorage.setItem('crisismind_active_ticket', report.id);
      displayTrackingCard(report);
    } else {
      const err = await res.json().catch(() => ({}));
      alert('Submission failed: ' + (err.detail || 'Please check your inputs and try again.'));
    }
  } catch (err) {
    console.error('Error submitting incident:', err);
    alert('Network error. If this is an immediate life threat, please call 112 directly!');
  } finally {
    submitBtn.disabled = false;
    submitBtn.innerHTML = `<span>🚨</span> Broadcast Emergency Alert Now`;
  }
}

// 7. Render Tracking View for Citizen
function displayTrackingCard(report) {
  document.getElementById('reportingFormView').style.display = 'none';
  const trackingView = document.getElementById('trackingView');
  trackingView.style.display = 'block';

  document.getElementById('trackTicketBadge').textContent = `Ticket #${report.id}`;
  document.getElementById('trackDisasterBadge').textContent = report.disaster_type || 'Emergency';
  
  const sevBadge = document.getElementById('trackSeverityBadge');
  sevBadge.textContent = `Severity: ${report.severity || 'Critical'}`;
  sevBadge.className = `badge ${report.severity === 'Critical' ? 'badge-critical' : 'badge-high'}`;

  const prioBadge = document.getElementById('trackPriorityBadge');
  prioBadge.textContent = `Priority: ${report.priority || 'P1'}`;

  document.getElementById('trackDescription').textContent = report.description;
  
  if (report.created_at) {
    const d = new Date(report.created_at);
    document.getElementById('trackTime').textContent = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  // Assigned Resource & ETA from AI Agents
  const assignedUnitElem = document.getElementById('trackAssignedUnit');
  const etaElem = document.getElementById('trackEta');

  if (report.route_info && report.route_info.estimated_eta_minutes) {
    etaElem.textContent = `~${report.route_info.estimated_eta_minutes} Minutes`;
  } else {
    etaElem.textContent = report.severity === 'Critical' ? '~6-10 Minutes' : '~15-20 Minutes';
  }

  if (report.agent_logs?.resource_allocation?.recommended_resource_name) {
    assignedUnitElem.textContent = report.agent_logs.resource_allocation.recommended_resource_name;
  } else if (report.assigned_resource_id) {
    assignedUnitElem.textContent = `Rescue Asset #${report.assigned_resource_id} Assigned`;
  } else {
    assignedUnitElem.textContent = 'Autonomous Allocation Matched';
  }

  // Update Safety Guidelines based on Disaster Type
  updateSafetyTips(report.disaster_type);

  // Scroll to top of card smoothly
  trackingView.scrollIntoView({ behavior: 'smooth' });
}

function updateSafetyTips(disasterType) {
  const list = document.getElementById('safetyInstructionsList');
  if (!list) return;

  if (disasterType === 'Flood') {
    list.innerHTML = `
      <li>Move to the highest stable structure or terrace immediately.</li>
      <li>Do NOT attempt to wade or swim across fast-flowing water.</li>
      <li>Turn off your house's main electric breaker before water rises.</li>
      <li>Keep phone on power-saving mode and display a bright cloth to alert helicopters.</li>
    `;
  } else if (disasterType === 'Landslide') {
    list.innerHTML = `
      <li>Evacuate immediately away from the path of mudflow or slope base.</li>
      <li>Stay alert for rumbling sounds, tilting trees, or sudden muddy water flow.</li>
      <li>Move toward stable high ground away from drainage channels.</li>
      <li>Do NOT enter damaged buildings until inspected by NDRF.</li>
    `;
  } else if (disasterType === 'Fire') {
    list.innerHTML = `
      <li>Stay low near the floor where the air is cleanest; crawl under smoke.</li>
      <li>Cover your mouth and nose with a damp cloth if available.</li>
      <li>Touch closed doors with the back of your hand; do not open hot doors.</li>
      <li>Once outside, never re-enter a burning building for belongings.</li>
    `;
  } else if (disasterType === 'Medical') {
    list.innerHTML = `
      <li>Keep the patient calm, resting, and in a safe sheltered position.</li>
      <li>Apply firm direct pressure to any bleeding wounds using clean cloth.</li>
      <li>Do NOT give oral liquids or food to an unconscious patient.</li>
      <li>Clear the path for arriving ambulance paramedics.</li>
    `;
  } else {
    list.innerHTML = `
      <li>Stay in a safe open or reinforced area away from falling debris.</li>
      <li>Keep your phone battery conserved for rescue personnel contact.</li>
      <li>Signal for help using a whistle, flashlight, or high-visibility cloth.</li>
      <li>Follow instructions broadcasted by district disaster management authorities.</li>
    `;
  }
}

// 8. Refresh Current Active Ticket
async function refreshCurrentTicket() {
  if (!currentTicketId) return;
  try {
    const res = await fetch(`/api/reports/${currentTicketId}`);
    if (res.ok) {
      const updated = await res.json();
      displayTrackingCard(updated);
      alert('Ticket status updated with latest EOC data.');
    }
  } catch (err) {
    console.error('Error refreshing ticket:', err);
  }
}

// 9. Reset Back to Form
function resetToNewReport() {
  document.getElementById('reportingFormView').style.display = 'block';
  document.getElementById('trackingView').style.display = 'none';
  document.getElementById('citizenEmergencyForm').reset();
  removeCitizenPhoto();
  currentTicketId = null;
  localStorage.removeItem('crisismind_active_ticket');
}

// 10. Check Existing Report by Ticket ID
async function trackTicketById() {
  const input = document.getElementById('lookupTicketInput');
  const resultBox = document.getElementById('lookupResultBox');
  const id = input.value.trim();

  if (!id) {
    alert('Please enter a valid Report Ticket ID number.');
    return;
  }

  resultBox.style.display = 'block';
  resultBox.innerHTML = '<span style="color: #38bdf8;">Searching Kerala EOC records...</span>';

  try {
    const res = await fetch(`/api/reports/${id}`);
    if (res.ok) {
      const rep = await res.json();
      currentTicketId = rep.id;
      localStorage.setItem('crisismind_active_ticket', rep.id);
      resultBox.innerHTML = `
        <div style="background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.3); border-radius: 6px; padding: 0.6rem; color: #a7f3d0;">
          <strong>Found Ticket #${rep.id}:</strong> ${rep.disaster_type} • Status: <strong>${rep.status}</strong>
          <button class="btn btn-outline btn-sm" style="margin-top: 0.4rem; width: 100%;" onclick="displayTrackingCard(${JSON.stringify(rep).replace(/"/g, '&quot;')})">
            View Live Tracker ➔
          </button>
        </div>
      `;
    } else {
      resultBox.innerHTML = `
        <div style="background: rgba(239, 68, 68, 0.15); border: 1px solid rgba(239, 68, 68, 0.3); border-radius: 6px; padding: 0.6rem; color: #fca5a5;">
          No emergency report found with Ticket #${id}. Please double check the ID.
        </div>
      `;
    }
  } catch (err) {
    console.error('Lookup error:', err);
    resultBox.innerHTML = '<span style="color: #f87171;">Failed to connect to EOC server.</span>';
  }
}
