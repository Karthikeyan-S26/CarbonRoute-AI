// Replace with your live Hugging Face Spaces URL after deploying the backend, e.g. "https://<user>-carbonroute-ai.hf.space"
/* CarbonRoute-AI \u2014 Smart Grid Command Center dashboard (Vanilla JS + Leaflet + Chart.js) */

// Switch this to your Hugging Face Spaces URL when deploying the frontend to Vercel.
const API_BASE = "https://carbonroute-ai-backend.onrender.com"; // <-- set to your HF Space URL after backend deployment

const STATUS_COLORS = {
  GREEN: "#10b981",
  YELLOW: "#f97316",
  RED: "#ef4444",
};

// Shown only before any live trips have been logged (from offline GCN-PPO evaluation).
const BENCHMARK_COMPARISON = {
  baseline: { total_co2_kg: 651.89, total_cost_inr: 9163.84, avg_wait_min: 2.7 },
  ai: { total_co2_kg: 535.04, total_cost_inr: 7997.36, avg_wait_min: 2.7 },
  savings: { co2_saved_kg: 116.85, co2_saved_pct: 17.9, cost_saved_inr: 1166.48, cost_saved_pct: 12.7 },
};

const OPERATOR_AUTH_KEY = "carbonroute_operator_auth";
const OPERATOR_CREDENTIALS = { username: "admin", password: "carbonroute2026" };
const NOMINATIM_URL = "https://nominatim.openstreetmap.org/search";
const NOMINATIM_REVERSE_URL = "https://nominatim.openstreetmap.org/reverse";
const OSRM_URL = "https://router.project-osrm.org/route/v1/driving";
const RANGE_KM_PER_PERCENT = { car: 3.0, bike: 1.0, auto: 1.2 };
const DEFAULT_RANGE_PER_PERCENT = 3.0;

const app = {
  hour: 12,
  mode: "ai",
  data: null,
  comparison: null,
  activeView: "driver",
  reqSeq: 0,
  hourTimer: null,
  map: null,
  mapDiv: null,
  roadLayer: null,
  stationLayer: null,
  routeLayer: null,
  userLayer: null,
  destLayer: null,
  stationMarkers: {},
  roadNodes: [],
  stations: [],
  startPoint: null,
  destPoint: null,
  mapPickTarget: "start",
  suggestionTimer: null,
  suggestionSeq: 0,
  suggestionTarget: "dest",
  publicStations: [],
  publicStationSource: "",
  publicLayer: null,
  showPublicStations: true,
  directoryQuery: "",
  directoryLimit: 24,
  todChart: null,
  compChart: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(value) {
  return String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[ch]));
}

function rupee(value, decimals = 2) {
  return "\u20b9" + Number(value || 0).toFixed(decimals);
}

function stripStationPrefix(name) {
  return String(name || "").replace(/^#\d+\s*/, "");
}

function compactStationName(name) {
  const clean = stripStationPrefix(name).trim();
  if (!clean) return "Station";
  return clean.split(/\s+/)[0];
}

const STATION_LABEL_LAYOUT = [
  { direction: "top", offset: [10, -20] },    // #1 Chennai
  { direction: "left", offset: [-14, 0] },    // #2 Coimbatore
  { direction: "right", offset: [14, -4] },   // #3 Trichy
  { direction: "bottom", offset: [0, 14] },   // #4 Madurai
  { direction: "top", offset: [-10, -20] },   // #5 Salem
];

function haversineKm(lat1, lon1, lat2, lon2) {
  const toRad = (deg) => (deg * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a = Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 6371.0 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}
function selectedVehicle() {
  const active = document.querySelector(".vehicle-pill.active");
  return (active && active.dataset.vehicle) || "car";
}

function rangePerPercent(vehicle) {
  return RANGE_KM_PER_PERCENT[vehicle] || DEFAULT_RANGE_PER_PERCENT;
}

function estimatedRangeKm(socPercent, vehicle) {
  const soc = Math.max(0, Number(socPercent) || 0);
  return soc * rangePerPercent(vehicle || selectedVehicle());
}

function updateRangeEstimate() {
  const soc = Number(($("soc-slider") && $("soc-slider").value) || 0);
  const vehicle = selectedVehicle();
  const km = estimatedRangeKm(soc, vehicle);
  const el = $("range-estimate");
  if (el) el.textContent = `Estimated Range: ~${km.toFixed(0)} km (at ${soc}%)`;
  return km;
}

function formatCoord(lat, lon) {
  return `${Number(lat).toFixed(2)}, ${Number(lon).toFixed(2)}`;
}

function cleanPlaceName(name) {
  const text = String(name == null ? "" : name).trim();
  if (!text || text.toLowerCase() === "undefined" || text.toLowerCase() === "null") return "";
  return text;
}

function friendlyPlaceName(place, fallbackPrefix) {
  const name = cleanPlaceName(place && place.name);
  if (name) return name;
  if (place && Number.isFinite(Number(place.lat)) && Number.isFinite(Number(place.lon))) {
    return `${fallbackPrefix || "Selected Map Point"} (${formatCoord(place.lat, place.lon)})`;
  }
  return fallbackPrefix || "Selected location";
}

const TN_CITY_POINTS = [
  { name: "Karur", lat: 10.9639, lon: 78.0826 },
  { name: "Chennai", lat: 13.0827, lon: 80.2707 },
  { name: "Coimbatore", lat: 11.0168, lon: 76.9558 },
  { name: "Salem", lat: 11.6643, lon: 78.1460 },
  { name: "Madurai", lat: 9.9252, lon: 78.1198 },
  { name: "Trichy", lat: 10.7905, lon: 78.7047 },
  { name: "Vellore", lat: 12.9165, lon: 79.1325 },
  { name: "Erode", lat: 11.3410, lon: 77.7172 },
  { name: "Tiruppur", lat: 11.1085, lon: 77.3411 },
  { name: "Hosur", lat: 12.7409, lon: 77.8253 },
  { name: "Krishnagiri", lat: 12.5180, lon: 78.2140 },
  { name: "Namakkal", lat: 11.2189, lon: 78.1677 },
  { name: "Thanjavur", lat: 10.7870, lon: 79.1378 },
  { name: "Dindigul", lat: 10.3673, lon: 77.9803 },
  { name: "Kanchipuram", lat: 12.8342, lon: 79.7036 },
  { name: "Villupuram", lat: 11.9404, lon: 79.4861 },
  { name: "Tirunelveli", lat: 8.7139, lon: 77.7567 },
];

function nearestTnCityName(lat, lon) {
  let best = null;
  let bestKm = Infinity;
  for (const city of TN_CITY_POINTS) {
    const km = haversineKm(lat, lon, city.lat, city.lon);
    if (km < bestKm) { bestKm = km; best = city; }
  }
  return best && bestKm <= 45 ? `Near ${best.name} (TN)` : null;
}

function mapClickPlaceName(lat, lon) {
  return nearestTnCityName(lat, lon) || `Selected Map Point (${formatCoord(lat, lon)})`;
}

async function reverseGeocodeMapPoint(target, lat, lon, placeToken) {
  try {
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    const timer = controller ? setTimeout(() => controller.abort(), 4500) : null;
    const res = await fetch(
      `${NOMINATIM_REVERSE_URL}?format=json&lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}&zoom=16&addressdetails=1`,
      { signal: controller ? controller.signal : undefined, headers: { Accept: "application/json" } }
    );
    if (timer) clearTimeout(timer);
    if (!res.ok) return;
    const data = await res.json();
    const addr = data && data.address ? data.address : {};
    const road = cleanPlaceName(addr.road || addr.pedestrian || addr.footway || addr.highway);
    const town = cleanPlaceName(addr.town || addr.city || addr.village || addr.suburb || addr.county);
    const label = road && town ? `${road}, ${town}` : (road || town || cleanPlaceName(data.display_name));
    const current = target === "start" ? app.startPoint : app.destPoint;
    if (!current || current._placeToken !== placeToken) return;
    const safeLabel = label || mapClickPlaceName(lat, lon);
    current.name = safeLabel;
    const input = $(target === "start" ? "start-input" : "dest-input");
    if (input && input.value === mapClickPlaceName(lat, lon)) input.value = safeLabel;
    drawStartMarker(app.startPoint, false);
    if (app.destPoint) drawDestinationMarker(app.destPoint);
    if (app.routeOptions && app.routeOptions.length) renderRouteOptions();
  } catch (_) {
    // Keep the immediate coordinate / city label if reverse geocoding is slow or offline.
  }
}


function periodLabel(period) {
  return String(period || "NORMAL").replace("_", " ");
}

function periodClass(period) {
  if (period === "SOLAR_PEAK") return "";
  if (period === "COAL_PEAK") return "coal";
  return "normal";
}

function statusPill(status) {
  const key = STATUS_COLORS[status] ? status : "RED";
  return `<span class="pill pill-${key.toLowerCase()}">${escapeHtml(key)}</span>`;
}

async function fetchJson(path, options = {}) {
  const response = await fetch(API_BASE + path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch (_) {
    payload = null;
  }
  if (!response.ok) {
    throw new Error((payload && payload.error) || `Request failed (${response.status})`);
  }
  return payload;
}

let toastTimer = null;
function showToast(message) {
  const el = $("toast");
  el.textContent = message;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 4500);
}

/* ------------------------------------------------------------------ */
/* Leaflet map                                                         */
/* ------------------------------------------------------------------ */

function initMap() {
  if (typeof L === "undefined") return;
  const slot = $("map-slot-driver");
  app.mapDiv = document.createElement("div");
  app.mapDiv.id = "map";
  slot.appendChild(app.mapDiv);

  app.map = L.map("map", {
    center: [11.0, 78.2],
    zoom: 7,
    minZoom: 6,
    maxZoom: 17,
    zoomControl: true,
    preferCanvas: true,
    closePopupOnClick: true,
  });

  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
    maxZoom: 19,
  }).addTo(app.map);

  app.roadLayer = L.layerGroup().addTo(app.map);
  app.stationLayer = L.layerGroup().addTo(app.map);
  app.publicLayer = (typeof L.markerClusterGroup === "function")
    ? L.markerClusterGroup({
        showCoverageOnHover: false,
        maxClusterRadius: 48,
        spiderfyOnMaxZoom: true,
        disableClusteringAtZoom: 14,
      })
    : L.layerGroup();
  app.publicLayer.addTo(app.map);
  app.routeLayer = L.layerGroup().addTo(app.map);
  app.userLayer = L.layerGroup().addTo(app.map);
  app.destLayer = L.layerGroup().addTo(app.map);

  app.map.on("click", (event) => {
    if (event && event.originalEvent && event.originalEvent._stationCardAction) return;
    app.map.closePopup();
    handleMapClick(event.latlng);
  });
  app.map.on("popupopen", (e) => bindPopupActions(e.popup));
}

function renderRoadGraph(data) {
  if (!app.map || !Array.isArray(data.road_edges)) return;
  app.roadLayer.clearLayers();

  const nodeById = {};
  (data.road_nodes || []).forEach((node) => { nodeById[node.id] = node; });

  (data.road_edges || []).forEach((edge) => {
    const a = nodeById[edge.source];
    const b = nodeById[edge.target];
    if (!a || !b) return;
    L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {
      color: "#64748b",
      weight: 1.5,
      opacity: 0.55,
      dashArray: "4 4",
      interactive: false,
    }).addTo(app.roadLayer);
  });

  (data.road_nodes || []).forEach((node) => {
    L.circleMarker([node.lat, node.lon], {
      radius: 3.5,
      color: "#64748b",
      weight: 1.5,
      fillColor: "#ffffff",
      fillOpacity: 1,
    })
      .bindTooltip(`${escapeHtml(node.id)} \u2014 ${escapeHtml(node.name)}`, { direction: "top" })
      .addTo(app.roadLayer);
  });

  if (data.road_nodes && data.road_nodes.length) {
    const bounds = L.latLngBounds(data.road_nodes.map((n) => [n.lat, n.lon]));
    app.map.fitBounds(bounds.pad(0.12), { padding: [50, 50], maxZoom: 15, animate: false });
  }
}

function stationPopupHtml(station) {
  const nci = Number(station.nci || 0).toFixed(1);
  const status = STATUS_COLORS[station.status] ? station.status : "RED";
  const color = STATUS_COLORS[status];
  return `
    <div class="popup-title">${escapeHtml(station.name)}</div>
    <div class="popup-grid">
      <span>Grid Bus</span><span>${escapeHtml(station.grid_bus)}</span>
      <span>Live NCI</span><span>${nci} gCO2/kWh</span>
      <span>Status</span><span><b class="popup-status" style="color:${color};background:${color}22;border:1px solid ${color}66">${status}</b></span>
      <span>Voltage</span><span>${Number(station.voltage_pu || 0).toFixed(3)} p.u.</span>
      <span>Tariff</span><span>${rupee(station.tariff_inr)} / kWh</span>
      <span>Queue</span><span>${escapeHtml(station.queue)} EV(s)</span>
      <span>Est. Wait</span><span>${Number(station.wait_min || 0).toFixed(1)} min</span>
      <span>Capacity</span><span>${Number(station.capacity_kw || 0).toFixed(0)} kW</span>
    </div>`;
}

function stationIcon(station) {
  const status = STATUS_COLORS[station.status] ? station.status : "RED";
  const color = STATUS_COLORS[status];
  return L.divIcon({
    className: "station-icon-wrapper",
    html: `<div class="station-marker" style="--station-color:${color}">
             <span class="station-pulse"></span>
             <span class="station-core">&#9889;</span>
             <span class="station-queue">${escapeHtml(station.queue)}</span>
           </div>`,
    iconSize: [36, 36],
    iconAnchor: [18, 18],
    popupAnchor: [0, -20],
  });
}

function renderStations(data) {
  if (!app.map || !Array.isArray(data.stations)) return;
  app.stationLayer.clearLayers();
  app.stationMarkers = {};

  data.stations.forEach((station, idx) => {
    const marker = L.marker([station.lat, station.lon], {
      icon: stationIcon(station),
      zIndexOffset: 400,
    })
      .bindPopup(stationPopupHtml(station))
      .bindTooltip(`<span class="station-index">#${idx + 1}</span>${escapeHtml(compactStationName(station.name))}`, {
        permanent: true,
        direction: (STATION_LABEL_LAYOUT[idx] || STATION_LABEL_LAYOUT[0]).direction,
        offset: (STATION_LABEL_LAYOUT[idx] || STATION_LABEL_LAYOUT[0]).offset,
        className: "station-label",
      })
      .addTo(app.stationLayer);
    app.stationMarkers[station.name] = marker;
  });
}

function moveMapToView(view) {
  if (!app.map || !app.mapDiv) return;
  app.map.closePopup();
  const slot = $(view === "driver" ? "map-slot-driver" : "map-slot-control");
  if (!slot) return;
  if (app.mapDiv.parentNode !== slot) slot.appendChild(app.mapDiv);
  requestAnimationFrame(() => {
    app.map.invalidateSize();
    setTimeout(() => app.map.invalidateSize(), 120);
  });
}

function clearRoute() {
  if (app.routeLayer) app.routeLayer.clearLayers();
}

function formatDuration(minutes) {
  const total = Math.max(0, Math.round(Number(minutes) || 0));
  const h = Math.floor(total / 60);
  const m = total % 60;
  return h > 0 ? `${h} hr ${m} min` : `${m} min`;
}

function routePillHtml(option) {
  return `<div class="route-pill">${Number(option.distance_km || 0).toFixed(1)} km &middot; ${formatDuration(option.duration_min)}</div>`;
}

function routePillIcon(option) {
  return L.divIcon({
    className: "route-pill-wrapper",
    html: routePillHtml(option),
    iconSize: [0, 0],
    iconAnchor: [0, 0],
  });
}

async function fetchOsrmRoutes(startLat, startLon, endLat, endLon) {
  if (![startLat, startLon, endLat, endLon].every((v) => Number.isFinite(Number(v)))) return [];
  const controller = typeof AbortController === "function" ? new AbortController() : null;
  const timer = controller ? setTimeout(() => controller.abort(), 5000) : null;
  try {
    const url = `${OSRM_URL}/${Number(startLon)},${Number(startLat)};${Number(endLon)},${Number(endLat)}?overview=full&geometries=geojson&alternatives=true`;
    const res = await fetch(url, {
      signal: controller ? controller.signal : undefined,
      headers: { Accept: "application/json" },
    });
    if (!res.ok) return [];
    const payload = await res.json();
    const routes = Array.isArray(payload.routes) ? payload.routes : [];
    return routes.slice(0, 3).map((r) => ({
      coords: ((r.geometry && r.geometry.coordinates) || []).map(([lon, lat]) => [lat, lon]),
      distance_km: Number(r.distance || 0) / 1000.0,
      duration_min: Number(r.duration || 0) / 60.0,
    })).filter((r) => r.coords.length >= 2);
  } catch (_) {
    return [];
  } finally {
    if (timer) clearTimeout(timer);
  }
}

function routeOptionTitle(index, options) {
  if (index === 0) return "\ud83c\udf3f Cleanest / Best AI";
  const fastestIdx = options.reduce((best, o, i) => (o.duration_min < options[best].duration_min ? i : best), 0);
  const shortestIdx = options.reduce((best, o, i) => (o.distance_km < options[best].distance_km ? i : best), 0);
  if (index === fastestIdx && index !== shortestIdx) return "\u26a1 Fastest";
  if (index === shortestIdx && index !== fastestIdx) return "\ud83d\udccf Shortest";
  return index === fastestIdx ? "\u26a1 Fastest" : "\ud83d\udccf Alternative";
}

function renderRouteOptions() {
  const box = $("route-options");
  const options = app.routeOptions || [];
  if (!box || !options.length) {
    if (box) box.classList.add("hidden");
    return;
  }
  const nci = Number((app.lastRouteResult && app.lastRouteResult.nci) || 0);
  const rangePct = rangePerPercent(selectedVehicle());
  box.innerHTML = options.map((opt, idx) => {
    const batteryUsed = Math.min(100, Math.round(Number(opt.distance_km || 0) / Math.max(0.1, rangePct)));
    const title = routeOptionTitle(idx, options);
    return `
      <button type="button" class="route-option-card${idx === app.activeRouteIdx ? " active" : ""}" data-route-idx="${idx}">
        <span class="route-option-title">${escapeHtml(title)}</span>
        <span class="route-option-meta">
          ${Number(opt.distance_km || 0).toFixed(1)} km &middot; ${formatDuration(opt.duration_min)} &middot; ~${batteryUsed}% battery &middot; ${nci.toFixed(1)} gCO&#8322;/kWh
        </span>
      </button>`;
  }).join("");
  box.classList.remove("hidden");
  box.querySelectorAll("[data-route-idx]").forEach((card) => {
    card.addEventListener("click", () => highlightRouteOption(Number(card.dataset.routeIdx)));
  });
}

function drawRoute(result, routeOptions) {
  if (!app.map) return;
  clearRoute();
  if (!result || !Array.isArray(result.route) || result.route.length < 2) return;

  const options = (Array.isArray(routeOptions) && routeOptions.length)
    ? routeOptions.slice(0, 3)
    : [{ coords: result.route, distance_km: Number(result.distance_km || 0), duration_min: Number(result.travel_min || 0) }];
  app.lastRouteResult = result;
  app.routeOptions = options;
  app.activeRouteIdx = 0;
  const boundsPoints = [];

  options.forEach((opt, idx) => {
    if (idx === 0) return;
    L.polyline(opt.coords, {
      color: "#64748b",
      weight: 4,
      opacity: 0.65,
      lineCap: "round",
      lineJoin: "round",
    })
      .bindPopup(`<div class="popup-title">${escapeHtml(routeOptionTitle(idx, options))}</div>
        <div class="popup-grid">
          <span>Distance</span><span>${Number(opt.distance_km || 0).toFixed(1)} km</span>
          <span>Travel</span><span>${formatDuration(opt.duration_min)}</span>
        </div>`)
      .on("click", () => highlightRouteOption(idx))
      .addTo(app.routeLayer);
    boundsPoints.push(...opt.coords);
  });

  const primary = options[0];
  L.polyline(primary.coords, {
    color: "#ffffff",
    weight: 11,
    opacity: 0.95,
    lineCap: "round",
    lineJoin: "round",
    interactive: false,
  }).addTo(app.routeLayer);

  const primaryLine = L.polyline(primary.coords, {
    color: "#10b981",
    weight: 6,
    opacity: 1,
    lineCap: "round",
    lineJoin: "round",
  })
    .bindPopup(`<div class="popup-title">Recommended Route</div>
      <div class="popup-grid">
        <span>Destination</span><span>${escapeHtml(result.station_name)}</span>
        <span>Distance</span><span>${Number(primary.distance_km).toFixed(1)} km</span>
        <span>Travel</span><span>${formatDuration(primary.duration_min)}</span>
      </div>`)
    .addTo(app.routeLayer);
  boundsPoints.push(...primary.coords);

  const mid = primary.coords[Math.floor(primary.coords.length / 2)];
  if (mid) {
    L.marker(mid, { icon: routePillIcon(primary), interactive: false, zIndexOffset: 650 }).addTo(app.routeLayer);
  }

  const start = primary.coords[0];
  L.circleMarker(start, {
    radius: 8,
    color: "#ffffff",
    weight: 3,
    fillColor: "#10b981",
    fillOpacity: 1,
  })
    .bindTooltip("EV Start", { direction: "top" })
    .addTo(app.routeLayer);

  const end = primary.coords[primary.coords.length - 1];
  L.circleMarker(end, {
    radius: 15,
    color: "#10b981",
    weight: 2,
    fillColor: "#10b981",
    fillOpacity: 0.18,
    interactive: false,
  }).addTo(app.routeLayer);

  if (result.destination_lat && result.destination_lon) {
    drawDestinationMarker({
      name: result.destination_name || "Destination",
      lat: Number(result.destination_lat),
      lon: Number(result.destination_lon),
    });
  }

  renderRouteOptions();
  app.map.fitBounds(L.latLngBounds(boundsPoints).pad(0.18), { padding: [50, 50], animate: true, maxZoom: 15 });
  if (app.stationMarkers[result.station_name]) {
    setTimeout(() => app.stationMarkers[result.station_name].openPopup(), 350);
  }
}

function highlightRouteOption(index) {
  const options = app.routeOptions || [];
  if (!options[index] || !app.map || !app.routeLayer) return;
  app.activeRouteIdx = index;
  renderRouteOptions();
  drawRoute(app.lastRouteResult, options);
  app.activeRouteIdx = index;
  renderRouteOptions();
  const chosen = options[index];
  if (chosen && chosen.coords.length) {
    app.map.fitBounds(L.latLngBounds(chosen.coords).pad(0.18), { padding: [50, 50], animate: true, maxZoom: 15 });
  }
}

async function drawRouteWithOsrm(result) {
  const start = app.startPoint || { lat: result.route[0][0], lon: result.route[0][1] };
  const end = result.destination_lat && result.destination_lon
    ? { lat: Number(result.destination_lat), lon: Number(result.destination_lon) }
    : { lat: result.lat, lon: result.lon };
  const osrmRoutes = await fetchOsrmRoutes(start.lat, start.lon, end.lat, end.lon);
  if (osrmRoutes.length) {
    drawRoute(result, osrmRoutes);
  } else {
    drawRoute(result);
  }
}

function renderBatteryWarning(res) {
  const box = $("battery-warning");
  if (!box) return;
  if (!res || !res.battery_too_low) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const stop = res.must_charge_station || {};
  box.innerHTML = `
    <div class="battery-warning-title">\u26a0 ${escapeHtml(res.battery_warning || "Battery too low for direct trip")}</div>
    <div class="battery-warning-body">
      <strong>${escapeHtml(stop.stop_label || "Stop 1 (Must Charge First)")}:</strong>
      ${escapeHtml(stop.station_name || "Nearest reachable charging station")}
      &middot; ~${Number(stop.reachable_km || stop.distance_km || 0).toFixed(1)} km away
    </div>`;
  box.classList.remove("hidden");
  if (Number.isFinite(Number(stop.lat)) && Number.isFinite(Number(stop.lon)) && app.map && app.routeLayer) {
    L.circleMarker([Number(stop.lat), Number(stop.lon)], {
      radius: 14,
      color: "#ef4444",
      weight: 3,
      fillColor: "#f97316",
      fillOpacity: 0.3,
      zIndexOffset: 700,
    })
      .bindTooltip(`Stop 1 (Must Charge First): ${escapeHtml(stop.station_name || "")}`, { direction: "top", offset: [0, -12] })
      .addTo(app.routeLayer);
  }
}

/* ------------------------------------------------------------------ */
/* Google Maps-style search, live GPS & place autocomplete              */
/* ------------------------------------------------------------------ */

function nearestRoadNode(lat, lon) {
  const nodes = app.roadNodes || [];
  if (!nodes.length) return { id: "R0", name: "Chennai", lat: 13.0827, lon: 80.2707 };
  let best = nodes[0];
  let bestDist = Infinity;
  for (const node of nodes) {
    const dist = haversineKm(lat, lon, Number(node.lat), Number(node.lon));
    if (dist < bestDist) {
      bestDist = dist;
      best = node;
    }
  }
  return best;
}

function drawStartMarker(entry, isGps = false) {
  if (!app.map || !app.userLayer || !entry) return;
  app.userLayer.clearLayers();
  const html = isGps
    ? `<div class="user-location-marker"><span class="user-location-pulse"></span><span class="user-location-core"></span></div>`
    : `<div class="user-location-marker"><span class="user-location-core"></span></div>`;
  L.marker([entry.lat, entry.lon], {
    icon: L.divIcon({ className: "station-icon-wrapper", html, iconSize: [30, 30], iconAnchor: [15, 15] }),
    zIndexOffset: 600,
  })
    .bindTooltip(isGps ? `You are here (${escapeHtml(entry.nodeName || entry.node)})` : `Start: ${escapeHtml(entry.name)}`, {
      direction: "top", offset: [0, -15],
    })
    .addTo(app.userLayer);
}

function drawDestinationMarker(entry) {
  if (!app.map || !app.destLayer || !entry) return;
  app.destLayer.clearLayers();
  L.marker([entry.lat, entry.lon], {
    icon: L.divIcon({ className: "destination-pin-icon", html: "&#128205;", iconSize: [28, 28], iconAnchor: [14, 28] }),
    zIndexOffset: 550,
  })
    .bindTooltip(`Destination: ${escapeHtml(entry.name)}`, { direction: "top", offset: [0, -26] })
    .addTo(app.destLayer);
}

function hideSuggestions() {
  const box = $("place-suggestions");
  if (box) {
    box.classList.add("hidden");
    box.innerHTML = "";
  }
}

function localPlaceMatches(query) {
  const q = String(query || "").trim().toLowerCase();
  if (!q) return [];
  const pool = [
    ...(app.roadNodes || []).map((n) => ({
      title: n.name, subtitle: `Tamil Nadu highway node ${n.id}`, lat: n.lat, lon: n.lon,
    })),
    ...(app.stations || []).map((s) => ({
      title: stripStationPrefix(s.name), subtitle: "EV Charging Hub \u00b7 Tamil Nadu", lat: s.lat, lon: s.lon,
    })),
  ];
  return pool.filter((p) => p.title.toLowerCase().includes(q) || p.subtitle.toLowerCase().includes(q)).slice(0, 5);
}

function renderSuggestions(items, target) {
  const box = $("place-suggestions");
  if (!items || !items.length) {
    hideSuggestions();
    return;
  }
  box.innerHTML = items.map((item, idx) => `
    <button type="button" class="suggestion-row" data-idx="${idx}" role="option">
      <span class="suggestion-icon" aria-hidden="true">&#128337;</span>
      <span class="suggestion-text">
        <span class="suggestion-title">${escapeHtml(item.title)}</span>
        <span class="suggestion-sub">${escapeHtml(item.subtitle)}</span>
      </span>
    </button>`).join("");
  box.classList.remove("hidden");
  box.querySelectorAll(".suggestion-row").forEach((row) => {
    row.addEventListener("click", () => {
      const item = items[Number(row.dataset.idx)];
      setPlace(target, item);
      hideSuggestions();
    });
  });
}

async function fetchPlaceSuggestions(query, target) {
  const seq = ++app.suggestionSeq;
  try {
    const url = `${NOMINATIM_URL}?format=json&countrycodes=in&limit=5&q=${encodeURIComponent(query)}`;
    const response = await fetch(url, { headers: { "Accept-Language": "en" } });
    if (!response.ok) throw new Error("Nominatim unavailable");
    const rows = await response.json();
    if (seq !== app.suggestionSeq || target !== app.suggestionTarget) return;
    const items = (rows || []).map((row) => {
      const parts = String(row.display_name || "").split(",");
      return {
        title: parts[0].trim(),
        subtitle: parts.slice(1, 4).join(",").trim(),
        lat: Number(row.lat),
        lon: Number(row.lon),
      };
    }).filter((item) => Number.isFinite(item.lat) && Number.isFinite(item.lon));
    renderSuggestions(items.length ? items : localPlaceMatches(query), target);
  } catch (_) {
    if (seq === app.suggestionSeq && target === app.suggestionTarget) {
      renderSuggestions(localPlaceMatches(query), target);
    }
  }
}

function setPlace(target, place) {
  if (!place) return;
  const lat = Number(place.lat);
  const lon = Number(place.lon);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
  const node = nearestRoadNode(lat, lon);
  const entry = {
    name: friendlyPlaceName(place, target === "start" ? "Starting Point" : "Selected Map Point"),
    lat,
    lon,
    node: node.id,
    nodeName: node.name,
    isGps: Boolean(place.isGps),
    _placeToken: place._placeToken || `pin-${Date.now()}-${Math.random()}`,
  };
  if (target === "start") {
    app.startPoint = entry;
    $("start-input").value = entry.name;
    $("start-clear").classList.remove("hidden");
    drawStartMarker(entry, entry.isGps);
  } else {
    app.destPoint = entry;
    $("dest-input").value = entry.name;
    $("dest-clear").classList.remove("hidden");
    drawDestinationMarker(entry);
  }
  const hintVisible = !$("map-pick-hint").classList.contains("hidden");
  setMapPickTarget(target === "start" ? "destination" : "start", hintVisible);
  document.querySelectorAll(".quick-chip").forEach((chip) => {
    chip.classList.toggle("active", target === "dest" && chip.dataset.placeName === entry.name);
  });
  hideSuggestions();
}

function setMapPickTarget(target, showHint = true) {
  app.mapPickTarget = target;
  $("map-pick-label").textContent = target === "start" ? "starting point" : "destination";
  $("map-pick-hint").classList.toggle("hidden", !showHint);
  if (app.mapDiv) app.mapDiv.classList.toggle("map-pick-active", showHint);
}

function handleMapClick(latlng) {
  const target = app.mapPickTarget || "start";
  const lat = Number(latlng.lat);
  const lon = Number(latlng.lon);
  const label = mapClickPlaceName(lat, lon);
  const placeToken = `pin-${Date.now()}-${Math.random()}`;
  setPlace(target, { name: label, lat, lon, _placeToken: placeToken });
  showToast(`${target === "start" ? "Starting point" : "Destination"}: ${label}`);
  reverseGeocodeMapPoint(target, lat, lon, placeToken);
}

function useCurrentLocation() {
  if (!navigator.geolocation) {
    showToast("GPS is not available here. Search a place or tap the map instead.");
    return;
  }
  const button = $("use-location-btn");
  const originalHtml = button.innerHTML;
  button.disabled = true;
  button.textContent = "Finding your location\u2026";
  navigator.geolocation.getCurrentPosition(
    (position) => {
      button.disabled = false;
      button.innerHTML = originalHtml;
      const lat = position.coords.latitude;
      const lon = position.coords.longitude;
      const node = nearestRoadNode(lat, lon);
      setPlace("start", { name: "Your Current Location", lat, lon, isGps: true });
      drawStartMarker(app.startPoint, true);
      showToast(`Location found! Nearest highway node: ${node.id} \u2014 ${node.name}`);
      const boundsPoints = [[lat, lon], ...(app.stations || []).map((s) => [s.lat, s.lon])];
      if (app.map) app.map.fitBounds(L.latLngBounds(boundsPoints).pad(0.1), { padding: [40, 40], maxZoom: 13 });
    },
    () => {
      button.disabled = false;
      button.innerHTML = originalHtml;
      showToast("Could not get GPS location. Search a place or tap the map instead.");
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 0 }
  );
}

function swapPlaces() {
  const start = app.startPoint;
  const dest = app.destPoint;
  app.startPoint = dest;
  app.destPoint = start;
  $("start-input").value = dest ? friendlyPlaceName(dest, "Starting Point") : "";
  $("dest-input").value = start ? friendlyPlaceName(start, "Destination") : "";
  $("start-clear").classList.toggle("hidden", !dest);
  $("dest-clear").classList.toggle("hidden", !start);
  if (app.userLayer) app.userLayer.clearLayers();
  if (app.destLayer) app.destLayer.clearLayers();
  if (dest) drawStartMarker(dest, dest.isGps);
  if (start) drawDestinationMarker(start);
  hideSuggestions();
}

function bindSearchInput(inputId, clearId, target) {
  const input = $(inputId);
  input.addEventListener("focus", () => setMapPickTarget(target, true));
  input.addEventListener("input", () => {
    app.suggestionTarget = target;
    setMapPickTarget(target, true);
    $(clearId).classList.toggle("hidden", !input.value.trim());
    clearTimeout(app.suggestionTimer);
    const query = input.value.trim();
    if (query.length < 2) {
      hideSuggestions();
      return;
    }
    app.suggestionTimer = setTimeout(() => fetchPlaceSuggestions(query, target), 300);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape") hideSuggestions();
  });
  $(clearId).addEventListener("click", () => {
    input.value = "";
    $(clearId).classList.add("hidden");
    if (target === "start") {
      app.startPoint = null;
      if (app.userLayer) app.userLayer.clearLayers();
    } else {
      app.destPoint = null;
      if (app.destLayer) app.destLayer.clearLayers();
      document.querySelectorAll(".quick-chip").forEach((chip) => chip.classList.remove("active"));
    }
    hideSuggestions();
    input.focus();
  });
}

/* ------------------------------------------------------------------ */
/* Chart.js charts                                                     */
/* ------------------------------------------------------------------ */

function chartDefaults() {
  if (typeof Chart === "undefined") return;
  Chart.defaults.color = "#334155";
  Chart.defaults.font.family = 'Inter, "Segoe UI", system-ui, sans-serif';
  Chart.defaults.font.size = 11;
}

function todBarColors(curve, hour) {
  return (curve || []).map((item) => {
    if (item.hour === hour) return "#f97316";
    if (item.period === "COAL_PEAK") return "rgba(239, 68, 68, 0.65)";
    if (item.period === "SOLAR_PEAK") return "rgba(16, 185, 129, 0.78)";
    return "rgba(16, 185, 129, 0.48)";
  });
}

function solarPointRadii(curve, hour) {
  return (curve || []).map((item) => (item.hour === hour ? 5.5 : 0));
}

function initCharts() {
  if (typeof Chart === "undefined") return;
  chartDefaults();
  const curve = (app.data && app.data.curve_24h) || [];
  const labels = curve.map((c) => `${String(c.hour).padStart(2, "0")}:00`);

  const todCtx = $("tod-chart").getContext("2d");
  app.todChart = new Chart(todCtx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          type: "bar",
          label: "Tariff (\u20b9/kWh)",
          data: curve.map((c) => c.tariff_inr),
          backgroundColor: todBarColors(curve, app.hour),
          borderRadius: 3,
          yAxisID: "y",
          order: 2,
        },
        {
          type: "line",
          label: "Solar Factor (%)",
          data: curve.map((c) => Math.round(c.solar_factor * 100)),
          borderColor: "#f97316",
          backgroundColor: "rgba(249, 115, 22, 0.12)",
          borderWidth: 2.5,
          tension: 0.35,
          fill: true,
          pointBackgroundColor: "#f97316",
          pointRadius: solarPointRadii(curve, app.hour),
          pointHoverRadius: 5,
          yAxisID: "y1",
          order: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: { labels: { boxWidth: 10, usePointStyle: true, padding: 12 } },
        tooltip: {
          backgroundColor: "#ffffff",
          titleColor: "#0f172a",
          bodyColor: "#334155",
          borderColor: "#e2e8f0",
          borderWidth: 1,
        },
      },
      scales: {
        x: {
          ticks: { maxTicksLimit: 8, color: "#334155" },
          grid: { display: false },
        },
        y: {
          position: "left",
          beginAtZero: true,
          suggestedMax: 16,
          title: { display: true, text: "\u20b9/kWh", color: "#059669", font: { size: 10 } },
          ticks: { stepSize: 4, color: "#334155" },
          grid: { color: "#e2e8f0" },
        },
        y1: {
          position: "right",
          beginAtZero: true,
          max: 100,
          title: { display: true, text: "Solar %", color: "#f97316", font: { size: 10 } },
          ticks: { stepSize: 25, color: "#334155" },
          grid: { drawOnChartArea: false },
        },
      },
    },
  });

  const compCtx = $("comparison-chart").getContext("2d");
  app.compChart = new Chart(compCtx, {
    type: "bar",
    data: {
      labels: [["Shortest-Path", "Baseline"], ["CarbonRoute AI", "(GCN-PPO)"]],
      datasets: [
        {
          label: "CO2 (kg)",
          data: [0, 0],
          backgroundColor: ["rgba(249, 115, 22, 0.65)", "rgba(16, 185, 129, 0.70)"],
          borderRadius: 5,
          yAxisID: "y",
        },
        {
          label: "Cost (\u20b9)",
          data: [0, 0],
          backgroundColor: ["#f97316", "#10b981"],
          borderRadius: 5,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { boxWidth: 10, usePointStyle: true, padding: 12 } },
        tooltip: {
          backgroundColor: "#ffffff",
          titleColor: "#0f172a",
          bodyColor: "#334155",
          borderColor: "#e2e8f0",
          borderWidth: 1,
          callbacks: {
            label: (ctx) => ctx.dataset.yAxisID === "y1"
              ? ` ${ctx.dataset.label}: ${rupee(ctx.parsed.y)}`
              : ` ${ctx.dataset.label}: ${Number(ctx.parsed.y).toFixed(2)} kg`,
          },
        },
      },
      scales: {
        x: { ticks: { color: "#334155", font: { size: 10 } }, grid: { display: false } },
        y: {
          position: "left",
          beginAtZero: true,
          title: { display: true, text: "CO2 (kg)", color: "#059669", font: { size: 10 } },
          ticks: { color: "#334155" },
          grid: { color: "#e2e8f0" },
        },
        y1: {
          position: "right",
          beginAtZero: true,
          title: { display: true, text: "Cost (\u20b9)", color: "#f97316", font: { size: 10 } },
          ticks: { color: "#334155" },
          grid: { drawOnChartArea: false },
        },
      },
    },
  });
}

function updateTodHighlight() {
  if (!app.todChart || !app.data) return;
  const curve = app.data.curve_24h || [];
  // Refresh full dataset so charts render correctly even if initialized before data arrived.
  app.todChart.data.labels = curve.map((c) => `${String(c.hour).padStart(2, "0")}:00`);
  app.todChart.data.datasets[0].data = curve.map((c) => c.tariff_inr);
  app.todChart.data.datasets[0].backgroundColor = todBarColors(curve, app.hour);
  app.todChart.data.datasets[1].data = curve.map((c) => Math.round(c.solar_factor * 100));
  app.todChart.data.datasets[1].pointRadius = solarPointRadii(curve, app.hour);
  app.todChart.update();
}

function updateComparisonChart() {
  if (!app.compChart) return;
  const comp = app.comparison || BENCHMARK_COMPARISON;
  const base = comp.baseline || {};
  const ai = comp.ai || {};
  const savings = comp.savings || {};
  const isLive = (base.trips || 0) + (ai.trips || 0) > 0;

  app.compChart.data.datasets[0].data = [
    Number(base.total_co2_kg || 0),
    Number(ai.total_co2_kg || 0),
  ];
  app.compChart.data.datasets[1].data = [
    Number(base.total_cost_inr || 0),
    Number(ai.total_cost_inr || 0),
  ];
  app.compChart.update();

  $("comparison-caption").textContent = isLive
    ? `Live comparison \u00b7 ${base.trips || 0} baseline / ${ai.trips || 0} AI trips`
    : "Offline GCN-PPO benchmark \u00b7 run routes to log live trips";

  const co2Saved = Number(savings.co2_saved_kg || 0);
  const costSaved = Number(savings.cost_saved_inr || 0);
  const co2Pct = Number(savings.co2_saved_pct || 0);
  const costPct = Number(savings.cost_saved_pct || 0);
  $("comparison-savings").innerHTML = `
    <span>CO2 saved: ${co2Saved.toFixed(2)} kg (${co2Pct >= 0 ? "+" : ""}${co2Pct.toFixed(1)}%)</span>
    <span>Cost saved: ${rupee(costSaved)} (${costPct >= 0 ? "+" : ""}${costPct.toFixed(1)}%)</span>`;
}

/* ------------------------------------------------------------------ */
/* Rendering state                                                     */
/* ------------------------------------------------------------------ */

function renderHeaderAndKpis(data) {
  const period = data.period || "NORMAL";
  $("hour-display").textContent = `${String(app.hour).padStart(2, "0")}:00`;
  $("period-chip").textContent = periodLabel(period);
  $("period-chip").className = `period-chip ${periodClass(period)}`;

  const overloaded = (data.overload_alerts || []).length > 0 ||
    Number(data.transformer_loading_percent || 0) >= 100;
  const badge = $("grid-status-badge");
  badge.className = `status-badge ${overloaded ? "status-red" : "status-green"}`;
  $("grid-status-text").textContent = overloaded ? "OVERLOAD" : "NORMAL";
  $("footer-status").textContent = overloaded
    ? `${(data.overload_alerts || []).length} overload alert(s) at ${String(app.hour).padStart(2, "0")}:00`
    : "All systems nominal";

  const strip = $("alert-strip");
  if (overloaded) {
    const alerts = (data.overload_alerts || []).map((a) => escapeHtml(a)).join(" \u00b7 ");
    strip.textContent = `OVERLOAD ALERT: ${alerts || "Transformer loading at or above 100%"}`;
    strip.classList.remove("hidden");
  } else {
    strip.classList.add("hidden");
  }

  $("kpi-tariff").innerHTML = `${rupee(data.tariff_inr)}<span class="kpi-unit">/kWh</span>`;
  $("kpi-tariff-foot").textContent = `${periodLabel(period)} \u00b7 Indian ToD`;
  $("kpi-solar").innerHTML = `${Math.round(Number(data.solar_factor || 0) * 100)}%<span class="kpi-unit"></span>`;
  $("kpi-solar-foot").textContent = Number(data.solar_factor || 0) > 0
    ? "Tamil Nadu solar parks online" : "No solar generation";
  $("kpi-transformer").innerHTML = `${Number(data.transformer_loading_percent || 0).toFixed(1)}<span class="kpi-unit">%</span>`;
  $("kpi-transformer-foot").textContent = overloaded
    ? "33/12.66 kV transformer overloaded" : "33/12.66 kV substation";
  $("kpi-nci").innerHTML = `${Number(data.avg_nci || 0).toFixed(0)}<span class="kpi-unit">gCO2/kWh</span>`;
  $("kpi-nci-foot").textContent = (data.overload_alerts || []).length
    ? `${(data.overload_alerts || []).length} overload alert(s)`
    : (data.carbon_source && data.carbon_source !== "SIMULATED_CEF"
      ? "Live India grid + CEF tracing" : "CEF live tracing");
  renderCarbonSource(data);
}

function renderCarbonSource(data) {
  const isLive = data.carbon_source === "LIVE_API" || data.carbon_source === "LIVE_CSEP_INDIA";
  const text = isLive ? "\u25cf LIVE \u00b7 IN-GRID" : "\u25cf SIMULATED CEF";
  const sourceLabel = data.carbon_source === "LIVE_CSEP_INDIA"
    ? "CSEP Electricity & Carbon Tracker (free live India grid)"
    : `Electricity Maps ${data.live_grid_zone || "IN-SO"}`;
  const title = isLive
    ? `${sourceLabel}${data.live_carbon_updated_at ? " \u00b7 updated " + data.live_carbon_updated_at : ""} (${data.live_carbon_intensity || 0} gCO2/kWh)`
    : "Simulated IEEE 33-bus CEF fallback \u2014 live India grid feed unavailable";
  ["carbon-source-badge", "driver-carbon-pill"].forEach((id) => {
    const badge = $(id);
    if (!badge) return;
    badge.textContent = text;
    badge.title = title;
    badge.className = `carbon-pill ${isLive ? "carbon-live" : "carbon-simulated"}`;
  });
}

function renderStationTable(data) {
  const stations = data.stations || [];
  $("station-count").textContent = `${stations.length} stations`;
  $("station-table-body").innerHTML = stations.map((s) => `
    <tr data-station="${escapeHtml(s.name)}" style="cursor:pointer">
      <td class="station-name-cell">${escapeHtml(s.name)}</td>
      <td>${escapeHtml(s.grid_bus)}</td>
      <td>${Number(s.nci || 0).toFixed(1)}</td>
      <td>${rupee(s.tariff_inr)}</td>
      <td>${Number(s.voltage_pu || 0).toFixed(3)}</td>
      <td>${escapeHtml(s.queue)}</td>
      <td>${Number(s.wait_min || 0).toFixed(1)}</td>
      <td>${statusPill(s.status)}</td>
    </tr>`).join("");

  document.querySelectorAll("#station-table-body tr").forEach((row) => {
    row.addEventListener("click", () => {
      const marker = app.stationMarkers[row.dataset.station];
      if (marker && app.map) {
        app.map.setView(marker.getLatLng(), 14);
        marker.openPopup();
      }
    });
  });
}

function focusStationOnMap(stationName, zoom) {
  const marker = app.stationMarkers[stationName];
  if (!marker || !app.map) return false;
  app.map.closePopup();
  app.map.setView(marker.getLatLng(), zoom || 12);
  setTimeout(() => marker.openPopup(), 180);
  return true;
}

function publicStationIcon() {
  return L.divIcon({
    className: "public-station-icon",
    html: `<div class="public-pin"><span class="public-pin-bolt">&#9889;</span></div>`,
    iconSize: [24, 24],
    iconAnchor: [12, 12],
    popupAnchor: [0, -10],
  });
}

function publicStationPopupHtml(station) {
  const nci = Number(station.nci || 0).toFixed(1);
  const color = STATUS_COLORS[station.status] || STATUS_COLORS.RED;
  const power = station.power_kw ? `${Number(station.power_kw).toFixed(0)} kW` : "Not listed";
  return `
    <div class="popup-title">${escapeHtml(station.name)}</div>
    <div class="popup-grid">
      <span>City</span><span>${escapeHtml(station.city || "Tamil Nadu")}</span>
      <span>Operator</span><span>${escapeHtml(station.operator || "Unknown")}</span>
      <span>Type / Power</span><span>${escapeHtml(station.type || "EV Charging")} / ${escapeHtml(power)}</span>
      <span>Nearest Hub</span><span>${escapeHtml(stripStationPrefix(station.nearest_hub_name || ""))}</span>
      <span>Live CO2</span><span>${nci} gCO2/kWh</span>
      <span>Tariff</span><span>${rupee(station.tariff_inr)} / kWh</span>
      <span>Status</span><span><b class="popup-status" style="color:${color};background:${color}22;border:1px solid ${color}66">${escapeHtml(station.status || "RED")}</b></span>
    </div>
    <button type="button" class="popup-action-btn" data-set-dest-lat="${escapeHtml(station.lat)}" data-set-dest-lon="${escapeHtml(station.lon)}" data-set-dest-name="${escapeHtml(station.name)}">Set Destination</button>`;
}

function bindPopupActions(popup) {
  if (!popup || !popup.getElement) return;
  const root = popup.getElement();
  if (!root) return;
  root.querySelectorAll("[data-set-dest-lat]").forEach((btn) => {
    btn.addEventListener("click", (event) => {
      event.preventDefault();
      const name = btn.dataset.setDestName;
      const lat = Number(btn.dataset.setDestLat);
      const lon = Number(btn.dataset.setDestLon);
      setPlace("dest", { name, lat, lon });
      showToast(`Destination set: ${name}`);
      if (app.map) app.map.closePopup();
    });
  });
}

function renderPublicStations() {
  if (!app.map || !app.publicLayer) return;
  app.publicLayer.clearLayers();
  if (!app.showPublicStations) return;
  const stations = app.publicStations || [];
  stations.forEach((station) => {
    const marker = L.marker([station.lat, station.lon], { icon: publicStationIcon() });
    marker.bindPopup(publicStationPopupHtml(station));
    app.publicLayer.addLayer(marker);
  });
}

function updatePublicStationNote() {
  const note = $("public-stations-note");
  if (!note) return;
  const total = (app.publicStations || []).length;
  const source = app.publicStationSource === "LIVE_OSM" ? "Live OSM" : "TN cached dataset";
  note.textContent = app.showPublicStations
    ? `${total} public TN chargers loaded (${source})`
    : `Showing 5 Smart V2G Hubs only (${total} public chargers hidden)`;
}

function setPublicStationsVisible(visible) {
  app.showPublicStations = Boolean(visible);
  const allBtn = $("map-filter-all");
  const hubsBtn = $("map-filter-hubs");
  if (allBtn) { allBtn.classList.toggle("active", app.showPublicStations); allBtn.setAttribute("aria-pressed", String(app.showPublicStations)); }
  if (hubsBtn) { hubsBtn.classList.toggle("active", !app.showPublicStations); hubsBtn.setAttribute("aria-pressed", String(!app.showPublicStations)); }
  if (app.map && app.publicLayer) {
    if (app.showPublicStations) app.publicLayer.addTo(app.map);
    else app.map.removeLayer(app.publicLayer);
  }
  updatePublicStationNote();
  renderStationDirectory(app.data || { stations: app.stations || [] });
}

function focusPublicStation(lat, lon, name) {
  if (!app.map) return;
  const latN = Number(lat); const lonN = Number(lon);
  if (!Number.isFinite(latN) || !Number.isFinite(lonN)) return;
  if (!app.showPublicStations) setPublicStationsVisible(true);
  app.map.closePopup();
  app.map.setView([latN, lonN], 14);
  L.popup({ offset: [0, -8] })
    .setLatLng([latN, lonN])
    .setContent(`<div class="popup-title">${escapeHtml(name || "EV Charger")}</div><div class="popup-grid"><span>Location</span><span>${latN.toFixed(4)}, ${lonN.toFixed(4)}</span></div>`)
    .openOn(app.map);
}

async function loadPublicStations() {
  const note = $("public-stations-note");
  if (note) note.textContent = "Loading Tamil Nadu EV chargers…";
  try {
    const res = await fetchJson("/api/tn-stations");
    app.publicStations = Array.isArray(res.stations) ? res.stations : [];
    app.publicStationSource = res.source || "CACHED_TN_DATASET";
    renderPublicStations();
    updatePublicStationNote();
    renderStationDirectory(app.data || { stations: app.stations || [] });
  } catch (err) {
    app.publicStations = [];
    app.publicStationSource = "CACHED_TN_DATASET";
    updatePublicStationNote();
    if (note) note.textContent = "Public charger list unavailable (showing 5 hubs)";
  }
}

function renderStationDirectory(data) {
  const stations = data.stations || app.stations || [];
  const container = $("station-directory");
  if (!container) return;
  const q = String(app.directoryQuery || "").trim().toLowerCase();
  const publicStations = Array.isArray(app.publicStations) ? app.publicStations : [];
  const filteredPublic = publicStations.filter((s) => {
    if (!q) return true;
    const hay = `${s.name} ${s.city} ${s.operator} ${s.type}`.toLowerCase();
    return hay.includes(q);
  });
  const totalAll = stations.length + publicStations.length;
  const shownPublic = filteredPublic.slice(0, app.directoryLimit);
  const count = $("station-directory-count");
  if (count) count.textContent = `${totalAll} stations`;
  const summary = $("station-directory-summary");
  if (summary) {
    summary.textContent = q
      ? `Showing ${stations.length} core hubs + ${filteredPublic.length} matching public chargers (${totalAll}+ total across Tamil Nadu)`
      : `Showing ${totalAll}+ Tamil Nadu EV stations (${stations.length} Smart V2G hubs + ${publicStations.length} public chargers)`;
  }

  const hubCards = stations.map((s) => `
    <article class="station-dir-card core-hub-card" data-station="${escapeHtml(s.name)}">
      <div class="station-dir-top">
        <h3 class="station-dir-name">${escapeHtml(s.name)}</h3>
        ${statusPill(s.status)}
      </div>
      <p class="station-dir-meta"><span class="hub-tag">Smart V2G Hub</span> Grid Bus ${escapeHtml(s.grid_bus)} \u00b7 ${escapeHtml(s.road_node || "")}</p>
      <div class="station-dir-metrics">
        <div class="station-dir-metric"><span>Live CO2</span><strong>${Number(s.nci || 0).toFixed(1)} gCO2/kWh</strong></div>
        <div class="station-dir-metric"><span>Tariff</span><strong>${rupee(s.tariff_inr)} / kWh</strong></div>
        <div class="station-dir-metric"><span>Queue</span><strong>${escapeHtml(s.queue)} EVs</strong></div>
        <div class="station-dir-metric"><span>Est. Wait</span><strong>${Number(s.wait_min || 0).toFixed(1)} min</strong></div>
        <div class="station-dir-metric"><span>Capacity</span><strong>${Number(s.capacity_kw || 0).toFixed(0)} kW</strong></div>
        <div class="station-dir-metric"><span>Voltage</span><strong>${Number(s.voltage_pu || 0).toFixed(3)} p.u.</strong></div>
      </div>
      <div class="station-dir-actions">
        <button type="button" class="btn-dir" data-action="show-hub" data-station="${escapeHtml(s.name)}">Show on Map</button>
        <button type="button" class="btn-dir btn-dir-primary" data-action="dest-hub" data-idx="${escapeHtml(s.id)}">Set Destination</button>
      </div>
    </article>`).join("");

  const publicCards = shownPublic.map((s) => {
    const color = STATUS_COLORS[s.status] || STATUS_COLORS.RED;
    const power = s.power_kw ? `${Number(s.power_kw).toFixed(0)} kW` : "Not listed";
    return `
    <article class="station-dir-card public-dir-card">
      <div class="station-dir-top">
        <h3 class="station-dir-name">${escapeHtml(s.name)}</h3>
        <span class="public-tag">Public Charger</span>
      </div>
      <p class="station-dir-meta">${escapeHtml(s.city || "Tamil Nadu")} \u00b7 ${escapeHtml(s.operator || "Unknown operator")}</p>
      <div class="station-dir-metrics">
        <div class="station-dir-metric"><span>Live CO2</span><strong>${Number(s.nci || 0).toFixed(1)} gCO2/kWh</strong></div>
        <div class="station-dir-metric"><span>Tariff</span><strong>${rupee(s.tariff_inr)} / kWh</strong></div>
        <div class="station-dir-metric"><span>Type / Power</span><strong>${escapeHtml(s.type || "EV")} / ${escapeHtml(power)}</strong></div>
        <div class="station-dir-metric"><span>Nearest Hub</span><strong>${escapeHtml(stripStationPrefix(s.nearest_hub_name || ""))}</strong></div>
      </div>
      <div class="station-dir-actions">
        <button type="button" class="btn-dir" data-action="show-public" data-lat="${escapeHtml(s.lat)}" data-lon="${escapeHtml(s.lon)}" data-name="${escapeHtml(s.name)}">Show on Map</button>
        <button type="button" class="btn-dir btn-dir-primary" data-action="dest-public" data-lat="${escapeHtml(s.lat)}" data-lon="${escapeHtml(s.lon)}" data-name="${escapeHtml(s.name)}">Set Destination</button>
      </div>
    </article>`;
  }).join("");

  container.innerHTML = hubCards + publicCards;

  const loadMore = $("station-load-more");
  if (loadMore) {
    const remaining = Math.max(0, filteredPublic.length - shownPublic.length);
    loadMore.classList.toggle("hidden", remaining === 0);
    loadMore.textContent = remaining > 0 ? `Show more stations (${remaining} more)` : "Show more stations";
  }

  container.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      if (event.originalEvent) event.originalEvent._stationCardAction = true;
      const action = button.dataset.action;
      if (action === "show-hub") {
        if (app.activeView !== "driver") switchView("driver");
        focusStationOnMap(button.dataset.station, 12);
        return;
      }
      if (action === "dest-hub") {
        const station = (app.stations || [])[Number(button.dataset.idx)];
        if (!station) return;
        setPlace("dest", { name: stripStationPrefix(station.name), lat: station.lat, lon: station.lon });
        showToast(`Destination set: ${stripStationPrefix(station.name)}`);
        if (app.activeView !== "driver") switchView("driver");
        focusStationOnMap(station.name, 11);
        return;
      }
      if (action === "show-public") {
        if (app.activeView !== "driver") switchView("driver");
        focusPublicStation(button.dataset.lat, button.dataset.lon, button.dataset.name);
        return;
      }
      if (action === "dest-public") {
        setPlace("dest", { name: button.dataset.name, lat: Number(button.dataset.lat), lon: Number(button.dataset.lon) });
        showToast(`Destination set: ${button.dataset.name}`);
        if (app.activeView !== "driver") switchView("driver");
        focusPublicStation(button.dataset.lat, button.dataset.lon, button.dataset.name);
      }
    });
  });
}

function renderDriverHelpers(data) {
  app.roadNodes = data.road_nodes || [];
  app.stations = data.stations || [];
  const chips = $("quick-hub-chips");
  if (!chips) return;
  chips.innerHTML = app.stations.map((station, idx) => `
    <button type="button" class="quick-chip" data-idx="${idx}" data-place-name="${escapeHtml(stripStationPrefix(station.name))}">
      &#9889; ${escapeHtml(stripStationPrefix(station.name))}
    </button>`).join("");
  chips.querySelectorAll(".quick-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const station = app.stations[Number(chip.dataset.idx)];
      setPlace("dest", {
        name: stripStationPrefix(station.name),
        lat: station.lat,
        lon: station.lon,
      });
      showToast(`Destination: ${stripStationPrefix(station.name)}`);
    });
  });
}

function applyData(data) {
  app.data = data;
  if (typeof data.hour === "number") {
    app.hour = data.hour;
    $("hour-slider").value = String(data.hour);
  }
  if (typeof data.mode === "string") {
    app.mode = data.mode;
    $("mode-toggle").checked = data.mode === "ai";
  }
  renderHeaderAndKpis(data);
  renderStationTable(data);
  renderDriverHelpers(data);
  renderStationDirectory(data);
  renderRoadGraph(data);
  renderStations(data);
  if (!app.todChart || !app.compChart) initCharts();
  updateTodHighlight();
  updateComparisonChart();
}

/* ------------------------------------------------------------------ */
/* API actions                                                         */
/* ------------------------------------------------------------------ */

async function loadState(hour) {
  const seq = ++app.reqSeq;
  try {
    const data = await fetchJson(`/api/state?hour=${encodeURIComponent(hour)}`);
    if (seq !== app.reqSeq) return; // Ignore stale responses from rapid slider moves.
    applyData(data);
  } catch (err) {
    showToast(`Failed to load grid state: ${err.message}`);
  }
}

async function toggleMode(mode) {
  const checkbox = $("mode-toggle");
  try {
    const res = await fetchJson("/api/toggle", {
      method: "POST",
      body: JSON.stringify({ mode }),
    });
    app.mode = res.mode || mode;
    checkbox.checked = app.mode === "ai";
    if (res.comparison) {
      app.comparison = res.comparison;
      updateComparisonChart();
    }
    if (res.state) applyData(res.state);
  } catch (err) {
    checkbox.checked = app.mode === "ai";
    showToast(`Mode toggle failed: ${err.message}`);
  }
}

async function findBestStation() {
  const button = $("find-route-btn");
  const originalHtml = button.innerHTML;
  const driverMode = (document.querySelector('input[name="driver-mode"]:checked') || {}).value || "eco";
  updateRangeEstimate();
  const payload = {
    start_node: app.startPoint ? app.startPoint.node : "R0",
    soc: Number($("soc-slider").value) / 100,
    vehicle_type: selectedVehicle(),
    driver_mode: driverMode,
    is_emergency: $("emergency-toggle").checked,
    hour: app.hour,
  };
  if (app.destPoint) payload.dest_node = app.destPoint.node;

  button.disabled = true;
  button.textContent = "Finding the best station\u2026";
  try {
    const res = await fetchJson("/api/route", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const r = res.route_result || {};
    const savings = res.savings_vs_baseline || {};

    $("result-mode-label").textContent = res.mode === "ai"
      ? "CARBONROUTE AI RECOMMENDATION" : "SHORTEST-PATH BASELINE RECOMMENDATION";
    $("result-station").textContent = r.station_name || "Unknown";
    $("result-status").className = `pill pill-${String(r.status || "RED").toLowerCase()}`;
    $("result-status").textContent = r.status || "RED";
    $("result-distance").textContent = `${Number(r.distance_km || 0).toFixed(2)} km`;
    $("result-rate").textContent = r.charge_rate_kw || "0 kW";
    $("result-wait").textContent = `${Number(r.wait_min || 0).toFixed(1)} min`;
    $("result-cost").textContent = rupee(r.cost_inr);
    $("result-co2").textContent = `${Number(r.co2_kg || 0).toFixed(3)} kg`;
    $("result-nci").textContent = `${Number(r.nci || 0).toFixed(1)} gCO2/kWh`;

    const costSaved = Number(savings.cost_saved_inr || 0);
    const co2Saved = Number(savings.co2_saved_kg || 0);
    const costChip = $("result-save-cost");
    const co2Chip = $("result-save-co2");
    costChip.textContent = `${rupee(Math.abs(costSaved))} ${costSaved >= 0 ? "saved" : "extra"}`;
    costChip.className = `saving-chip${costSaved < 0 ? " negative" : ""}`;
    co2Chip.textContent = `${Math.abs(co2Saved).toFixed(3)} kg CO2 ${co2Saved >= 0 ? "saved" : "extra"}`;
    co2Chip.className = `saving-chip${co2Saved < 0 ? " negative" : ""}`;

    $("route-result").classList.remove("hidden");
    renderBatteryWarning(res);
    await drawRouteWithOsrm(r);

    // Refresh comparison chart with newly logged trip and updated grid state.
    const stateRes = await fetchJson(`/api/state?hour=${encodeURIComponent(app.hour)}`);
    applyData(stateRes);
    if (app.comparison) updateComparisonChart();
  } catch (err) {
    showToast(`Routing failed: ${err.message}`);
  } finally {
    button.disabled = false;
    button.innerHTML = originalHtml;
  }
}

/* ------------------------------------------------------------------ */
/* Event wiring & bootstrap                                            */
/* ------------------------------------------------------------------ */

function isOperatorAuthenticated() {
  try {
    return sessionStorage.getItem(OPERATOR_AUTH_KEY) === "1";
  } catch (_) {
    return false;
  }
}

function applyAuthUi() {
  const authed = isOperatorAuthenticated();
  $("tab-control").classList.toggle("hidden", !authed);
  $("operator-only-controls").classList.toggle("hidden", !authed);
  $("operator-login-btn").classList.toggle("hidden", authed);
  $("operator-logout-btn").classList.toggle("hidden", !authed);
  $("tab-driver").classList.toggle("driver-badge", !authed);
  if (!authed && app.activeView === "control") {
    switchView("driver");
  }
}

function openOperatorModal() {
  const modal = $("operator-modal");
  $("operator-username").value = "";
  $("operator-password").value = "";
  $("operator-error").classList.add("hidden");
  modal.classList.remove("hidden");
  setTimeout(() => $("operator-username").focus(), 30);
}

function closeOperatorModal() {
  $("operator-modal").classList.add("hidden");
}

function handleOperatorLogin(event) {
  event.preventDefault();
  const username = $("operator-username").value.trim();
  const password = $("operator-password").value;
  if (username !== OPERATOR_CREDENTIALS.username || password !== OPERATOR_CREDENTIALS.password) {
    $("operator-error").classList.remove("hidden");
    return;
  }
  try {
    sessionStorage.setItem(OPERATOR_AUTH_KEY, "1");
  } catch (_) {
    // Session storage unavailable: authorize for this page load only.
  }
  closeOperatorModal();
  applyAuthUi();
  switchView("control");
}

function handleOperatorLogout() {
  try {
    sessionStorage.removeItem(OPERATOR_AUTH_KEY);
  } catch (_) {
    // Ignore storage errors.
  }
  applyAuthUi();
  switchView("driver");
}

function switchView(view) {
  if (view === "control" && !isOperatorAuthenticated()) {
    openOperatorModal();
    return;
  }
  app.activeView = view;
  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.view === view);
  });
  $("view-control").classList.toggle("hidden", view !== "control");
  $("view-driver").classList.toggle("hidden", view !== "driver");
  moveMapToView(view);
  if (app.todChart) app.todChart.resize();
  if (app.compChart) app.compChart.resize();
}

function bindEvents() {
  document.querySelectorAll(".view-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchView(tab.dataset.view));
  });

  $("operator-login-btn").addEventListener("click", openOperatorModal);
  $("operator-logout-btn").addEventListener("click", handleOperatorLogout);
  $("operator-modal-close").addEventListener("click", closeOperatorModal);
  $("operator-modal").addEventListener("click", (event) => {
    if (event.target === $("operator-modal")) closeOperatorModal();
  });
  $("operator-login-form").addEventListener("submit", handleOperatorLogin);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !$("operator-modal").classList.contains("hidden")) {
      closeOperatorModal();
    }
  });

  const slider = $("hour-slider");
  slider.addEventListener("input", () => {
    app.hour = Number(slider.value);
    $("hour-display").textContent = `${String(app.hour).padStart(2, "0")}:00`;
    clearTimeout(app.hourTimer);
    app.hourTimer = setTimeout(() => loadState(app.hour), 110);
  });

  $("mode-toggle").addEventListener("change", (event) => {
    toggleMode(event.target.checked ? "ai" : "baseline");
  });

  $("export-btn").href = `${API_BASE}/api/export-pdf`;

  $("soc-slider").addEventListener("input", () => {
    $("soc-display").textContent = `\ud83d\udd0b ${$("soc-slider").value}%`;
    updateRangeEstimate();
  });

  bindSearchInput("start-input", "start-clear", "start");
  bindSearchInput("dest-input", "dest-clear", "dest");
  $("use-location-btn").addEventListener("click", useCurrentLocation);
  $("swap-btn").addEventListener("click", swapPlaces);
  $("map-pick-cancel").addEventListener("click", () => setMapPickTarget(app.mapPickTarget, false));
  document.querySelectorAll(".vehicle-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".vehicle-pill").forEach((p) => {
        p.classList.toggle("active", p === pill);
        p.setAttribute("aria-pressed", p === pill ? "true" : "false");
      });
      updateRangeEstimate();
    });
  });
  document.addEventListener("click", (event) => {
    const box = $("place-suggestions");
    if (box && !box.contains(event.target) &&
        event.target !== $("start-input") && event.target !== $("dest-input")) {
      hideSuggestions();
    }
  });

  $("find-route-btn").addEventListener("click", findBestStation);

  const mapAll = $("map-filter-all");
  const mapHubs = $("map-filter-hubs");
  if (mapAll) mapAll.addEventListener("click", () => setPublicStationsVisible(true));
  if (mapHubs) mapHubs.addEventListener("click", () => setPublicStationsVisible(false));

  const search = $("station-search-input");
  if (search) {
    search.addEventListener("input", () => {
      app.directoryQuery = search.value || "";
      app.directoryLimit = 24;
      renderStationDirectory(app.data || { stations: app.stations || [] });
    });
  }
  const loadMore = $("station-load-more");
  if (loadMore) {
    loadMore.addEventListener("click", () => {
      app.directoryLimit += 24;
      renderStationDirectory(app.data || { stations: app.stations || [] });
    });
  }
}

async function bootstrap() {
  initMap();
  initCharts();
  bindEvents();
  updateRangeEstimate();
  applyAuthUi();
  switchView("driver");
  await loadState(app.hour);
  loadPublicStations();
  try {
    // Retrieve comparison metrics (and keep the checkbox in sync) without flipping mode.
    const res = await fetchJson("/api/toggle", {
      method: "POST",
      body: JSON.stringify({ mode: $("mode-toggle").checked ? "ai" : "baseline" }),
    });
    if (res.comparison) {
      app.comparison = res.comparison;
      updateComparisonChart();
    }
    if (res.state) applyData(res.state);
  } catch (err) {
    // Keep benchmark values visible even when the toggle endpoint is unreachable.
    updateComparisonChart();
  }
  // Ensure benchmark bars render even when no live trips have been logged yet.
  updateComparisonChart();
}

document.addEventListener("DOMContentLoaded", bootstrap);
