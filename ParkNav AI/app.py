import json
import os
import math
import random
import datetime
import urllib.request
import urllib.parse
from flask import Flask, jsonify, request, render_template
from flask_cors import CORS
from rl.q_agent import ParkingQAgent

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_PATH = os.path.join(BASE_DIR, 'parking_reports.json')
KNOWN_SPOTS_PATH = os.path.join(BASE_DIR, 'known_parking_spots.json')
QTABLE_PATH = os.path.join(BASE_DIR, 'qtable.json')

# ---------------------------------------------------------------------------
# Bootstrap RL agent
# ---------------------------------------------------------------------------
agent = ParkingQAgent(qtable_path=QTABLE_PATH)
agent.pre_train(episodes=5000)

# ---------------------------------------------------------------------------
# Hardcoded SRM Parking Spots
# ---------------------------------------------------------------------------
SRM_CENTER_LAT = 12.8231
SRM_CENTER_LNG = 80.0424
SRM_RADIUS_M = 2000  # 2 km

SRM_PARKING_SPOTS = [
    {
        "id": "srm_1",
        "name": "Clock Tower Parking",
        "lat": 12.823697,
        "lng": 80.044885,
        "type": "open",
        "location_type": "university"
    },
    {
        "id": "srm_2",
        "name": "FabLab Parking",
        "lat": 12.822285,
        "lng": 80.044896,
        "type": "open",
        "location_type": "university"
    },
    {
        "id": "srm_3",
        "name": "Main Gate Parking Complex",
        "lat": 12.823442,
        "lng": 80.040861,
        "type": "open",
        "location_type": "university"
    },
    {
        "id": "srm_4",
        "name": "Law School Parking",
        "lat": 12.825859,
        "lng": 80.045562,
        "type": "open",
        "location_type": "university"
    },
    {
        "id": "srm_5",
        "name": "Chemistry Block Parking",
        "lat": 12.824396,
        "lng": 80.043560,
        "type": "open",
        "location_type": "university"
    },
    {
        "id": "srm_6",
        "name": "SRM Global Hospital Parking",
        "lat": 12.823215,
        "lng": 80.047600,
        "type": "open",
        "location_type": "hospital"
    }
]

# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------

def _load_json(path):
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return []


def _save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Geo helpers
# ---------------------------------------------------------------------------

SPOT_NAMES_FALLBACK = [
    "Nearby Parking Zone A",
    "Street Parking Lot B",
    "Public Parking Area C",
    "Open Parking Ground D",
]


def _offset_coord(lat, lng, dist_m, bearing_deg):
    R = 6_371_000
    bearing = math.radians(bearing_deg)
    lat1 = math.radians(lat)
    lng1 = math.radians(lng)
    lat2 = math.asin(
        math.sin(lat1) * math.cos(dist_m / R) +
        math.cos(lat1) * math.sin(dist_m / R) * math.cos(bearing)
    )
    lng2 = lng1 + math.atan2(
        math.sin(bearing) * math.sin(dist_m / R) * math.cos(lat1),
        math.cos(dist_m / R) - math.sin(lat1) * math.sin(lat2)
    )
    return round(math.degrees(lat2), 6), round(math.degrees(lng2), 6)


def _haversine(lat1, lng1, lat2, lng2):
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _enrich_spot(spot, dest_lat, dest_lng, hour):
    """Add RL prediction fields to a spot dict."""
    loc_type = spot.get('location_type', 'generic')
    prediction = agent.get_prediction(loc_type, hour)

    variance = random.randint(-12, 12)
    avail = max(0, min(100, prediction['availability_percent'] + variance))

    if avail > 65:
        status = 'high'
    elif avail > 35:
        status = 'medium'
    else:
        status = 'low'

    confidence = max(55, min(97, prediction['confidence'] + random.randint(-6, 6)))

    spot['distance_meters'] = round(_haversine(dest_lat, dest_lng, spot['lat'], spot['lng']))
    spot['availability_percent'] = avail
    spot['status'] = status
    spot['confidence'] = confidence
    return spot


# ---------------------------------------------------------------------------
# STEP 1 — Check if near SRM University
# ---------------------------------------------------------------------------

def _is_near_srm(lat, lng):
    return _haversine(lat, lng, SRM_CENTER_LAT, SRM_CENTER_LNG) <= SRM_RADIUS_M


def _get_srm_spots(dest_lat, dest_lng, hour):
    import copy
    spots = []
    for i, raw in enumerate(SRM_PARKING_SPOTS):
        spot = copy.deepcopy(raw)
        spot['id'] = raw['id']
        spot['source'] = 'verified'
        _enrich_spot(spot, dest_lat, dest_lng, hour)
        spots.append(spot)
    spots.sort(key=lambda s: s['distance_meters'])
    return spots


# ---------------------------------------------------------------------------
# STEP 2 — Query Overpass API for real OSM parking
# ---------------------------------------------------------------------------

OVERPASS_URL = 'https://overpass-api.de/api/interpreter'

def _query_overpass(lat, lng):
    query = f"""[out:json][timeout:8];
(
  node["amenity"="parking"](around:1000,{lat},{lng});
  way["amenity"="parking"](around:1000,{lat},{lng});
);
out center;"""

    try:
        data_bytes = urllib.parse.urlencode({'data': query}).encode('utf-8')
        req = urllib.request.Request(OVERPASS_URL, data=data_bytes, method='POST')
        req.add_header('User-Agent', 'ParkNavAI/1.0')
        with urllib.request.urlopen(req, timeout=10) as resp:
            result = json.loads(resp.read().decode('utf-8'))
        return result.get('elements', [])
    except Exception as e:
        print(f"[Overpass] Query failed: {e}")
        return []


def _get_osm_spots(dest_lat, dest_lng, hour):
    elements = _query_overpass(dest_lat, dest_lng)
    if not elements:
        return []

    spots = []
    for i, elem in enumerate(elements[:8]):  # cap at 8
        # Nodes have lat/lon directly; ways have center
        if elem['type'] == 'node':
            s_lat = elem.get('lat', 0)
            s_lng = elem.get('lon', 0)
        else:
            center = elem.get('center', {})
            s_lat = center.get('lat', 0)
            s_lng = center.get('lon', 0)

        if s_lat == 0 or s_lng == 0:
            continue

        tags = elem.get('tags', {})
        name = tags.get('name', f"OSM Parking #{i + 1}")
        parking_type = tags.get('parking', tags.get('parking:type', 'surface'))

        spot = {
            'id': f"osm_{elem.get('id', i)}",
            'name': name,
            'lat': round(s_lat, 6),
            'lng': round(s_lng, 6),
            'type': parking_type,
            'location_type': 'generic',
            'source': 'osm',
        }
        _enrich_spot(spot, dest_lat, dest_lng, hour)
        spots.append(spot)

    spots.sort(key=lambda s: s['distance_meters'])
    return spots[:6]  # max 6


# ---------------------------------------------------------------------------
# STEP 3 — Simulated fallback
# ---------------------------------------------------------------------------

def _generate_simulated_spots(dest_lat, dest_lng, hour, location_type):
    prediction = agent.get_prediction(location_type, hour)
    bearings = [30, 120, 210, 300]
    distances = [200, 350, 420, 500]
    spots = []

    for i in range(4):
        dist = distances[i] + random.randint(-50, 50)
        bearing = bearings[i] + random.uniform(-20, 20)
        s_lat, s_lng = _offset_coord(dest_lat, dest_lng, dist, bearing)

        spot = {
            'id': f"sim_{i + 1}",
            'name': SPOT_NAMES_FALLBACK[i],
            'lat': s_lat,
            'lng': s_lng,
            'type': 'surface',
            'location_type': location_type,
            'source': 'simulated',
        }
        _enrich_spot(spot, dest_lat, dest_lng, hour)
        spots.append(spot)

    spots.sort(key=lambda s: s['distance_meters'])
    return spots


# ---------------------------------------------------------------------------
# Collect all known spots (hardcoded + community) for distance checks
# ---------------------------------------------------------------------------

def _all_known_spots():
    """Return lat/lng of all hardcoded SRM spots + community spots."""
    coords = [(s['lat'], s['lng']) for s in SRM_PARKING_SPOTS]
    community = _load_json(KNOWN_SPOTS_PATH)
    for s in community:
        coords.append((s['lat'], s['lng']))
    return coords


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/parking/nearby')
def parking_nearby():
    """
    3-step priority parking lookup:
      1. SRM hardcoded (if within 2km)
      2. Overpass API (real OSM data)
      3. Simulated fallback
    """
    try:
        lat = float(request.args.get('lat', 20.5937))
        lng = float(request.args.get('lng', 78.9629))
        location_type = request.args.get('location_type', 'generic')
        hour = int(request.args.get('hour', datetime.datetime.now().hour))

        prediction = agent.get_prediction(location_type, hour)
        source = 'simulated'
        spots = []

        # STEP 1 — SRM hardcoded
        if _is_near_srm(lat, lng):
            spots = _get_srm_spots(lat, lng, hour)
            source = 'verified'

        # STEP 2 — Overpass API
        if not spots:
            spots = _get_osm_spots(lat, lng, hour)
            if spots:
                source = 'osm'

        # STEP 3 — Simulated fallback
        if not spots:
            spots = _generate_simulated_spots(lat, lng, hour, location_type)
            source = 'simulated'

        return jsonify({
            'success': True,
            'prediction': prediction,
            'spots': spots,
            'source': source,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/predict')
def predict():
    try:
        location_type = request.args.get('location_type', 'generic')
        hour = int(request.args.get('hour', datetime.datetime.now().hour))
        result = agent.get_prediction(location_type, hour)
        return jsonify({'success': True, 'data': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/feedback', methods=['POST'])
def feedback():
    """
    Accept crowdsourced parking feedback.
    Extra: if report is >100m from any known spot, treat as NEW spot discovery.
    After 3+ reports at same grid cell → save to known_parking_spots.json.
    """
    try:
        data = request.get_json(force=True)
        lat = float(data.get('lat', 0))
        lng = float(data.get('lng', 0))
        fb_status = data.get('status', 'available')
        hour = int(data.get('hour', datetime.datetime.now().hour))
        location_type = data.get('location_type', 'generic')
        is_new_spot = data.get('is_new_spot', False)

        # 1. Save report
        reports = _load_json(REPORTS_PATH)
        report = {
            'lat': round(lat, 5),
            'lng': round(lng, 5),
            'status': fb_status,
            'hour': hour,
            'location_type': location_type,
            'timestamp': datetime.datetime.now().isoformat(),
            'is_new_spot': is_new_spot,
        }
        reports.append(report)
        _save_json(REPORTS_PATH, reports)

        # 2. Update Q-table
        new_confidence = agent.update(location_type, hour, fb_status)

        # 3. Check if location is >100m from any known spot
        known_coords = _all_known_spots()
        is_far_from_known = True
        for (kl, kg) in known_coords:
            if _haversine(lat, lng, kl, kg) <= 100:
                is_far_from_known = False
                break

        new_spot_discovered = False

        # 4. Grid-based aggregation for community spots
        grid_lat = round(lat, 3)
        grid_lng = round(lng, 3)
        nearby_count = sum(
            1 for r in reports
            if round(r['lat'], 3) == grid_lat and round(r['lng'], 3) == grid_lng
        )

        if nearby_count >= 3:
            known = _load_json(KNOWN_SPOTS_PATH)
            already = any(
                round(s['lat'], 3) == grid_lat and round(s['lng'], 3) == grid_lng
                for s in known
            )
            if not already:
                grid_reports = [
                    r for r in reports
                    if round(r['lat'], 3) == grid_lat and round(r['lng'], 3) == grid_lng
                ]
                statuses = [r['status'] for r in grid_reports]
                dominant = max(set(statuses), key=statuses.count)

                known.append({
                    'lat': round(lat, 5),
                    'lng': round(lng, 5),
                    'name': f"Community Verified Spot #{len(known) + 1}",
                    'reports': nearby_count,
                    'dominant_status': dominant,
                    'location_type': location_type,
                    'first_reported': grid_reports[0]['timestamp'],
                    'last_reported': report['timestamp'],
                })
                _save_json(KNOWN_SPOTS_PATH, known)
                new_spot_discovered = True

        return jsonify({
            'success': True,
            'message': 'Thanks! AI is learning from your report.',
            'new_confidence': new_confidence,
            'total_reports_here': nearby_count,
            'is_new_location': is_far_from_known,
            'new_spot_discovered': new_spot_discovered,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/learned-spots')
def learned_spots():
    spots = _load_json(KNOWN_SPOTS_PATH)
    return jsonify({'success': True, 'spots': spots})


@app.route('/api/health')
def health():
    reports = _load_json(REPORTS_PATH)
    known = _load_json(KNOWN_SPOTS_PATH)
    q_stats = agent.get_stats()
    return jsonify({
        'success': True,
        'q_table': q_stats,
        'total_reports': len(reports),
        'learned_spots_count': len(known),
        'srm_spots': len(SRM_PARKING_SPOTS),
        'status': 'healthy',
    })


# ---------------------------------------------------------------------------
if __name__ == '__main__':
    app.run(debug=True, port=5000)
