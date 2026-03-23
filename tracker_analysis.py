"""
Q1 - Ground Based Tracker Analysis
Srinidhi Sundaram | Mission Design Engineer Assignment

Chosen sensor: Ground-based tracker (Svalbard, Norway)
Checks crossing events and visible events for a given TLE over 24 hours.

Run: pip install skyfield numpy
     python tracker_analysis.py
"""

import numpy as np
from skyfield.api import load, wgs84, EarthSatellite
from datetime import datetime, timezone


# TLE of the object to track
TLE_L1 = "1 63223U 25052P   25244.59601767  .00010814  00000-0  51235-3 0  9991"
TLE_L2 = "2 63223  97.4217 137.0451 0006365  74.2830 285.9107 15.19475170 25990"

# Svalbard ground station
LAT =  78.9066   # deg N
LON =  11.88916  # deg E
ALT =  380       # meters MSL

# FOR = 70 deg from zenith, min elevation = 20 deg
ELEV_MIN = 20.0

# civil twilight threshold for "station is night"
NIGHT_THRESH = -6.0

# simulation: 24h from epoch, 10s steps
START   = datetime(2025, 9, 1, tzinfo=timezone.utc)
STEP    = 10
N_STEPS = int(86400 / STEP)


# ---- setup ----
ts      = load.timescale()
sat     = EarthSatellite(TLE_L1, TLE_L2, "63223", ts)
station = wgs84.latlon(LAT, LON, elevation_m=ALT)
eph     = load("de421.bsp")
sun     = eph["sun"]
earth   = eph["earth"]

t0    = ts.from_datetime(START)
times = ts.tt_jd(t0.tt + np.arange(N_STEPS) * STEP / 86400.0)


# ---- compute elevation, sunlit, night flags ----
print("Propagating orbit...")
alt, _, _ = (sat - station).at(times).altaz()
elev = alt.degrees

print("Checking satellite illumination...")
sunlit = sat.at(times).is_sunlit(eph)

print("Checking station lighting...")
sun_alt, _, _ = (sun - (earth + station)).at(times).altaz()
sun_elev = sun_alt.degrees

min_sun = float(np.min(sun_elev))
print(f"  Min sun elevation at station over 24h: {min_sun:.2f} deg")
if min_sun > NIGHT_THRESH:
    print(f"  Sun never drops below {NIGHT_THRESH} deg, station never reaches civil night.")
    print(f"  Consistent with Svalbard Midnight Sun tapering off in early September (78.9 N).")

in_night = sun_elev < NIGHT_THRESH
passes   = elev >= ELEV_MIN
detected = passes & sunlit & in_night


# ---- group consecutive True values into events ----
def find_events(mask, times, elev):
    events = []
    i = 0
    while i < len(mask):
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < len(mask) and mask[j]:
            j += 1
        events.append({
            "start" : times[i].utc_datetime(),
            "end"   : times[j-1].utc_datetime(),
            "dur"   : (j - i) * STEP,
            "peak"  : float(np.max(elev[i:j]))
        })
        i = j
    return events


crossings = find_events(passes,   times, elev)
visible   = find_events(detected, times, elev)


# ---- print results ----
def show(title, events, note):
    print("\n" + "="*60)
    print(title)
    print(f"  [{note}]")
    print("="*60)
    if not events:
        print("  None found in this 24-hour window.")
        return
    print(f"  Total: {len(events)}\n")
    for i, ev in enumerate(events, 1):
        ts_ = ev["start"].strftime("%Y-%m-%d %H:%M:%S")
        te_ = ev["end"].strftime("%H:%M:%S")
        print(f"  #{i}  {ts_} to {te_} UTC")
        print(f"       duration: {ev['dur']}s ({ev['dur']/60:.1f} min)   peak elev: {ev['peak']:.1f} deg")


show("CROSSING EVENTS  (elev >= 20 deg)", crossings,
     "object geometrically passes through field of regard")

show("VISIBLE EVENTS  (crossing + sunlit + station night)", visible,
     "object is actually detectable")

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"  Crossings : {len(crossings)}")
print(f"  Visible   : {len(visible)}")
if crossings:
    total = sum(e["dur"] for e in crossings)
    print(f"  Total crossing time : {total}s ({total/60:.1f} min)")


# ---- plot elevation profile ----
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    hrs = np.arange(N_STEPS) * STEP / 3600.0

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(hrs, elev, color="steelblue", linewidth=0.8, label="Elevation")
    ax.axhline(ELEV_MIN, color="red", linestyle="--", linewidth=0.9, label=f"Min elevation ({ELEV_MIN} deg)")

    for ev in crossings:
        t_s = (ev["start"] - START.replace(tzinfo=timezone.utc)).total_seconds() / 3600
        t_e = (ev["end"]   - START.replace(tzinfo=timezone.utc)).total_seconds() / 3600
        ax.axvspan(t_s, t_e, alpha=0.25, color="green")

    green_patch = mpatches.Patch(color="green", alpha=0.4, label="Crossing window")
    ax.legend(handles=[ax.lines[0], ax.lines[1], green_patch], fontsize=9)

    ax.set_xlabel("Time since epoch (hours)", fontsize=10)
    ax.set_ylabel("Elevation (deg)", fontsize=10)
    ax.set_title("Satellite 63223 - Elevation as seen from Svalbard | 2025-09-01 UTC", fontsize=11)
    ax.set_xlim(0, 24)
    ax.set_ylim(-10, 95)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("elevation_profile.png", dpi=150)
    print("\nPlot saved: elevation_profile.png")
    plt.show()
except ImportError:
    print("\n(matplotlib not installed, skipping plot)")

print("\nAssumptions:")
print("  1. FOR = 70 deg from zenith, elevation threshold = 20 deg")
print("  2. Night = sun elev < -6 deg at station (civil twilight)")
print("  3. Sunlit = outside Earth umbral shadow (skyfield built-in)")
print("  4. Step = 10s  (LEO passes ~5 min, no events missed)")
print("  5. SGP4 propagation via skyfield EarthSatellite")
print("  6. Atmospheric refraction ignored (< 0.1 deg effect at 20 deg elev)")

'''
quick note on the orbital behavior:
inclination is 97.4 deg, thats a sun-synchronous orbit (SSO). these are
designed to precess ~0.9856 deg/day to stay fixed relative to the sun, which
is why the passes cluster in the morning hours.

the ~11 hour gap between pass 7 and pass 8 is not a bug. after the morning
cluster the ground track drifts west and just misses Svalbard for several
orbits before coming back into view around hour 21.
'''