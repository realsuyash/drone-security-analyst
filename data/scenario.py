"""Generate a deterministic 24-hour simulated property drone patrol dataset.

Produces:
- data/frames.json: ~60 chronological video frame records with descriptions and detections
- data/telemetry.json: matching drone telemetry (zone, altitude_m, battery_pct, speed)

Run directly to regenerate the JSON fixtures:
    python -m data.scenario
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCENARIO_DATE = "2026-06-15"
DATA_DIR = Path(__file__).resolve().parent
FRAMES_PATH = DATA_DIR / "frames.json"
TELEMETRY_PATH = DATA_DIR / "telemetry.json"

PATROL_ZONES = ("main gate", "garage", "driveway", "perimeter fence", "backyard")


@dataclass(frozen=True)
class FrameSpec:
    """Compact blueprint for a single simulated patrol frame and telemetry sample."""

    hhmm: str
    zone: str
    description: str
    detections: list[dict[str, Any]]
    altitude_m: float
    battery_pct: float
    speed: float


def _detection(
    object_type: str,
    color: str,
    make_model: str,
    zone: str,
    count: int = 1,
) -> dict[str, Any]:
    """Build a structured detection dictionary."""
    return {
        "object_type": object_type,
        "color": color,
        "make_model": make_model,
        "zone": zone,
        "count": count,
    }


def build_scenario_specs() -> list[FrameSpec]:
    """Return 60 chronological frame specs covering 24 hours with planted security events."""
    loiter_det = _detection("person", "dark", "unknown", "main gate")
    f150_gate = _detection("truck", "blue", "Ford F150", "main gate")
    f150_drive = _detection("truck", "blue", "Ford F150", "driveway")
    f150_garage = _detection("truck", "blue", "Ford F150", "garage")
    white_van = _detection("van", "white", "unknown", "perimeter fence")
    delivery = _detection("person", "brown", "delivery courier", "front door")
    passerby = _detection("person", "gray", "passerby", "main gate")

    return [
        # --- Midnight loitering event (00:00 - 00:10, 6 consecutive frames) ---
        FrameSpec("00:00", "main gate", "Person in dark clothing standing near the main gate", [loiter_det], 28.0, 92.0, 1.2),
        FrameSpec("00:01", "main gate", "Person in dark clothing pacing slowly at the main gate", [loiter_det], 28.2, 91.0, 0.8),
        FrameSpec("00:02", "main gate", "Person in dark clothing lingering beside the main gate keypad", [loiter_det], 27.8, 90.0, 0.6),
        FrameSpec("00:04", "main gate", "Person in dark clothing still waiting near the main gate", [loiter_det], 28.0, 89.0, 0.5),
        FrameSpec("00:07", "main gate", "Person in dark clothing crouching near the main gate post", [loiter_det], 27.5, 87.5, 0.5),
        FrameSpec("00:10", "main gate", "Person in dark clothing walking slowly along the main gate", [loiter_det], 28.1, 86.0, 1.1),
        # --- Night routine patrol ---
        FrameSpec("00:45", "driveway", "Night patrol over driveway, area clear", [], 30.0, 81.0, 4.5),
        FrameSpec("01:15", "garage", "Night patrol over garage, doors secured and clear", [], 29.0, 76.0, 4.2),
        FrameSpec("01:45", "perimeter fence", "Night patrol along perimeter fence, no movement detected", [], 31.0, 71.0, 5.0),
        FrameSpec("02:15", "backyard", "Night patrol over backyard lawn, area quiet", [], 30.5, 66.0, 4.8),
        FrameSpec("02:45", "main gate", "Night patrol checking main gate, gate closed and clear", [], 29.5, 61.0, 4.4),
        # --- Unknown white van at perimeter fence at 03:00 ---
        FrameSpec("03:00", "perimeter fence", "Unknown white van parked alongside the perimeter fence", [white_van], 26.5, 58.0, 1.4),
        FrameSpec("03:02", "perimeter fence", "Unknown white van idling near the perimeter fence", [white_van], 26.0, 57.0, 0.9),
        # --- Late night to dawn patrol ---
        FrameSpec("03:30", "perimeter fence", "Perimeter fence clear after unknown vehicle departure", [], 30.0, 53.0, 4.6),
        FrameSpec("04:00", "backyard", "Night patrol over backyard, no activity", [], 31.0, 48.0, 4.5),
        FrameSpec("04:30", "driveway", "Night patrol over driveway, empty pavement", [], 29.5, 43.0, 4.2),
        FrameSpec("05:00", "main gate", "Early dawn patrol at main gate, road clear", [], 29.0, 38.0, 4.0),
        FrameSpec("05:30", "garage", "Early dawn patrol returning to dock near garage", [], 25.0, 33.0, 2.5),
        # --- Recharged morning patrol ---
        FrameSpec("06:00", "perimeter fence", "Morning patrol along perimeter fence after battery recharge", [], 30.0, 96.0, 4.8),
        FrameSpec("06:30", "backyard", "Morning patrol over backyard garden, area clear", [], 31.5, 91.0, 4.6),
        FrameSpec("07:00", "driveway", "Morning patrol over driveway, no vehicles present", [], 29.5, 86.0, 4.3),
        FrameSpec("07:30", "main gate", "Morning patrol at main gate, gate closed", [], 29.0, 81.0, 4.1),
        # --- Blue Ford F150 Visit 1 (morning: 08:00 - 08:05) ---
        FrameSpec("08:00", "main gate", "Blue Ford F150 pickup truck entering through the main gate", [f150_gate], 28.0, 78.0, 2.2),
        FrameSpec("08:02", "driveway", "Blue Ford F150 pickup truck driving up the driveway", [f150_drive], 27.5, 77.0, 2.8),
        FrameSpec("08:05", "garage", "Blue Ford F150 pickup truck parked in front of the garage", [f150_garage], 26.5, 76.0, 1.2),
        # --- Mid-morning patrol ---
        FrameSpec("08:30", "backyard", "Morning patrol over backyard, clear", [], 30.0, 71.0, 4.5),
        FrameSpec("09:00", "perimeter fence", "Morning patrol along north perimeter fence, clear", [], 31.0, 66.0, 5.0),
        FrameSpec("09:30", "main gate", "Morning patrol over main gate, area clear", [], 29.0, 61.0, 4.4),
        FrameSpec("10:00", "driveway", "Mid-morning patrol over driveway, vehicle gone", [], 28.5, 56.0, 4.3),
        FrameSpec("10:30", "backyard", "Mid-morning patrol over backyard patio, clear", [], 30.0, 51.0, 4.6),
        FrameSpec("11:00", "perimeter fence", "Mid-morning patrol along east perimeter fence, clear", [], 31.5, 46.0, 5.1),
        FrameSpec("11:30", "garage", "Late morning patrol checking garage bay, clear", [], 27.0, 41.0, 3.0),
        # --- Midday patrol + benign delivery person at front door ---
        FrameSpec("12:00", "main gate", "Noon patrol over main gate after midday battery swap", [], 29.5, 95.0, 4.5),
        FrameSpec("12:15", "front door", "Delivery person in brown uniform dropping a package at the front door", [delivery], 26.0, 92.0, 1.5),
        FrameSpec("12:45", "driveway", "Early afternoon patrol over driveway, package left at porch", [], 29.0, 87.0, 4.4),
        FrameSpec("13:15", "backyard", "Early afternoon patrol over backyard, clear", [], 31.0, 82.0, 4.7),
        FrameSpec("13:45", "perimeter fence", "Afternoon patrol along perimeter fence, clear", [], 32.0, 77.0, 5.2),
        # --- False-positive test case: single-frame pedestrian at gate at 14:00 ---
        FrameSpec("14:00", "main gate", "Single passerby person spotted briefly outside the main gate", [passerby], 28.5, 74.0, 2.0),
        # --- Afternoon patrol ---
        FrameSpec("14:30", "garage", "Afternoon patrol over garage roof, area clear", [], 28.0, 69.0, 4.1),
        FrameSpec("15:00", "backyard", "Afternoon patrol over backyard, clear", [], 30.5, 64.0, 4.6),
        FrameSpec("15:30", "perimeter fence", "Afternoon patrol along south perimeter fence, clear", [], 31.0, 59.0, 5.0),
        # --- Blue Ford F150 Visit 2 (afternoon: 16:00 - 16:05) ---
        FrameSpec("16:00", "main gate", "Blue Ford F150 pickup truck returning through the main gate", [f150_gate], 28.0, 55.0, 2.3),
        FrameSpec("16:02", "driveway", "Blue Ford F150 pickup truck moving up the driveway", [f150_drive], 27.5, 54.0, 2.6),
        FrameSpec("16:05", "garage", "Blue Ford F150 pickup truck parked at the garage", [f150_garage], 26.5, 53.0, 1.1),
        # --- Late afternoon to evening + low battery event ---
        FrameSpec("16:30", "backyard", "Late afternoon patrol over backyard, clear", [], 30.0, 46.0, 4.8),
        FrameSpec("17:00", "perimeter fence", "Late afternoon patrol along perimeter fence, clear", [], 31.5, 39.0, 5.2),
        FrameSpec("17:30", "driveway", "Early evening patrol over driveway, clear", [], 29.0, 32.0, 4.4),
        FrameSpec("18:00", "main gate", "Dusk patrol at main gate, lights turning on", [], 28.5, 25.0, 4.2),
        FrameSpec("18:30", "perimeter fence", "Dusk perimeter sweep while battery drops below safe threshold", [], 30.0, 18.5, 4.9),
        FrameSpec("18:45", "driveway", "Drone returning over driveway on critically low battery", [], 26.0, 16.0, 5.5),
        # --- Recharged evening patrol + abnormal altitude drift ---
        FrameSpec("19:15", "garage", "Evening patrol launch from garage charging dock", [], 26.5, 95.0, 3.2),
        FrameSpec("19:45", "backyard", "Evening patrol over backyard, area clear", [], 30.0, 90.0, 4.5),
        FrameSpec("20:00", "perimeter fence", "Evening patrol along perimeter fence, normal flight", [], 30.5, 86.0, 4.6),
        FrameSpec("20:15", "backyard", "Evening patrol over backyard experiencing abnormal altitude climb", [], 68.5, 81.0, 6.4),
        FrameSpec("20:30", "backyard", "Evening patrol over backyard after altitude stabilization", [], 31.0, 77.0, 3.8),
        FrameSpec("21:00", "driveway", "Nightfall patrol over driveway, area clear", [], 29.5, 73.0, 4.2),
        FrameSpec("21:30", "main gate", "Nightfall patrol at main gate, gate locked", [], 28.5, 69.0, 4.0),
        FrameSpec("22:15", "perimeter fence", "Night patrol along perimeter fence, all clear", [], 30.5, 64.0, 4.7),
        FrameSpec("23:00", "garage", "Late night patrol over garage, quiet", [], 29.0, 59.0, 4.1),
        FrameSpec("23:45", "main gate", "Final night patrol at main gate, property secure", [], 28.5, 54.0, 4.0),
    ]


def generate_dataset(output_dir: Path = DATA_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate frame and telemetry lists and persist them to JSON files."""
    specs = build_scenario_specs()
    frames: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs, start=1):
        frame_id = f"frame_{idx:03d}"
        timestamp = f"{SCENARIO_DATE}T{spec.hhmm}:00"
        frames.append(
            {
                "frame_id": frame_id,
                "timestamp": timestamp,
                "description": spec.description,
                "detections": spec.detections,
            }
        )
        telemetry.append(
            {
                "frame_id": frame_id,
                "timestamp": timestamp,
                "zone": spec.zone,
                "altitude_m": spec.altitude_m,
                "battery_pct": spec.battery_pct,
                "speed": spec.speed,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "frames.json").write_text(json.dumps(frames, indent=2), encoding="utf-8")
    (output_dir / "telemetry.json").write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    return frames, telemetry


def load_dataset(data_dir: Path = DATA_DIR) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load frames.json and telemetry.json, generating them first if missing."""
    frames_file = data_dir / "frames.json"
    telemetry_file = data_dir / "telemetry.json"
    if not frames_file.exists() or not telemetry_file.exists():
        return generate_dataset(data_dir)
    frames = json.loads(frames_file.read_text(encoding="utf-8"))
    telemetry = json.loads(telemetry_file.read_text(encoding="utf-8"))
    return frames, telemetry


if __name__ == "__main__":
    generated_frames, generated_telemetry = generate_dataset()
    print(f"Generated {len(generated_frames)} frames and {len(generated_telemetry)} telemetry samples in {DATA_DIR}")
