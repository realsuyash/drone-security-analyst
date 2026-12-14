"""Configurable security & telemetry rule engine with severity levels."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.memory import SightingUpdate


@dataclass
class RuleConfig:
    """Thresholds and zone policies for all drone security rules."""

    night_start_hour: int = 22
    night_end_hour: int = 5
    restricted_zones: tuple[str, ...] = (
        "main gate",
        "perimeter fence",
        "backyard",
        "garage",
        "driveway",
    )
    perimeter_zones: tuple[str, ...] = ("perimeter fence",)
    loitering_frame_threshold: int = 3
    low_battery_threshold: float = 20.0
    altitude_delta_threshold: float = 15.0
    min_safe_altitude_m: float = 10.0
    max_safe_altitude_m: float = 50.0
    repeated_visit_threshold: int = 2
    vehicle_types: tuple[str, ...] = ("truck", "van", "car", "suv", "vehicle")


@dataclass
class Alert:
    """Structured security or telemetry alert with evidence and next step."""

    alert_id: str
    timestamp: str
    severity: str
    rule_name: str
    zone: str
    message: str
    evidence_frame_ids: list[str] = field(default_factory=list)
    recommended_action: str = ""

    def add_evidence(self, frame_id: str) -> None:
        if frame_id not in self.evidence_frame_ids:
            self.evidence_frame_ids.append(frame_id)


def _is_night(timestamp: str, start_hour: int, end_hour: int) -> bool:
    hour = datetime.fromisoformat(timestamp).hour
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


def _hhmm(timestamp: str) -> str:
    return timestamp[11:16] if len(timestamp) >= 16 else timestamp


class RuleEngine:
    """Evaluates security and telemetry rules frame-by-frame with episode dedup."""

    def __init__(self, config: RuleConfig | None = None) -> None:
        self.config = config or RuleConfig()
        self._counter = 0
        self.alerts: list[Alert] = []
        # Active episode keys avoid emitting duplicate alerts across consecutive frames.
        self._active_episodes: dict[str, Alert] = {}
        self._prev_altitude: float | None = None

    def _create_alert(
        self,
        timestamp: str,
        severity: str,
        rule_name: str,
        zone: str,
        message: str,
        evidence_frame_ids: list[str],
        recommended_action: str,
    ) -> Alert:
        self._counter += 1
        alert = Alert(
            alert_id=f"ALT-{self._counter:03d}",
            timestamp=timestamp,
            severity=severity,
            rule_name=rule_name,
            zone=zone,
            message=message,
            evidence_frame_ids=list(dict.fromkeys(evidence_frame_ids)),
            recommended_action=recommended_action,
        )
        self.alerts.append(alert)
        return alert

    def _trigger_episode(
        self,
        episode_key: str,
        frame_id: str,
        timestamp: str,
        severity: str,
        rule_name: str,
        zone: str,
        message: str,
        recommended_action: str,
        seed_evidence: list[str] | None = None,
        new_alerts: list[Alert] | None = None,
        updated_alerts: list[Alert] | None = None,
    ) -> None:
        existing = self._active_episodes.get(episode_key)
        if existing is not None:
            before = len(existing.evidence_frame_ids)
            existing.add_evidence(frame_id)
            if len(existing.evidence_frame_ids) > before and updated_alerts is not None:
                updated_alerts.append(existing)
            return

        alert = self._create_alert(
            timestamp=timestamp,
            severity=severity,
            rule_name=rule_name,
            zone=zone,
            message=message,
            evidence_frame_ids=seed_evidence or [frame_id],
            recommended_action=recommended_action,
        )
        self._active_episodes[episode_key] = alert
        if new_alerts is not None:
            new_alerts.append(alert)

    def evaluate(
        self,
        frame_id: str,
        timestamp: str,
        telemetry: dict[str, Any],
        sightings: list[SightingUpdate],
    ) -> tuple[list[Alert], list[Alert]]:
        """Evaluate all rules for one frame; return (new_alerts, updated_alerts)."""
        new_alerts: list[Alert] = []
        updated_alerts: list[Alert] = []
        active_keys_this_frame: set[str] = set()
        night = _is_night(
            timestamp, self.config.night_start_hour, self.config.night_end_hour
        )
        hhmm = _hhmm(timestamp)

        for sighting in sightings:
            rec = sighting.record
            zone = sighting.zone

            # Rule 1: Person at restricted zone during night hours (22:00-05:00)
            if rec.object_type == "person" and night and zone in self.config.restricted_zones:
                ep_key = f"night_person|{rec.identity}|{zone}"
                active_keys_this_frame.add(ep_key)
                self._trigger_episode(
                    episode_key=ep_key,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    severity="HIGH",
                    rule_name="person_restricted_night",
                    zone=zone,
                    message=f"Person detected at restricted zone ({zone}) during night hours, {hhmm}",
                    recommended_action="Dispatch security verification and track subject with drone spotlight.",
                    new_alerts=new_alerts,
                    updated_alerts=updated_alerts,
                )

            # Rule 2: Loitering (same person type in same zone >= N consecutive frames)
            if (
                rec.object_type == "person"
                and sighting.consecutive_type_zone_frames >= self.config.loitering_frame_threshold
            ):
                ep_key = f"loitering|{rec.object_type}|{zone}"
                active_keys_this_frame.add(ep_key)
                severity = "CRITICAL" if night else "HIGH"
                self._trigger_episode(
                    episode_key=ep_key,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    severity=severity,
                    rule_name="loitering",
                    zone=zone,
                    message=f"Person loitering at {zone}, {hhmm}",
                    recommended_action="Sound perimeter deterrent audio, alert on-duty guard, and retain continuous video lock.",
                    seed_evidence=sighting.consecutive_type_zone_frame_ids,
                    new_alerts=new_alerts,
                    updated_alerts=updated_alerts,
                )

            # Rule 3: Unknown vehicle at perimeter at night
            if (
                rec.object_type in self.config.vehicle_types
                and rec.make_model.strip().lower() in {"unknown", "", "unidentified"}
                and night
                and zone in self.config.perimeter_zones
            ):
                ep_key = f"unknown_vehicle_night|{rec.identity}|{zone}"
                active_keys_this_frame.add(ep_key)
                self._trigger_episode(
                    episode_key=ep_key,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    severity="HIGH",
                    rule_name="unknown_vehicle_perimeter_night",
                    zone=zone,
                    message=f"{rec.label} at {zone} during night hours, {hhmm}",
                    recommended_action="Zoom in on license plate, verify perimeter fence integrity, and notify patrol lead.",
                    new_alerts=new_alerts,
                    updated_alerts=updated_alerts,
                )

            # Rule 6: Repeated vehicle visits (fires once when a new visit crosses threshold)
            if (
                rec.object_type in self.config.vehicle_types
                and sighting.is_new_visit
                and rec.visit_count >= self.config.repeated_visit_threshold
            ):
                alert = self._create_alert(
                    timestamp=timestamp,
                    severity="LOW",
                    rule_name="repeated_vehicle_visits",
                    zone=zone,
                    message=(
                        f"Repeated vehicle visit: {rec.label} entered {rec.visit_count} times today "
                        f"({zone}, {hhmm})"
                    ),
                    evidence_frame_ids=[frame_id],
                    recommended_action="Confirm entry matches authorized household or contractor schedule.",
                )
                new_alerts.append(alert)

        # Rule 4: Drone battery < 20%
        battery_pct = float(telemetry.get("battery_pct", 100.0))
        tel_zone = str(telemetry.get("zone", "unknown")).strip().lower()
        if battery_pct < self.config.low_battery_threshold:
            ep_key = "low_battery"
            active_keys_this_frame.add(ep_key)
            self._trigger_episode(
                episode_key=ep_key,
                frame_id=frame_id,
                timestamp=timestamp,
                severity="HIGH",
                rule_name="low_battery",
                zone=tel_zone,
                message=f"Low drone battery ({battery_pct:.1f}%) at {tel_zone}, {hhmm}",
                recommended_action="Trigger Return-to-Home (RTH) immediately and deploy standby drone if needed.",
                new_alerts=new_alerts,
                updated_alerts=updated_alerts,
            )

        # Rule 5: Abnormal altitude change or out-of-band ceiling
        altitude_m = float(telemetry.get("altitude_m", 30.0))
        delta = (
            abs(altitude_m - self._prev_altitude)
            if self._prev_altitude is not None
            else 0.0
        )
        out_of_band = (
            altitude_m > self.config.max_safe_altitude_m
            or altitude_m < self.config.min_safe_altitude_m
        )
        was_in_alt_anomaly = "abnormal_altitude" in self._active_episodes

        # Only trigger a new anomaly if we weren't already recovering from one;
        # once altitude returns inside safe band, clear the anomaly cleanly.
        if out_of_band or (delta >= self.config.altitude_delta_threshold and not was_in_alt_anomaly):
            ep_key = "abnormal_altitude"
            active_keys_this_frame.add(ep_key)
            signed_delta = (
                altitude_m - self._prev_altitude if self._prev_altitude is not None else 0.0
            )
            self._trigger_episode(
                episode_key=ep_key,
                frame_id=frame_id,
                timestamp=timestamp,
                severity="MEDIUM",
                rule_name="abnormal_altitude",
                zone=tel_zone,
                message=(
                    f"Abnormal altitude drift ({signed_delta:+.1f} m to {altitude_m:.1f} m) "
                    f"at {tel_zone}, {hhmm}"
                ),
                recommended_action="Inspect barometer/GPS lock, stabilize patrol ceiling, and monitor wind gusts.",
                new_alerts=new_alerts,
                updated_alerts=updated_alerts,
            )
        self._prev_altitude = altitude_m

        # Close episodes that ended on this frame so a future recurrence creates a fresh alert.
        for key in list(self._active_episodes.keys()):
            if key not in active_keys_this_frame:
                del self._active_episodes[key]

        return new_alerts, updated_alerts
