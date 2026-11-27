"""Function 1 Core Engine: 3-Tier Gaze, White-Dot Leaky Integrator, Virtual-Palm Actions & AES."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from app.core.filters import OneEuroPoint2D, OneEuroVector3D
from app.core.geometry import (
    DepthBand,
    ShelfPlaneMapper,
    compute_3d_beam_dot_weights,
    project_3d_gaze_beam,
)
from app.core.staff_filter import StaffFilter
from app.core.store_schema import (
    InteractionEvent,
    LeaderboardRow,
    SessionAnalyticsSnapshot,
    StoreConfig,
)


GazeMode = Literal["CONE", "SPOTLIGHT", "AWAY", "IDLE"]
ActionState = Literal["PASSING", "LOOKING", "CROUCHING", "PICK-UP", "PUT-BACK", "LEAVING", "STAFF"]


@dataclass
class RawPoseActor:
    """Single person detection + 17 COCO pose keypoints from yolo11n-pose + BoT-SORT."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    keypoints_xy: np.ndarray  # shape (17, 2)
    keypoints_conf: np.ndarray  # shape (17,)


@dataclass
class DotVisualState:
    """Per-frame render state for a single Merchandise White Dot."""

    dot_id: str
    name: str
    x_px: float
    y_px: float
    charge: float  # [0.0, 1.0] shown in UI (focused shopper or max active shopper)
    is_empty_slot: bool
    last_event: str  # "", "ENGAGED_FULL", "PICK_UP", "PUT_BACK"
    pulse_remaining_s: float
    pick_ups: int
    put_backs: int
    total_dwell_s: float = 0.0
    lookers_count: int = 0
    heat_norm: float = 0.0


@dataclass
class ActorRenderState:
    """Per-frame render and inspector telemetry for a tracked person."""

    track_id: int
    is_staff: bool
    role_label: str
    bbox_xyxy: tuple[float, float, float, float]
    foot_xy: tuple[float, float]
    depth_band: DepthBand
    action_state: ActionState
    gaze_mode: GazeMode
    gaze_tier: str
    gaze_origin_xy: tuple[float, float]
    gaze_target_xy: tuple[float, float]
    gaze_disk_r_px: float
    gaze_xyz: tuple[float, float, float]
    gaze_heading_rad: float
    cone_half_angle_rad: float
    cone_reach_px: float
    spotlight_rx_ry: tuple[float, float]
    palms_xy: list[tuple[float, float]]
    keypoints_xy: np.ndarray
    keypoints_conf: np.ndarray
    velocity_px_s: float
    facing_stay_s: float
    active_target_names: list[str]
    torso_hex: str


@dataclass
class FrameProcessResult:
    """Complete output of one Function 1 pipeline tick for UI rendering."""

    actors: list[ActorRenderState]
    dots: list[DotVisualState]
    shelf_quad_px: np.ndarray | None
    reach_poly_px: np.ndarray | None
    browse_poly_px: np.ndarray | None
    analytics: SessionAnalyticsSnapshot


@dataclass
class _TrackMemory:
    """Internal per-track temporal state with 1-Euro filters and per-dot leaky integrators."""

    track_id: int
    first_seen_t: float
    last_seen_t: float
    is_staff: bool = False
    role_label: str = "Customer"
    counted_passerby: bool = False
    foot_xy: tuple[float, float] = (0.0, 0.0)
    prev_center_xy: tuple[float, float] | None = None
    prev_vel_t: float | None = None
    smoothed_vel_px_s: float = 0.0
    max_body_span_px: float = 1.0
    max_shoulder_span_px: float = 38.0
    depth_band: DepthBand = "FAR"
    action_state: ActionState = "PASSING"
    action_hold_until_t: float = 0.0
    had_engagement: bool = False
    facing_stay_s: float = 0.0
    torso_hist: np.ndarray | None = None
    torso_hex: str = "#64748B"

    origin_filter: OneEuroPoint2D = field(default_factory=OneEuroPoint2D)
    gaze3d_filter: OneEuroVector3D = field(default_factory=OneEuroVector3D)

    # Per-(customer, dot_id) state
    dot_charges: dict[str, float] = field(default_factory=dict)
    dot_dwell_s: dict[str, float] = field(default_factory=dict)
    dot_noticed: set[str] = field(default_factory=set)
    dot_engaged_full: set[str] = field(default_factory=set)
    wrist_dwell_s: dict[str, float] = field(default_factory=dict)
    dot_hand_left_after_pick: set[str] = field(default_factory=set)
    dot_pick_times: dict[str, float] = field(default_factory=dict)
    dot_putback_logged: set[str] = field(default_factory=set)


class ShelfAnalyticsEngine:
    """Stateful Function 1 AI & Retail Analytics Engine."""

    def __init__(self, config: StoreConfig) -> None:
        self.config = config
        self.staff_filter = StaffFilter(config.staff_profile)
        self.focused_track_id: int | None = None
        self.leaderboard_group_mode: str = "All Tags"
        self.reset_session()

    def update_config(self, config: StoreConfig, reset_metrics: bool = False) -> None:
        self.config = config
        self.staff_filter.update_profile(config.staff_profile)
        if reset_metrics:
            self.reset_session()

    def reset_session(self) -> None:
        self._tracks: dict[int, _TrackMemory] = {}
        self._recently_lost: list[_TrackMemory] = []
        self._passersby_ids: set[int] = set()
        self._looker_ids: set[int] = set()
        self._engaged_ids: set[int] = set()
        self._pickup_customer_ids: set[int] = set()
        self._staff_ids: set[int] = set()

        # Cumulative item-level metrics
        self._dot_lookers: dict[str, set[int]] = {}
        self._dot_engaged: dict[str, set[int]] = {}
        self._dot_total_dwell_s: dict[str, float] = {}
        self._dot_pickups: dict[str, int] = {}
        self._dot_putbacks: dict[str, int] = {}
        self._dot_empty_slots: set[str] = set()
        self._dot_last_event: dict[str, tuple[str, float]] = {}

        self._total_session_s: float = 0.0
        self._last_t: float | None = None
        self._events: list[InteractionEvent] = []
        self.staff_filter.reset_session()

    def mark_empty_slots(self, empty_dot_ids: set[str], timestamp_s: float) -> None:
        for did in empty_dot_ids - self._dot_empty_slots:
            dot_obj = next((d for d in self.config.goods_dots if d.dot_id == did), None)
            if dot_obj is not None:
                self._events.insert(
                    0,
                    InteractionEvent(
                        timestamp_s=timestamp_s,
                        track_id=0,
                        dot_id=did,
                        dot_name=dot_obj.name,
                        event_type="EMPTY_SLOT",
                        detail="Out-of-stock gap detected",
                    ),
                )
        self._dot_empty_slots = set(empty_dot_ids)

    def enroll_staff_from_actor(
        self, frame_bgr: np.ndarray, actor_id: int, raw_actors: list[RawPoseActor]
    ) -> str | None:
        """Enroll a clicked worker's torso HSV histogram into StoreConfig.staff_profile."""
        target = next((a for a in raw_actors if a.track_id == actor_id), None)
        if target is None:
            return None
        hist, hex_swatch = StaffFilter.extract_torso_hist_and_hex(
            frame_bgr,
            target.bbox_xyxy,
            target.keypoints_xy,
            target.keypoints_conf,
            self.config.f1_params.kp_conf,
        )
        if hist is None:
            return None
        self.config.staff_profile.uniform_hsv_histograms.append(hist.tolist())
        if hex_swatch not in self.config.staff_profile.uniform_rgb_swatches:
            self.config.staff_profile.uniform_rgb_swatches.append(hex_swatch)
        self.staff_filter.latched_staff_tracks[actor_id] = "Uniform"
        self._staff_ids.add(actor_id)
        return hex_swatch

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        raw_actors: list[RawPoseActor],
        timestamp_s: float,
    ) -> FrameProcessResult:
        h_img, w_img = frame_bgr.shape[:2]
        dt = 0.04 if self._last_t is None else float(np.clip(timestamp_s - self._last_t, 0.005, 0.25))
        self._last_t = timestamp_s
        self._total_session_s += dt

        params = self.config.f1_params
        shelf = self.config.shelves[0] if self.config.shelves else None
        mapper = ShelfPlaneMapper(shelf, w_img, h_img)

        # Prepare merchandise White Dots array
        dots_cfg = self.config.goods_dots
        dots_xy = (
            np.array([d.to_px(w_img, h_img) for d in dots_cfg], dtype=np.float32)
            if dots_cfg
            else np.zeros((0, 2), dtype=np.float32)
        )

        # Step 1: Garbage-collect expired tracks & keep short buffer for occlusion handover
        seen_ids = {a.track_id for a in raw_actors}
        for tid in list(self._tracks.keys()):
            mem = self._tracks[tid]
            if tid not in seen_ids and (timestamp_s - mem.last_seen_t) > params.track_max_age_s:
                del self._tracks[tid]
            elif tid not in seen_ids and mem not in self._recently_lost:
                self._recently_lost.append(mem)
        self._recently_lost = [
            m for m in self._recently_lost if (timestamp_s - m.last_seen_t) <= min(2.5, params.track_max_age_s)
        ]

        # Detect ArUco badges once per frame and assign each badge 1-to-1 to closest actor torso
        aruco_markers = self.staff_filter.detect_aruco_centers(frame_bgr)
        active_slice = raw_actors[: params.max_det]
        aruco_assignments = StaffFilter.assign_aruco_to_actors(
            aruco_markers, [(a.track_id, a.bbox_xyxy) for a in active_slice]
        )

        actor_renders: list[ActorRenderState] = []

        for raw in active_slice:
            tid = raw.track_id
            x1, y1, x2, y2 = raw.bbox_xyxy
            kp_xy = raw.keypoints_xy
            kp_cf = raw.keypoints_conf

            foot_xy = self._estimate_foot_xy(raw.bbox_xyxy, kp_xy, kp_cf, params.kp_conf)
            depth_band = mapper.classify_foot_depth(foot_xy[0], foot_xy[1])
            torso_hist, torso_hex = StaffFilter.extract_torso_hist_and_hex(
                frame_bgr, raw.bbox_xyxy, kp_xy, kp_cf, params.kp_conf
            )

            # Occlusion State Handover for newly spawned IDs in REACH/BROWSE band
            if tid not in self._tracks:
                inherited = self._try_handover_lost_track(
                    tid, foot_xy, depth_band, torso_hist, timestamp_s, seen_ids
                )
                self._tracks[tid] = inherited if inherited is not None else _TrackMemory(
                    track_id=tid,
                    first_seen_t=timestamp_s,
                    last_seen_t=timestamp_s,
                )

            mem = self._tracks[tid]
            mem.last_seen_t = timestamp_s
            mem.foot_xy = foot_xy
            mem.depth_band = depth_band
            if torso_hist is not None:
                mem.torso_hist = torso_hist
                mem.torso_hex = torso_hex

            # Update body center velocity
            center_xy = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
            if mem.prev_center_xy is not None and mem.prev_vel_t is not None:
                v_dt = max(timestamp_s - mem.prev_vel_t, 1e-3)
                inst_vel = math.hypot(center_xy[0] - mem.prev_center_xy[0], center_xy[1] - mem.prev_center_xy[1]) / v_dt
                mem.smoothed_vel_px_s = 0.65 * mem.smoothed_vel_px_s + 0.35 * inst_vel
            mem.prev_center_xy = center_xy
            mem.prev_vel_t = timestamp_s

            # Step 2: Staff Separation
            is_staff, role_reason = self.staff_filter.classify_actor(
                tid, mem.torso_hist, aruco_assignments.get(tid)
            )
            mem.is_staff = is_staff
            mem.role_label = f"STAFF ({role_reason})" if is_staff else "CUSTOMER"
            if is_staff:
                self._staff_ids.add(tid)
                # Remove from customer funnel if latched after a few frames
                self._passersby_ids.discard(tid)
                actor_renders.append(
                    ActorRenderState(
                        track_id=tid,
                        is_staff=True,
                        role_label=mem.role_label,
                        bbox_xyxy=raw.bbox_xyxy,
                        foot_xy=foot_xy,
                        depth_band=depth_band,
                        action_state="STAFF",
                        gaze_mode="IDLE",
                        gaze_tier="Excluded",
                        gaze_origin_xy=center_xy,
                        gaze_target_xy=center_xy,
                        gaze_disk_r_px=0.0,
                        gaze_xyz=(0.0, 0.0, -1.0),
                        gaze_heading_rad=0.0,
                        cone_half_angle_rad=math.radians(params.cone_half_angle_deg),
                        cone_reach_px=params.vision_reach_px,
                        spotlight_rx_ry=(0.0, 0.0),
                        palms_xy=[],
                        keypoints_xy=kp_xy,
                        keypoints_conf=kp_cf,
                        velocity_px_s=mem.smoothed_vel_px_s,
                        facing_stay_s=0.0,
                        active_target_names=[],
                        torso_hex=mem.torso_hex,
                    )
                )
                continue

            # Count unique non-staff passersby once visible for >= 0.25s
            if (timestamp_s - mem.first_seen_t) >= 0.20:
                self._passersby_ids.add(tid)
                mem.counted_passerby = True

            # Safeguard 1: Only run gaze/dot/palm math inside Shelf Proximity (REACH/BROWSE) or Focus Mode
            in_buffer = depth_band in ("REACH", "BROWSE") or (tid == self.focused_track_id)
            if not in_buffer:
                self._decay_all_actor_dots(mem, dt, params)
                mem.action_state = "LEAVING" if mem.had_engagement else "PASSING"
                actor_renders.append(
                    ActorRenderState(
                        track_id=tid,
                        is_staff=False,
                        role_label="CUSTOMER",
                        bbox_xyxy=raw.bbox_xyxy,
                        foot_xy=foot_xy,
                        depth_band=depth_band,
                        action_state=mem.action_state,
                        gaze_mode="IDLE",
                        gaze_tier="Out-of-Buffer",
                        gaze_origin_xy=center_xy,
                        gaze_target_xy=center_xy,
                        gaze_disk_r_px=0.0,
                        gaze_xyz=(0.0, 0.0, -1.0),
                        gaze_heading_rad=0.0,
                        cone_half_angle_rad=math.radians(params.cone_half_angle_deg),
                        cone_reach_px=params.vision_reach_px,
                        spotlight_rx_ry=(0.0, 0.0),
                        palms_xy=[],
                        keypoints_xy=kp_xy,
                        keypoints_conf=kp_cf,
                        velocity_px_s=mem.smoothed_vel_px_s,
                        facing_stay_s=mem.facing_stay_s,
                        active_target_names=[],
                        torso_hex=mem.torso_hex,
                    )
                )
                continue

            # Update per-track full frontal/back shoulder span reference for 3D Z-rotation estimation
            if len(kp_cf) > 6 and float(kp_cf[5]) >= params.kp_conf and float(kp_cf[6]) >= params.kp_conf:
                obs_sh_w = abs(float(kp_xy[5, 0]) - float(kp_xy[6, 0]))
                mem.max_shoulder_span_px = max(mem.max_shoulder_span_px * 0.995, obs_sh_w, 0.22 * (y2 - y1), 34.0)
            else:
                mem.max_shoulder_span_px = max(mem.max_shoulder_span_px, 0.22 * (y2 - y1), 34.0)

            # Step 3: Roll-Invariant 3D Gaze Vector (gx, gy, gz) + Continuous 3D Cone Projection
            gaze_tier, raw_origin, raw_gxyz = self._estimate_gaze_3d(
                raw.bbox_xyxy, kp_xy, kp_cf, params.kp_conf, mem.max_shoulder_span_px
            )
            smooth_origin = mem.origin_filter.update(raw_origin[0], raw_origin[1], timestamp_s)
            smooth_gxyz = mem.gaze3d_filter.update(raw_gxyz[0], raw_gxyz[1], raw_gxyz[2], timestamp_s)
            gx, gy, gz = smooth_gxyz
            smooth_theta = math.atan2(gy, gx) if math.hypot(gx, gy) > 1e-3 else -math.pi / 2.0

            # Perspective-scaled minimum spotlight radius using planar homography
            px_per_cm = mapper.local_px_per_cm(smooth_origin[0], smooth_origin[1])
            min_spot_r = float(np.clip(28.0 * px_per_cm, 38.0, 120.0))
            cone_half_rad = math.radians(params.cone_half_angle_deg)

            if gz < -0.78:
                gaze_mode: GazeMode = "AWAY"
                target_xy = smooth_origin
                disk_r_px = min_spot_r
                weights = np.zeros((len(dots_cfg),), dtype=np.float32)
            else:
                target_xy, disk_r_px, z_gain = project_3d_gaze_beam(
                    smooth_origin, smooth_gxyz, cone_half_rad, params.vision_reach_px, min_spot_r
                )
                d_oc = math.hypot(target_xy[0] - smooth_origin[0], target_xy[1] - smooth_origin[1])
                gaze_mode = "SPOTLIGHT" if d_oc <= (disk_r_px + 1.0) else "CONE"
                weights = compute_3d_beam_dot_weights(smooth_origin, target_xy, disk_r_px, z_gain, dots_xy)

            # Mask out occluded dots & apply browse-band distance factor
            band_factor = 1.0 if depth_band == "REACH" else 0.65
            is_slow_enough = mem.smoothed_vel_px_s <= (params.stop_look_vel_px_s * 1.45)

            active_targets: list[str] = []
            any_dot_charging = False
            t_fill = max(params.ring_fill_duration_s, 1.0)

            for idx, d in enumerate(dots_cfg):
                did = d.dot_id
                w_m = float(weights[idx]) * band_factor
                prev_c = mem.dot_charges.get(did, 0.0)

                if w_m > 0.0 and is_slow_enough:
                    any_dot_charging = True
                    new_c = min(1.0, prev_c + dt * (1.0 / t_fill) * w_m)
                    mem.dot_dwell_s[did] = mem.dot_dwell_s.get(did, 0.0) + dt
                    self._dot_total_dwell_s[did] = self._dot_total_dwell_s.get(did, 0.0) + dt
                    active_targets.append(d.name)

                    # Stage 1: Looker threshold (>= 1.2s dwell or >= 30% ring)
                    if (mem.dot_dwell_s[did] >= 1.2 or new_c >= 0.30) and did not in mem.dot_noticed:
                        mem.dot_noticed.add(did)
                        mem.had_engagement = True
                        self._looker_ids.add(tid)
                        self._dot_lookers.setdefault(did, set()).add(tid)

                    # Stage 2: 100% Ring Confirmed Engagement
                    if new_c >= 0.999 and did not in mem.dot_engaged_full:
                        mem.dot_engaged_full.add(did)
                        self._engaged_ids.add(tid)
                        self._dot_engaged.setdefault(did, set()).add(tid)
                        self._dot_last_event[did] = ("ENGAGED_FULL", timestamp_s)
                        self._push_event(
                            InteractionEvent(
                                timestamp_s=timestamp_s,
                                track_id=tid,
                                dot_id=did,
                                dot_name=d.name,
                                event_type="ENGAGED_FULL",
                                detail=f"{t_fill:.1f}s gaze ring filled",
                            )
                        )
                else:
                    new_c = max(0.0, prev_c - dt * (params.decay_ratio / t_fill))

                mem.dot_charges[did] = new_c

            if any_dot_charging or (gaze_mode in ("SPOTLIGHT", "CONE") and depth_band == "REACH" and is_slow_enough):
                mem.facing_stay_s += dt

            # Step 4: Virtual-Palm Extrapolation + Pose Action State Machine
            palms_xy = self._compute_virtual_palms(kp_xy, kp_cf, params.kp_conf)
            triggered_action = self._update_hand_interactions(
                mem, tid, palms_xy, dots_cfg, dots_xy, mapper, timestamp_s
            )

            crouching = self._check_crouching(mem, raw.bbox_xyxy, kp_xy, kp_cf, params.kp_conf, depth_band)
            if triggered_action is not None:
                mem.action_state = triggered_action
                mem.action_hold_until_t = timestamp_s + 1.3
            elif timestamp_s < mem.action_hold_until_t:
                pass  # Hold PICK-UP / PUT-BACK badge visibly for 1.3s
            elif crouching:
                mem.action_state = "CROUCHING"
            elif any_dot_charging and mem.smoothed_vel_px_s <= params.stop_look_vel_px_s * 1.25:
                mem.action_state = "LOOKING"
            elif mem.had_engagement and mem.smoothed_vel_px_s > params.stop_look_vel_px_s * 1.1:
                mem.action_state = "LEAVING"
            else:
                mem.action_state = "PASSING"

            actor_renders.append(
                ActorRenderState(
                    track_id=tid,
                    is_staff=False,
                    role_label="CUSTOMER",
                    bbox_xyxy=raw.bbox_xyxy,
                    foot_xy=foot_xy,
                    depth_band=depth_band,
                    action_state=mem.action_state,
                    gaze_mode=gaze_mode,
                    gaze_tier=gaze_tier,
                    gaze_origin_xy=smooth_origin,
                    gaze_target_xy=target_xy,
                    gaze_disk_r_px=disk_r_px,
                    gaze_xyz=smooth_gxyz,
                    gaze_heading_rad=smooth_theta,
                    cone_half_angle_rad=cone_half_rad,
                    cone_reach_px=params.vision_reach_px,
                    spotlight_rx_ry=(disk_r_px, disk_r_px),
                    palms_xy=palms_xy,
                    keypoints_xy=kp_xy,
                    keypoints_conf=kp_cf,
                    velocity_px_s=mem.smoothed_vel_px_s,
                    facing_stay_s=mem.facing_stay_s,
                    active_target_names=active_targets[:3],
                    torso_hex=mem.torso_hex,
                )
            )

        # Clear focus if focused track was garbage-collected
        if self.focused_track_id is not None and self.focused_track_id not in self._tracks:
            self.focused_track_id = None

        # Build White-Dot visual states (Spy Mode shows selected customer's personal rings; else max active)
        dot_renders: list[DotVisualState] = []
        focused_mem = (
            self._tracks.get(self.focused_track_id)
            if self.focused_track_id is not None and self.focused_track_id in seen_ids
            else None
        )
        max_dwell_ref = max(max(self._dot_total_dwell_s.values(), default=0.0), 5.0)
        for idx, d in enumerate(dots_cfg):
            did = d.dot_id
            if focused_mem is not None and not focused_mem.is_staff:
                disp_charge = focused_mem.dot_charges.get(did, 0.0)
            else:
                disp_charge = max(
                    (
                        self._tracks[aid].dot_charges.get(did, 0.0)
                        for aid in seen_ids
                        if aid in self._tracks and not self._tracks[aid].is_staff
                    ),
                    default=0.0,
                )
            ev_name, ev_t = self._dot_last_event.get(did, ("", -99.0))
            pulse_rem = max(0.0, 1.5 - (timestamp_s - ev_t))
            tot_dwell = self._dot_total_dwell_s.get(did, 0.0)
            look_cnt = len(self._dot_lookers.get(did, set()))
            heat_norm = float(np.clip(tot_dwell / max_dwell_ref, 0.0, 1.0))
            dot_renders.append(
                DotVisualState(
                    dot_id=did,
                    name=d.name,
                    x_px=float(dots_xy[idx, 0]),
                    y_px=float(dots_xy[idx, 1]),
                    charge=float(disp_charge),
                    is_empty_slot=(did in self._dot_empty_slots),
                    last_event=ev_name if pulse_rem > 0.0 else "",
                    pulse_remaining_s=pulse_rem,
                    pick_ups=self._dot_pickups.get(did, 0),
                    put_backs=self._dot_putbacks.get(did, 0),
                    total_dwell_s=tot_dwell,
                    lookers_count=look_cnt,
                    heat_norm=heat_norm,
                )
            )

        analytics = self._build_analytics_snapshot()
        return FrameProcessResult(
            actors=actor_renders,
            dots=dot_renders,
            shelf_quad_px=mapper.quad_px,
            reach_poly_px=mapper.reach_poly_px,
            browse_poly_px=mapper.browse_poly_px,
            analytics=analytics,
        )

    def _try_handover_lost_track(
        self,
        new_tid: int,
        foot_xy: tuple[float, float],
        depth_band: DepthBand,
        torso_hist: np.ndarray | None,
        timestamp_s: float,
        active_ids: set[int],
    ) -> _TrackMemory | None:
        if depth_band not in ("REACH", "BROWSE"):
            return None
        best_idx = -1
        best_dist = 55.0
        for idx, lost in enumerate(self._recently_lost):
            if lost.track_id in active_ids or (timestamp_s - lost.last_seen_t) > 2.5:
                continue
            dist = math.hypot(foot_xy[0] - lost.foot_xy[0], foot_xy[1] - lost.foot_xy[1])
            if dist > best_dist:
                continue
            if torso_hist is not None and lost.torso_hist is not None:
                if StaffFilter.hist_similarity(torso_hist, lost.torso_hist) < 0.65:
                    continue
            best_dist = dist
            best_idx = idx

        if best_idx < 0:
            return None

        recovered = self._recently_lost.pop(best_idx)
        old_id = recovered.track_id
        recovered.track_id = new_tid
        # Migrate set memberships so one occluded shopper isn't double-counted as 2 passersby!
        for id_set in (
            self._passersby_ids,
            self._looker_ids,
            self._engaged_ids,
            self._pickup_customer_ids,
            self._staff_ids,
        ):
            if old_id in id_set:
                id_set.discard(old_id)
                id_set.add(new_tid)
        for dset in list(self._dot_lookers.values()) + list(self._dot_engaged.values()):
            if old_id in dset:
                dset.discard(old_id)
                dset.add(new_tid)
        if self.focused_track_id == old_id:
            self.focused_track_id = new_tid
        return recovered

    @staticmethod
    def _estimate_foot_xy(
        bbox_xyxy: tuple[float, float, float, float],
        kp_xy: np.ndarray,
        kp_cf: np.ndarray,
        kp_thresh: float,
    ) -> tuple[float, float]:
        x1, y1, x2, y2 = bbox_xyxy
        ankles = [kp_xy[i] for i in (15, 16) if len(kp_cf) > i and kp_cf[i] >= kp_thresh]
        if ankles:
            arr = np.array(ankles, dtype=np.float32)
            return (float(np.mean(arr[:, 0])), float(np.max(arr[:, 1])))
        if len(kp_cf) > 6 and kp_cf[5] >= kp_thresh and kp_cf[6] >= kp_thresh:
            sh_span = abs(float(kp_xy[5, 0]) - float(kp_xy[6, 0]))
            sh_y = 0.5 * (float(kp_xy[5, 1]) + float(kp_xy[6, 1]))
            est_y = max(y2, sh_y + 3.1 * sh_span)
            return (0.5 * (x1 + x2), est_y)
        return (0.5 * (x1 + x2), float(y2))

    @staticmethod
    def _estimate_gaze_3d(
        bbox_xyxy: tuple[float, float, float, float],
        kp_xy: np.ndarray,
        kp_cf: np.ndarray,
        kp_thresh: float,
        ref_sh_w: float,
    ) -> tuple[str, tuple[float, float], tuple[float, float, float]]:
        """Estimate roll-invariant 3D unit gaze vector `(gx, gy, gz)` and stable head origin.

        Coordinate convention:
          +x = image right, +y = image down, +z = into shelf (away from camera), -z = toward camera.
        """
        x1, y1, x2, y2 = bbox_xyxy
        box_h = max(y2 - y1, 40.0)
        has = lambda idx: len(kp_cf) > idx and float(kp_cf[idx]) >= kp_thresh

        sh_both = has(5) and has(6)
        dx_sh = (float(kp_xy[5, 0]) - float(kp_xy[6, 0])) if sh_both else 0.0
        w_sh = max(ref_sh_w, abs(dx_sh), 0.22 * box_h, 34.0)
        # COCO chirality: dx_sh > 0 -> chest faces camera (-z); dx_sh < 0 -> back faces camera (+z into shelf)
        z_torso = float(np.clip(-dx_sh / w_sh, -1.0, 1.0)) if sh_both else 0.25

        # Stable rotation-invariant head origin (never scaled by foreshortened |dx_sh|!)
        if has(0) and (has(1) or has(2)):
            vis_eyes = [kp_xy[i] for i in (1, 2) if has(i)]
            eye_c = np.mean(vis_eyes, axis=0)
            origin = (float(0.55 * kp_xy[0, 0] + 0.45 * eye_c[0]), float(0.40 * kp_xy[0, 1] + 0.60 * eye_c[1]))
        elif has(0):
            origin = (float(kp_xy[0, 0]), float(kp_xy[0, 1]))
        elif has(3) or has(4):
            vis_ears = [kp_xy[i] for i in (3, 4) if has(i)]
            ear_c = np.mean(vis_ears, axis=0)
            origin = (float(ear_c[0]), float(ear_c[1]))
        elif sh_both:
            sh_mid_x = 0.5 * (float(kp_xy[5, 0]) + float(kp_xy[6, 0]))
            sh_mid_y = 0.5 * (float(kp_xy[5, 1]) + float(kp_xy[6, 1]))
            if has(11) and has(12):
                hip_mid_y = 0.5 * (float(kp_xy[11, 1]) + float(kp_xy[12, 1]))
                torso_h = max(hip_mid_y - sh_mid_y, 0.28 * box_h)
            else:
                torso_h = 0.34 * box_h
            origin = (sh_mid_x, sh_mid_y - 0.44 * torso_h)
        else:
            origin = (0.5 * (x1 + x2), y1 + 0.15 * box_h)

        # Tier 1: Nose + Both Eyes (frontal / 3-quarter view in front hemisphere, de-rolled around Z-axis!)
        if has(0) and has(1) and has(2) and (not sh_both or dx_sh >= -6.0):
            eye_vec = kp_xy[1] - kp_xy[2]  # left_eye(1) - right_eye(2) points +x when facing camera
            d_eye = float(np.linalg.norm(eye_vec))
            if d_eye >= 4.0 and float(eye_vec[0]) > -0.25 * d_eye:
                ux, uy = float(eye_vec[0]) / d_eye, float(eye_vec[1]) / d_eye
            else:
                d_eye = max(d_eye, 8.0)
                ux, uy = 1.0, 0.0
            # Forehead-to-chin axis (+90 deg clockwise from eye-right vector)
            vx_dn, vy_dn = -uy, ux

            eye_mid = 0.5 * (kp_xy[1] + kp_xy[2])
            rel = kp_xy[0] - eye_mid
            lat_px = float(rel[0] * ux + rel[1] * uy)
            vert_px = float(rel[0] * vx_dn + rel[1] * vy_dn)

            yaw = math.atan2(lat_px, 0.52 * max(d_eye, 6.0))
            if has(3) and has(4):
                ear_vec = kp_xy[3] - kp_xy[4]
                d_ear = float(np.linalg.norm(ear_vec))
                if d_ear >= 8.0:
                    ear_mid = 0.5 * (kp_xy[3] + kp_xy[4])
                    rel_ear = kp_xy[0] - ear_mid
                    lat_ear = float(rel_ear[0] * ux + rel_ear[1] * uy)
                    yaw_ear = math.atan2(lat_ear, 0.65 * d_ear)
                    yaw = 0.55 * yaw + 0.45 * yaw_ear
            elif has(3) and not has(4) and yaw < 0.15:
                # Only left ear visible -> head turned significantly toward image-left (-x)
                yaw = min(yaw, -0.95)
            elif has(4) and not has(3) and yaw > -0.15:
                # Only right ear visible -> head turned significantly toward image-right (+x)
                yaw = max(yaw, 0.95)

            # Subtract anatomical nose drop below eye-line so horizontal look gives pitch = 0 (not pointing down!)
            head_scale = max(d_eye, 0.28 * w_sh, 12.0)
            neutral_drop = 0.58 * head_scale
            pitch = float(np.clip((vert_px - neutral_drop) / (0.90 * head_scale), -0.50, 0.50))

            # Map de-rolled head orientation back to image axes
            gx_local = math.sin(yaw) * math.cos(pitch)
            gy_local = math.sin(pitch)
            gz = -math.cos(yaw) * math.cos(pitch)
            # Rotate local (gx_local, gy_local) only for mild pitch; horizontal gaze stays world-aligned
            gx = gx_local
            gy = gy_local
            tier = "T1:Back-to-Shelf" if gz < -0.78 else "T1:3D-Face"
            return (tier, origin, (gx, gy, gz))

        # Tier 2: Side-Profile / Angled Transition (Nose + 1 Eye or Ear)
        if has(0) and (has(1) or has(2) or has(3) or has(4)):
            ears = [kp_xy[i] for i in (3, 4) if has(i)]
            eyes = [kp_xy[i] for i in (1, 2) if has(i)]
            anchor = np.mean(ears if ears else eyes, axis=0)
            dx = float(kp_xy[0, 0] - anchor[0])
            if abs(dx) < 2.0:
                sign_x = -1.0 if (has(3) and not has(4)) else (1.0 if (has(4) and not has(3)) else 1.0)
            else:
                sign_x = -1.0 if dx < 0.0 else 1.0

            head_len = max(abs(dx), 0.28 * w_sh, 16.0)
            # Ear/eye-to-nose neutral vertical offset in profile is near zero (~0.08 * head_len)
            gy = float(np.clip((float(kp_xy[0, 1] - anchor[1]) - 0.08 * head_len) / (1.25 * head_len), -0.48, 0.48))
            gz = float(np.clip(z_torso, -0.45, 0.85))
            gx = sign_x * math.sqrt(max(0.04, 1.0 - gy * gy - gz * gz))
            return ("T2:3D-Profile", origin, (gx, gy, gz))

        # Tier 3: Back-to-Camera / Shelf-Facing Hemisphere (+Z into shelf, with ear-turn yaw cue)
        gx_hint = 0.0
        if has(3) and not has(4):
            gx_hint = -0.55  # Left ear exposed to camera -> turned toward image-left
        elif has(4) and not has(3):
            gx_hint = +0.55  # Right ear exposed to camera -> turned toward image-right
        elif has(3) and has(4) and sh_both:
            ear_mid_x = 0.5 * (float(kp_xy[3, 0]) + float(kp_xy[4, 0]))
            sh_mid_x = 0.5 * (float(kp_xy[5, 0]) + float(kp_xy[6, 0]))
            gx_hint = float(np.clip((ear_mid_x - sh_mid_x) / (0.45 * w_sh), -0.45, 0.45))

        gz_pos = max(0.30, z_torso) if (sh_both and dx_sh < 4.0) else 0.85
        gy_lvl = -0.04
        norm = math.sqrt(gx_hint * gx_hint + gy_lvl * gy_lvl + gz_pos * gz_pos)
        tier_lbl = "T3:Shelf-Facing" if (sh_both and dx_sh < -6.0) else "T3:Shoulders"
        return (tier_lbl, origin, (gx_hint / norm, gy_lvl / norm, gz_pos / norm))

    @staticmethod
    def _compute_virtual_palms(
        kp_xy: np.ndarray, kp_cf: np.ndarray, kp_thresh: float
    ) -> list[tuple[float, float]]:
        """Extrapolate Virtual Palm points for actively reaching arms (ignores neutral hanging arms)."""
        palms: list[tuple[float, float]] = []
        has = lambda idx: len(kp_cf) > idx and float(kp_cf[idx]) >= kp_thresh
        for sh_i, elbow_i, wrist_i, hip_i in ((5, 7, 9, 11), (6, 8, 10, 12)):
            if not has(wrist_i):
                continue
            w_pt = kp_xy[wrist_i]
            # Filter out neutral resting arms hanging straight down beside hips while walking
            if has(sh_i) and has(hip_i):
                sh_pt = kp_xy[sh_i]
                hip_pt = kp_xy[hip_i]
                torso_h = max(abs(float(hip_pt[1] - sh_pt[1])), 24.0)
                lateral_ext = abs(float(w_pt[0] - sh_pt[0])) > (0.34 * torso_h)
                raised_hand = float(w_pt[1]) < (float(hip_pt[1]) - 0.18 * torso_h)
                if not (lateral_ext or raised_hand):
                    continue

            if has(elbow_i):
                e_pt = kp_xy[elbow_i]
                palm = w_pt + 0.38 * (w_pt - e_pt)
                palms.append((float(palm[0]), float(palm[1])))
            else:
                palms.append((float(w_pt[0]), float(w_pt[1])))
        return palms

    def _update_hand_interactions(
        self,
        mem: _TrackMemory,
        tid: int,
        palms_xy: list[tuple[float, float]],
        dots_cfg: list,
        dots_xy: np.ndarray,
        mapper: ShelfPlaneMapper,
        timestamp_s: float,
    ) -> ActionState | None:
        """Detect PICK-UP and PUT-BACK inside the REACH floor band using Virtual Palm + Gaze weighting."""
        if mem.depth_band != "REACH" or len(dots_cfg) == 0:
            for picked_did in mem.dot_pick_times:
                mem.dot_hand_left_after_pick.add(picked_did)
            return None

        dt = 0.04
        currently_inside: set[str] = set()
        triggered: ActionState | None = None

        # Match each active palm to its highest-scoring nearby White Dot
        for px, py in palms_xy:
            px_per_cm = mapper.local_px_per_cm(px, py)
            best_did: str | None = None
            best_score = -1.0

            for idx, d in enumerate(dots_cfg):
                grab_r_px = float(np.clip(d.grab_radius_cm * px_per_cm, 26.0, 68.0))
                dist = math.hypot(px - float(dots_xy[idx, 0]), py - float(dots_xy[idx, 1]))
                if dist <= grab_r_px:
                    dist_score = 1.0 - (dist / grab_r_px)
                    gaze_bonus = max(mem.dot_charges.get(d.dot_id, 0.0), 0.2)
                    score = 0.65 * dist_score + 0.35 * gaze_bonus
                    if score > best_score:
                        best_score = score
                        best_did = d.dot_id

            if best_did is not None:
                currently_inside.add(best_did)

        for d in dots_cfg:
            did = d.dot_id
            if did in currently_inside:
                prev_dwell = mem.wrist_dwell_s.get(did, 0.0) + dt
                mem.wrist_dwell_s[did] = prev_dwell
                has_attention = mem.dot_charges.get(did, 0.0) >= 0.18 or mem.facing_stay_s >= 0.7

                if prev_dwell >= 0.32 and has_attention:
                    if did not in mem.dot_pick_times:
                        # First confirmed reach -> PICK-UP!
                        mem.dot_pick_times[did] = timestamp_s
                        mem.had_engagement = True
                        self._looker_ids.add(tid)
                        self._dot_lookers.setdefault(did, set()).add(tid)
                        self._pickup_customer_ids.add(tid)
                        self._dot_pickups[did] = self._dot_pickups.get(did, 0) + 1
                        self._dot_last_event[did] = ("PICK_UP", timestamp_s)
                        self._push_event(
                            InteractionEvent(
                                timestamp_s=timestamp_s,
                                track_id=tid,
                                dot_id=did,
                                dot_name=d.name,
                                event_type="PICK_UP",
                                detail="Virtual-palm grab in Reach Band",
                            )
                        )
                        triggered = "PICK-UP"
                    elif (
                        did in mem.dot_hand_left_after_pick
                        and did not in mem.dot_putback_logged
                        and (timestamp_s - mem.dot_pick_times[did]) >= 1.0
                    ):
                        # Hand retracted after pick-up and returned >=1.0s later -> PUT-BACK hesitation!
                        mem.dot_putback_logged.add(did)
                        self._dot_putbacks[did] = self._dot_putbacks.get(did, 0) + 1
                        self._dot_last_event[did] = ("PUT_BACK", timestamp_s)
                        self._push_event(
                            InteractionEvent(
                                timestamp_s=timestamp_s,
                                track_id=tid,
                                dot_id=did,
                                dot_name=d.name,
                                event_type="PUT_BACK",
                                detail="Item returned to shelf slot",
                            )
                        )
                        triggered = "PUT-BACK"
            else:
                mem.wrist_dwell_s[did] = 0.0
                if did in mem.dot_pick_times:
                    mem.dot_hand_left_after_pick.add(did)

        return triggered

    @staticmethod
    def _check_crouching(
        mem: _TrackMemory,
        bbox_xyxy: tuple[float, float, float, float],
        kp_xy: np.ndarray,
        kp_cf: np.ndarray,
        kp_thresh: float,
        depth_band: DepthBand,
    ) -> bool:
        if depth_band != "REACH":
            return False
        _, y1, _, y2 = bbox_xyxy
        span = max(y2 - y1, 1.0)
        if len(kp_cf) > 16 and kp_cf[5] >= kp_thresh and kp_cf[15] >= kp_thresh:
            span = max(float(kp_xy[15, 1] - kp_xy[5, 1]), 1.0)
        if mem.smoothed_vel_px_s < 40.0 and span > mem.max_body_span_px:
            mem.max_body_span_px = span
        elif mem.max_body_span_px <= 1.0:
            mem.max_body_span_px = span
        return mem.max_body_span_px > 40.0 and (span / mem.max_body_span_px) < 0.68

    @staticmethod
    def _decay_all_actor_dots(mem: _TrackMemory, dt: float, params) -> None:
        t_fill = max(params.ring_fill_duration_s, 1.0)
        step = dt * (params.decay_ratio / t_fill)
        for did in list(mem.dot_charges.keys()):
            mem.dot_charges[did] = max(0.0, mem.dot_charges[did] - step)

    def _push_event(self, ev: InteractionEvent) -> None:
        self._events.insert(0, ev)
        if len(self._events) > 60:
            self._events.pop()

    def _build_analytics_snapshot(self) -> SessionAnalyticsSnapshot:
        passersby_n = len(self._passersby_ids)
        lookers_n = len(self._looker_ids)
        engaged_n = len(self._engaged_ids)
        total_pickups = sum(self._dot_pickups.values())
        total_putbacks = sum(self._dot_putbacks.values())

        attraction_pct = (100.0 * lookers_n / passersby_n) if passersby_n > 0 else 0.0
        conversion_pct = (
            (100.0 * len(self._pickup_customer_ids) / lookers_n) if lookers_n > 0 else 0.0
        )

        rows = self._compute_leaderboard_rows(passersby_n)
        return SessionAnalyticsSnapshot(
            passersby_count=passersby_n,
            lookers_count=lookers_n,
            engaged_count=engaged_n,
            pickups_count=total_pickups,
            putbacks_count=total_putbacks,
            excluded_staff_count=len(self._staff_ids),
            attraction_pct=attraction_pct,
            conversion_pct=conversion_pct,
            leaderboard=rows,
            recent_events=list(self._events[:25]),
        )

    def _compute_leaderboard_rows(self, passersby_n: int) -> list[LeaderboardRow]:
        mode = self.leaderboard_group_mode
        buckets: dict[tuple[str, str], list[str]] = {}

        for d in self.config.goods_dots:
            if mode == "Individual Goods":
                buckets.setdefault(("Good", d.name), []).append(d.dot_id)
            elif mode == "Category":
                buckets.setdefault(("Category", d.tags.category), []).append(d.dot_id)
            elif mode == "Visual Cue":
                buckets.setdefault(("Visual Cue", d.tags.visual_cue), []).append(d.dot_id)
            elif mode == "Placement/Promo":
                buckets.setdefault(("Placement/Promo", d.tags.placement_promo), []).append(d.dot_id)
            else:
                for gtype, gval in d.tags.all_tag_pairs():
                    buckets.setdefault((gtype, f"{gtype}: {gval}"), []).append(d.dot_id)

        rows: list[LeaderboardRow] = []
        for (gtype, label), dot_ids in buckets.items():
            looker_set: set[int] = set()
            engaged_set: set[int] = set()
            dwell_sum = 0.0
            picks = 0
            putbacks = 0

            for did in dot_ids:
                looker_set |= self._dot_lookers.get(did, set())
                engaged_set |= self._dot_engaged.get(did, set())
                dwell_sum += self._dot_total_dwell_s.get(did, 0.0)
                picks += self._dot_pickups.get(did, 0)
                putbacks += self._dot_putbacks.get(did, 0)

            look_n = len(looker_set)
            eng_n = len(engaged_set)
            avg_dwell = (dwell_sum / look_n) if look_n > 0 else 0.0

            attr_rate = min(1.0, look_n / max(passersby_n, 1)) if passersby_n > 0 else 0.0
            eng_rate = min(1.0, eng_n / max(look_n, 1)) if look_n > 0 else 0.0
            net_picks = max(0.0, float(picks) - 0.5 * float(putbacks))
            conv_rate = min(1.0, net_picks / max(look_n, 1)) if look_n > 0 else 0.0

            aes = float(np.clip(100.0 * (0.40 * attr_rate + 0.25 * eng_rate + 0.35 * conv_rate), 0.0, 100.0))

            if passersby_n < 2 and look_n == 0:
                quadrant = "Awaiting Traffic"
            elif attr_rate >= 0.32 and conv_rate >= 0.28 and putbacks < max(picks, 1):
                quadrant = "Star Performer"
            elif attr_rate < 0.32 and look_n > 0 and conv_rate >= 0.35:
                quadrant = "Hidden Gem"
            elif (attr_rate >= 0.32 or eng_n > 0) and (conv_rate < 0.28 or (putbacks >= picks and putbacks > 0)):
                quadrant = "Friction Trap"
            else:
                quadrant = "Dead Space"

            rows.append(
                LeaderboardRow(
                    key=label,
                    group_type=gtype,
                    lookers=look_n,
                    engaged_count=eng_n,
                    avg_dwell_s=avg_dwell,
                    pick_ups=picks,
                    put_backs=putbacks,
                    aes_score=aes,
                    quadrant=quadrant,
                )
            )

        rows.sort(key=lambda r: (r.aes_score, r.pick_ups, r.lookers), reverse=True)
        return rows
