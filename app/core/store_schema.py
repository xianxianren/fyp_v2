"""Unified Store Configuration Schema & Session Telemetry Backbone (Safeguard 4).

Separates static store configuration (`configs/*.json`) from live session analytics
so concurrent AI worker reads and UI edits never corrupt configuration files.
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ElementTags(BaseModel):
    """Structured semantic product tags used for AES & Diagnostic Quadrant correlation."""

    category: str = "Beverage"
    visual_cue: str = "High-Contrast Pack"
    placement_promo: str = "Eye-Level"

    def all_tag_pairs(self) -> list[tuple[str, str]]:
        return [
            ("Category", self.category),
            ("Visual Cue", self.visual_cue),
            ("Placement/Promo", self.placement_promo),
        ]


class GoodsDot(BaseModel):
    """Anchored merchandise White Dot on a Function 1 shelf view (normalized [0, 1] coords)."""

    dot_id: str
    shelf_id: str = "shelf_a"
    name: str
    x_norm: float = Field(ge=0.0, le=1.0)
    y_norm: float = Field(ge=0.0, le=1.0)
    grab_radius_cm: float = 12.0
    tags: ElementTags = Field(default_factory=ElementTags)

    def to_px(self, width: int, height: int) -> tuple[float, float]:
        return (self.x_norm * width, self.y_norm * height)


class ShelfUnit(BaseModel):
    """Unified shelf definition across Function 3 (2D map), Function 2 (overhead), and Function 1 (aisle)."""

    shelf_id: str
    name: str
    width_cm: float = 140.0
    height_cm: float = 180.0
    # Function 3: [x, y, w, h] on 2D floorplan grid
    floorplan_rect: list[float] = Field(default_factory=lambda: [120.0, 80.0, 180.0, 48.0])
    # Function 2: overhead floor zone polygon (normalized [0, 1])
    f2_overhead_roi: list[list[float]] = Field(default_factory=list)
    # Function 1: 4-corner planar homography quad [TL, TR, BR, BL] in normalized [0, 1] frame coords
    f1_quad_norm: list[list[float]] = Field(default_factory=list)
    # Function 1: optional floor reach polygon [TL, TR, BR, BL]; auto-derived below shelf base if empty
    f1_reach_band_norm: list[list[float]] = Field(default_factory=list)


class StaffProfile(BaseModel):
    """Worker exclusion profile combining ArUco fiducial latch + sticky torso HSV signatures."""

    aruco_enabled: bool = True
    aruco_dict_name: str = "DICT_4X4_50"
    valid_aruco_ids: list[int] = Field(default_factory=lambda: list(range(0, 50)))
    # Flattened L1-normalized 8x6 Hue-Saturation histograms enrolled from worker torso crops
    uniform_hsv_histograms: list[list[float]] = Field(default_factory=list)
    uniform_rgb_swatches: list[str] = Field(default_factory=list)
    similarity_threshold: float = 0.60


class F1Parameters(BaseModel):
    """Tunable Function 1 computer-vision and attention-ring parameters."""

    pose_conf: float = 0.25
    kp_conf: float = 0.20
    vision_reach_px: float = 250.0
    cone_half_angle_deg: float = 28.0
    stop_look_vel_px_s: float = 65.0
    ring_fill_duration_s: float = 5.0
    decay_ratio: float = 0.45
    max_det: int = 25
    track_max_age_s: float = 3.0


class CameraBinding(BaseModel):
    """CCTV / Video / Webcam / Synthetic stream binding."""

    camera_id: str
    name: str
    role: Literal["f1_shelf", "f2_ceiling"] = "f1_shelf"
    source: str = "synthetic://aisle_demo"
    linked_shelf_ids: list[str] = Field(default_factory=lambda: ["shelf_a"])


class StoreConfig(BaseModel):
    """Root unified store configuration shared by Functions 1, 2, and 3."""

    schema_version: str = "2.1"
    store_id: str
    store_name: str
    preset_brand: str = "7-Eleven"
    shelves: list[ShelfUnit] = Field(default_factory=list)
    goods_dots: list[GoodsDot] = Field(default_factory=list)
    staff_profile: StaffProfile = Field(default_factory=StaffProfile)
    cameras: list[CameraBinding] = Field(default_factory=list)
    f1_params: F1Parameters = Field(default_factory=F1Parameters)


def save_store_config(config: StoreConfig, path: str | Path) -> float:
    """Atomically write StoreConfig JSON to disk so crashes or UI reads never see partial writes."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    payload = config.model_dump_json(indent=2)
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, target)
    return time.time()


def load_store_config(path: str | Path) -> StoreConfig:
    """Load and validate StoreConfig JSON from disk."""
    target = Path(path)
    return StoreConfig.model_validate_json(target.read_text(encoding="utf-8"))


def build_default_preset(brand: Literal["7-Eleven", "99 Speedmart"]) -> StoreConfig:
    """Create ready-to-run store presets with calibrated shelf quad, goods dots, and tags."""
    # Calibrated shelf front quad [TL, TR, BR, BL] matching the 1280x720 aisle perspective
    shelf_quad = [[0.14, 0.12], [0.82, 0.14], [0.83, 0.68], [0.13, 0.69]]

    if brand == "7-Eleven":
        dots = [
            GoodsDot(
                dot_id="d_slurpee_cup",
                name="7-Select Iced Coffee 240ml",
                x_norm=0.23,
                y_norm=0.28,
                tags=ElementTags(
                    category="Beverage",
                    visual_cue="Bright Red Pack",
                    placement_promo="Eye-Level + Promo Tag",
                ),
            ),
            GoodsDot(
                dot_id="d_milo_can",
                name="Milo Original Can 240ml",
                x_norm=0.36,
                y_norm=0.28,
                tags=ElementTags(
                    category="Beverage",
                    visual_cue="Signature Green",
                    placement_promo="Eye-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_100plus",
                name="100Plus Isotonic 500ml",
                x_norm=0.49,
                y_norm=0.29,
                tags=ElementTags(
                    category="Beverage",
                    visual_cue="High-Contrast Blue",
                    placement_promo="Eye-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_lays_spicy",
                name="Lay's Hot & Spicy Chips",
                x_norm=0.63,
                y_norm=0.29,
                tags=ElementTags(
                    category="Snack",
                    visual_cue="Bright Red Pack",
                    placement_promo="Eye-Level + Promo Tag",
                ),
            ),
            GoodsDot(
                dot_id="d_oreo_roll",
                name="Oreo Vanilla Roll 133g",
                x_norm=0.25,
                y_norm=0.45,
                tags=ElementTags(
                    category="Snack",
                    visual_cue="High-Contrast Blue",
                    placement_promo="Waist-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_maggi_cup",
                name="Maggi Hot Cup Kari",
                x_norm=0.41,
                y_norm=0.45,
                tags=ElementTags(
                    category="Instant Food",
                    visual_cue="High-Contrast Yellow",
                    placement_promo="Waist-Level + Promo Tag",
                ),
            ),
            GoodsDot(
                dot_id="d_kitkat_chunky",
                name="KitKat Chunky Twin",
                x_norm=0.57,
                y_norm=0.46,
                tags=ElementTags(
                    category="Snack",
                    visual_cue="Bright Red Pack",
                    placement_promo="Waist-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_mineral_15l",
                name="Spritzer Mineral Water 1.5L",
                x_norm=0.33,
                y_norm=0.60,
                tags=ElementTags(
                    category="Beverage",
                    visual_cue="Minimalist Clear",
                    placement_promo="Bottom-Shelf",
                ),
            ),
            GoodsDot(
                dot_id="d_tissue_pack",
                name="Premier Pocket Tissue 4s",
                x_norm=0.54,
                y_norm=0.60,
                tags=ElementTags(
                    category="Personal Care",
                    visual_cue="Minimalist Clear",
                    placement_promo="Bottom-Shelf",
                ),
            ),
        ]
        swatches = ["#15803D", "#EA580C"]
        store_id = "store_7e_01"
        store_name = "7-Eleven Bukit Bintang #042"
    else:
        dots = [
            GoodsDot(
                dot_id="d_milo_1kg",
                name="Milo Activ-Go Pouch 1kg",
                x_norm=0.24,
                y_norm=0.29,
                tags=ElementTags(
                    category="Beverage",
                    visual_cue="Signature Green",
                    placement_promo="Eye-Level + Promo Tag",
                ),
            ),
            GoodsDot(
                dot_id="d_nescafe_refill",
                name="Nescafe Classic Refill 200g",
                x_norm=0.39,
                y_norm=0.29,
                tags=ElementTags(
                    category="Beverage",
                    visual_cue="Bright Red Pack",
                    placement_promo="Eye-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_maggi_5pack",
                name="Maggi Kari 5-Pack Bundle",
                x_norm=0.55,
                y_norm=0.29,
                tags=ElementTags(
                    category="Instant Food",
                    visual_cue="Bright Red Pack",
                    placement_promo="Eye-Level + Promo Tag",
                ),
            ),
            GoodsDot(
                dot_id="d_indomie_5pack",
                name="Indomie Mi Goreng 5-Pack",
                x_norm=0.70,
                y_norm=0.30,
                tags=ElementTags(
                    category="Instant Food",
                    visual_cue="High-Contrast Yellow",
                    placement_promo="Eye-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_hup_seng",
                name="Hup Seng Cream Crackers 428g",
                x_norm=0.28,
                y_norm=0.46,
                tags=ElementTags(
                    category="Snack",
                    visual_cue="High-Contrast Yellow",
                    placement_promo="Waist-Level",
                ),
            ),
            GoodsDot(
                dot_id="d_sardine_can",
                name="Ayam Brand Sardines 425g",
                x_norm=0.46,
                y_norm=0.46,
                tags=ElementTags(
                    category="Canned Food",
                    visual_cue="Bright Red Pack",
                    placement_promo="Waist-Level + Promo Tag",
                ),
            ),
            GoodsDot(
                dot_id="d_cooking_oil",
                name="Buruh Cooking Oil 5kg",
                x_norm=0.35,
                y_norm=0.61,
                tags=ElementTags(
                    category="Household",
                    visual_cue="High-Contrast Yellow",
                    placement_promo="Bottom-Shelf",
                ),
            ),
            GoodsDot(
                dot_id="d_rice_5kg",
                name="Cap Rambutan Rice 5kg",
                x_norm=0.58,
                y_norm=0.61,
                tags=ElementTags(
                    category="Household",
                    visual_cue="High-Contrast Blue",
                    placement_promo="Bottom-Shelf",
                ),
            ),
        ]
        swatches = ["#0D9488", "#1E40AF"]
        store_id = "store_99sm_01"
        store_name = "99 Speedmart Taman Connaught #118"

    return StoreConfig(
        store_id=store_id,
        store_name=store_name,
        preset_brand=brand,
        shelves=[
            ShelfUnit(
                shelf_id="shelf_a",
                name="Aisle 1 — Main Gondola Rack",
                width_cm=160.0,
                height_cm=180.0,
                f1_quad_norm=shelf_quad,
            )
        ],
        goods_dots=dots,
        staff_profile=StaffProfile(
            aruco_enabled=True,
            uniform_rgb_swatches=swatches,
        ),
        cameras=[
            CameraBinding(
                camera_id="cam_f1_01",
                name="CAM-01 Shelf Aisle Front",
                role="f1_shelf",
                source="synthetic://aisle_demo",
                linked_shelf_ids=["shelf_a"],
            )
        ],
    )


@dataclass
class InteractionEvent:
    """Timestamped retail interaction bookmark."""

    timestamp_s: float
    track_id: int
    dot_id: str
    dot_name: str
    event_type: Literal["LOOK_ notice", "ENGAGED_FULL", "PICK_UP", "PUT_BACK", "EMPTY_SLOT"]
    detail: str = ""


@dataclass
class LeaderboardRow:
    """Computed analytics row for the Structured Element Tag / Goods Leaderboard."""

    key: str
    group_type: str
    lookers: int
    engaged_count: int
    avg_dwell_s: float
    pick_ups: int
    put_backs: int
    aes_score: float
    quadrant: str


@dataclass
class SessionAnalyticsSnapshot:
    """Immutable UI-safe telemetry snapshot emitted each processed frame."""

    passersby_count: int = 0
    lookers_count: int = 0
    engaged_count: int = 0
    pickups_count: int = 0
    putbacks_count: int = 0
    excluded_staff_count: int = 0
    attraction_pct: float = 0.0
    conversion_pct: float = 0.0
    leaderboard: list[LeaderboardRow] = field(default_factory=list)
    recent_events: list[InteractionEvent] = field(default_factory=list)


def export_analytics_csv(snapshot: SessionAnalyticsSnapshot, csv_path: str | Path) -> Path:
    """Export current funnel summary and leaderboard table to CSV."""
    out = Path(csv_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Passersby", snapshot.passersby_count])
        writer.writerow(["Lookers", snapshot.lookers_count])
        writer.writerow(["Attraction_Pct", f"{snapshot.attraction_pct:.1f}"])
        writer.writerow(["Engaged_Full_Ring", snapshot.engaged_count])
        writer.writerow(["Pick_Ups", snapshot.pickups_count])
        writer.writerow(["Put_Backs", snapshot.putbacks_count])
        writer.writerow(["Conversion_Pct", f"{snapshot.conversion_pct:.1f}"])
        writer.writerow(["Excluded_Staff", snapshot.excluded_staff_count])
        writer.writerow([])
        writer.writerow(
            [
                "Group_Type",
                "Element_Tag_Or_Good",
                "Lookers",
                "Engaged_Full",
                "Avg_Dwell_s",
                "Pick_Ups",
                "Put_Backs",
                "AES_Score",
                "Diagnostic_Quadrant",
            ]
        )
        for row in snapshot.leaderboard:
            writer.writerow(
                [
                    row.group_type,
                    row.key,
                    row.lookers,
                    row.engaged_count,
                    f"{row.avg_dwell_s:.2f}",
                    row.pick_ups,
                    row.put_backs,
                    f"{row.aes_score:.1f}",
                    row.quadrant,
                ]
            )
    return out
