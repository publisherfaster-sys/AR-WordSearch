"""All tunable parameters in one place."""
from dataclasses import dataclass, replace


@dataclass
class Config:
    # ---- T1: video -------------------------------------------------------
    frame_width: int = 1280       # frames wider than this are scaled down
    detect_width: int = 640       # grid detection / tracking run on this width

    # ---- T2: grid detection ----------------------------------------------
    min_cells: int = 8            # smallest grid side allowed by the task
    max_cells: int = 16           # largest grid side allowed by the task
    min_quad_area: float = 0.008  # candidate area / downscaled image area
    max_candidates: int = 6       # how many quadrilaterals are scored
    score_size: int = 160         # warp size used to score a candidate
    analysis_size: int = 320      # warp size used for the final row/col count
    min_grid_score: float = 0.25  # periodicity strength needed on both axes
    cell: int = 40                # cell side (px) of the final square warp
    max_blobs: float = 1.7        # ink blobs per cell (more = not a letter grid)

    # ---- T3: letters and search -------------------------------------------
    binarize: str = "bgnorm"      # bgnorm | adaptive | otsu | clahe
    seg_level: float = 0.5        # segmentation threshold = this x Otsu (generous)
    dot_levels: tuple = (0.3, 0.42, 0.54, 0.66, 0.78)   # Arabic: dot/body separation, x the letter's own ink
    hole_penalty: float = 0.0     # second feature (holes): 0 = off, see experiments/exp_reader.py
    low_conf: float = 0.72        # below this a cell is "uncertain"
    close_margin: float = 0.10    # runner-up this close is a real alternative
    max_substitutions: int = 2    # tolerant search limit
    max_unclear: float = 0.30     # more uncertain cells than this: no word is announced

    # ---- T4: tracking and state machine ------------------------------------
    lock_frames: int = 3          # consistent detections needed to lock
    lock_motion_px: float = 14.0  # max corner motion between them (full res)
    read_votes: int = 5           # frames voted before the first search
    sharp_ratio: float = 0.55     # frame must be this sharp vs the best seen
    redetect_every: int = 10      # full detection period while tracking
    verify_every: int = 2         # every N-th re-detection also re-reads
    max_points: int = 220         # LK feature points
    reseed_below: int = 120
    min_inliers: int = 14
    ransac_px: float = 1.5        # in downscaled pixels
    max_track_err: float = 1.6    # mean reprojection error (downscaled px)
    lost_hold: int = 8            # frames the LOST state stays on screen
    occl_cell: int = 20           # cell size of the occlusion comparison
    occl_low: float = 0.38        # NCC below -> cell is covered
    occl_high: float = 0.55       # NCC above -> cell is visible again
    gone_fraction: float = 0.6    # this many covered cells = sheet is gone
    gone_frames: int = 6
    smooth_px: float = 5.0        # pose smoothing: motion that disables it

    # ---- T5: drawing --------------------------------------------------------
    opacity: float = 0.55
    line_width: float = 0.62      # of a cell


def arabic_config(cfg):
    """B1: dots are small, so cells are warped larger, and every dot is one
    more ink blob in the cell. Reading takes longer than for A-Z, so the sheet
    is re-read less often while it is tracked."""
    return replace(cfg, cell=56, max_blobs=3.2, verify_every=6)
