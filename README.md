# Two-Camera View Implementation Plan (Grounded in Your `sync1` / `sync2` Dataset — Zero Base-Code Upgrades)

> [!IMPORTANT]
> **Status & Constraints**
> - **Zero base-code edits:** Existing scripts in `strobe/`, `scripts/`, `anyvideo/`, `clip_test/`, and `Simple_CV/` remain untouched. All 2-camera preparation, calibration, time sync, fusion, and dual-view rendering live in an additive `two_cam/` folder.
> - **`sync1` downloaded locally & inspected** in gitignored `data/two_cam/sync1/` (`sync2` catalogued and ready to download next).

---

## 1. Empirical Dataset Audit (`sync1` Verified Directly; `sync2` Catalogued)

### Drive Inventory (`1myNMHQMRZnmDPoQMgvZC0SGgi6YmfYCy`)
- **`sync1/`** (downloaded to `data/two_cam/sync1/`):
  - **Cam A (`clutch`):** `clutch-footage-landscape - Trim.mp4` (`76.2 MB`)
  - **Cam B (`cam1`):** `capture-cam1-03-Dec-2026_17-45-28 - Trim.mp4` (`722.1 MB`)
- **`sync2/`** (on Drive, ready to pull after `sync1` passes validation):
  - **Cam A (`clutch`):** `clutch-footage-landscape (1) - Trim.mp4` (`83.4 MB`)
  - **Cam B (`cam1`):** `capture-cam1-03-Dec-2026_18-08-01 - Trim.mp4` (`793.0 MB`)

### Verified Technical Specs & Critical Findings (`sync1`)

| Property | Cam A (`clutch_landscape_trim.mp4`) | Cam B (`capture_cam1_trim.mp4`) | Direct Engineering Consequence (Zero Base Edits) |
|---|---|---|---|
| **Camera Viewpoint** | Centered behind **End-A baseline** (exact same court & mount geometry as `Serv30`!) | Directly opposite behind **End-B baseline** (180° opposed; ~1.0–1.5 m visible behind End-B baseline!) | **Ideal opposite-baseline 2-cam pair!** Local-near calibration on both views + exact $180^\circ$ canonical flip lets unmodified `strobe/` call **both halves** as near halves. |
| **Native Resolution** | **`1280 × 720`** (16:9, H.264, 2.0 Mbps) | **`1936 × 1216`** (16:10 industrial sensor, H.264, 20.0 Mbps) | Existing `strobe/` hardcodes `1920 × 1080` in 6 files (`strobe2`, `clean_shimmer`, `court_region`, `best_detection`, `window_detection2`, `arc_detect`). A one-time undistort+normalize step to `1920 × 1080` solves resolution compatibility cleanly without touching `strobe/`. |
| **Lens Distortion** | Mild barrel distortion ($k_1 \approx -0.016$, matching `demo/camera_refined.json`) | **Heavy barrel distortion** (End-B baseline is strongly bowed downward across the bottom of the frame!) | Running `scripts/fit_court.py`'s straight-line SVD fit on raw `cam1` would fail by 15–30 px. **Must calibrate `(f, k1, k2)` on curved lines FIRST and undistort `cam1` into a distortion-free `1920 × 1080` video**—which simultaneously makes unmodified `strobe/linecall2.py` & `nearcall.py` (which assume `dist = 0`) geometrically exact! |
| **Frame Rate & Dropped Frames** | **`20.00 fps`** (`5997 frames`, `299.77 s`) — **Confirmed 25 → 20 fps drop cadence** (75 spikes/299 transitions, median spacing 4 frames, `hist=[0,0,0,15,45,14]`, identical to `Serv30`!) | **`30.00 fps`** (`9014 frames`, `300.42 s`) — **Zero dropped frames** (clean constant `33.33 ms` PTS!) | **`clutch` uses existing `strobe/frame_gaps.py`** (40/80 ms recovery). **`cam1` MUST bypass `frame_gaps.py`** and pass exact `t0 + k / 30.0043` timestamps into `frame_times.json` (verified: `strobe/nearcall.py:43` converts any `times_real` in seconds cleanly, so unmodified `nearcall.py` works natively at 30 fps!). |
| **Audio & Time Sync** | Active AAC audio (`rms = 0.079`) | **100% SILENT AAC track (`rms = 0.00000`)** | **Acoustic sync is impossible.** Visual inspection of `t = 0..6 s` confirms `sync1` is **already pre-trimmed within `< 1.0 s`**! Visual **epipolar ball-track sync** over a tight $\pm 2.0\text{ s}$ search locks $(\Delta t, \alpha)$ to **2–4 ms** cleanly. |
| **Scene Clutter Hazards** | Far player wearing **optic yellow-green shirt + neon yellow shoes**; adjacent court through right fence; `clutch.` watermark | Same **yellow-green shirt + neon yellow shoes** on near-left player; indoor ceiling LED glare streaks; glass court visible behind End A; crisp motion-blur ball streaks | `strobe2.py` YOLO11x-seg masks the player's body/shoes, and Level-2 **epipolar filtering ($d_{\text{epi}} \le 10\text{ px}$)** eliminates any remaining neon-shoe or adjacent-court false detections. |

---

## 2. Architecture: Zero-Modification Additive Wrapper (`two_cam/`)

```mermaid
flowchart TD
    RAW_A["Raw Cam A: clutch (1280x720, 20fps)"] --> PREP["Step 1: two_cam/calibrate_and_rectify.py\n- Curved-line Brown-Conrady calibration (cam1 + clutch)\n- Undistort + normalize both to 1920x1080 (dist=0)\n- Emit local-near court.json & camera.json + F_AB"]
    RAW_B["Raw Cam B: cam1 (1936x1216, 30fps, heavy k1)"] --> PREP

    PREP -->|"clutch_1080_rect.mp4\n+ camA_court/camera.json"| PA["Step 2a: Existing strobe/run_pipeline.sh\n(UNMODIFIED; uses frame_gaps.py for 25->20 drops)"]
    PREP -->|"cam1_1080_rect.mp4\n+ camB_court/camera.json"| PB["Step 2b: Existing strobe/run_pipeline.sh\n(UNMODIFIED; exact 30fps frame_times.json)"]

    PA & PB --> SYNC["Step 3: two_cam/sync_time.py\nVisual epipolar ball-track sync over +-2.0 s\nMinimizes median Sampson error(u_A(t), u_B(alpha*t+dt))"]

    SYNC --> L1["Step 4 (Level 1): two_cam/merge_halves.py\n180-deg flip (X=W-X_B, Y=L-Y_B) -> canonical court\nSplit-half calls + cross-net serve/rally FSM\n+ wrapper fix for nearcall.py:102 corner bug & 2.54cm bias"]
    SYNC --> L2["Step 5 (Level 2): two_cam/stereo_fuse.py\nDirect 3D ray-ray triangulation across Cam A + Cam B\nEpipolar outlier filter + occlusion fallback\n3D Z-bounce vs Z>0.25m hit separation + unified calls"]

    L1 & L2 --> VIZ["Step 6: two_cam/render_dual.py & eval_dual.py\nSynced side-by-side Cam A + Cam B + 2D court & Z-height HUD\n+ dual-view zoomed bounce review sheets"]
```

### Canonical 3D Coordinate Frame & Exact $180^\circ$ Court Transform
- **Canonical World Frame** = Camera A (`clutch`)'s frame: $X \in [0, 6.096\text{ m}]$ left-to-right from `clutch`, $Y \in [0, 13.4112\text{ m}]$ from End A (`clutch` baseline) to End B (`cam1` baseline), $Z$ up.
- **Camera B (`cam1`) Local-Near Frame** (used exclusively while running unmodified `strobe/`): $Y_B = 0$ is End-B baseline, $X_B = 0$ is `cam1`'s left sideline.
- **Exact Canonical Mapping in `two_cam/`:**
  $$X = W - X_B, \qquad Y = L - Y_B, \qquad Z = Z_B$$
  $$R_B^{\text{world}} = R_B \, R_z(180^\circ), \qquad \mathbf{t}_B^{\text{world}} = \mathbf{t}_B + R_B \begin{bmatrix} W \\ L \\ 0 \end{bmatrix}$$

---

## 3. Step-by-Step Execution Plan on `sync1` (Then Repeat on `sync2`)

### Step 1: Dual Calibration & Distortion-Free `1920 × 1080` Rectification (`two_cam/calibrate_and_rectify.py`)
1. Extract 40-frame median backgrounds `work/sync1_clutch_bg.png` (`1280×720`) and `work/sync1_cam1_bg.png` (`1936×1216`).
2. **Cam A (`clutch`):** Verify whether existing `work/serv30_camera.json` / `demo/camera_refined.json` scaled by `1280/1920` already aligns within ~1–2 px, then refine `(f, k1, rvec, tvec)` on `sync1_clutch_bg.png` painted lines + 3 net-top points (`36 in` posts, `34 in` center), properly accounting for the **2.54 cm paint-centerline inset**.
3. **Cam B (`cam1`):** Jointly fit `(f, k1, k2, rvec, tvec)` directly on curved painted-line normal samples + 3 net-top points in `1936×1216` (no straight-line assumption before undistortion!).
4. **Rectify both clips once** (`cv2.initUndistortRectifyMap` + `ffmpeg` / OpenCV H.264) into `1920 × 1080` distortion-free (`dist = [0, 0, 0, 0]`) proxies for a **60 s test stretch first** (e.g., `t = 0..60 s`), outputting:
   - `work/sync1_camA_court.json` & `work/sync1_camA_camera.json` (in rectified `1920×1080` space, `dist = 0`)
   - `work/sync1_camB_court.json` & `work/sync1_camB_camera.json` (local-near rectified `1920×1080`, `dist = 0`)
   - `work/sync1_rig.json` (both poses in Canonical World Frame + Fundamental Matrix $F_{AB}$)
   - Overlay verification PNGs confirming $< 1.0\text{ px}$ residual across **every** court line & net top in both views!

### Step 2: Run Existing `strobe/run_pipeline.sh` Unmodified on Both Rectified Views (`two_cam/run_both_cams.sh`)
- **Pre-requisite check:** Verify `work/yolo11x-seg.pt` and `work/yolo11m-pose.pt` are downloaded (via `README.md` Section 1) and check local CUDA GPU availability (`torch 2.5.1+cu121` is already installed on this machine!).
- Run `strobe/run_pipeline.sh` on a **first 60 s clip** (`0..60 s`) of both `clutch_rect_1080.mp4` and `cam1_rect_1080.mp4`:
  - Pass `SKIP_SAA=1` on the first pass (~10× faster — finishes 60 s in ~2–3 min instead of ~35 min!).
  - Pass per-camera `FAR_Y` (net row + 30 px computed automatically from each camera's `court.json`) and `NEAR_Y`.
  - **Timestamp handling for `cam1` (30 fps):** Since `cam1` has zero dropped frames, `two_cam/run_both_cams.sh` overwrites `cam1`'s Step-10 `frame_times.json` with exact `t0 + k / 30.0043` timestamps and re-invokes unmodified `strobe/nearcall.py` (Step 12) so `cam1`'s vertical velocities and floor speeds are 100% physically accurate!
  - *(Note: Chunks kept $\le 60\text{ s}$ so `strobe/best_detection.py:16`'s full-clip RAM buffer stays safely under ~7–10 GB.)*

### Step 3: Visual Epipolar Time Synchronization (`two_cam/sync_time.py`)
Because `cam1`'s audio is silent and `sync1` is already trimmed within `< 1 s`:
1. Take `clutch`'s real-time ball track `(t_A, u_A)` (from `camA/final.json` + `camA/frame_times.json`) and `cam1`'s ball track `(t_B, u_B)` (from `camB/final.json` + exact 30 fps times).
2. Grid-search $\Delta t \in [-2.5\text{ s}, +2.5\text{ s}]$ at `5 ms` resolution, then refine $(\Delta t, \alpha)$ at `1 ms` resolution by minimizing the **median symmetric epipolar distance** $d_{\text{epi}}(\mathbf{u}_A(t), \mathbf{u}_B(\alpha t + \Delta t); F_{AB})$ over all co-visible moving ball frames.
3. Gate: Require median epipolar residual **$< 4\text{ px}$** (confirming both calibration accuracy AND sub-frame sync to **~2–4 ms**!). Save `runs/sync1/sync_AB.json`.

### Step 4 (Level 1): Split-Half Synchronized Calling (`two_cam/merge_halves.py`)
Immediate full-court 2-camera calling built directly from `camA/nearcall.json` + `camB/nearcall.json`:
1. Transform `camB` events via $(X, Y) = (W - X_B, L - Y_B)$, remap line names, and align timestamps via `sync_AB.json`.
2. **Ownership:** `clutch` calls End-A half ($Y \le L/2$); `cam1` calls End-B half ($Y > L/2$). Deduplicate net-area overlaps within `0.15 s` / `0.6 m` by lowest `unc_cm`.
3. **Cross-net rally gating:** Require a cross-net ball transition between `camA` and `camB` before calling a live bounce (eliminates pre-serve dribbles and adjacent-court balls), enforce single bounce per crossing (double-bounce ends rally), and apply diagonal **service-box rules (NVZ line = FAULT)** on serves!
4. **Wrapper-level bug safeguards (zero edits to `nearcall.py`):** Recompute exact signed Euclidean boundary distance from `court_m` (bypassing `nearcall.py:102`'s corner `abs(d)` bug) and apply exact USAP outer-edge + `1.7 cm` contact-patch adjustment!

### Step 5 (Level 2): True 3D Stereo Triangulation & Joint Calling (`two_cam/stereo_fuse.py`)
Using the **exact same per-camera 2D tracks (`final.json` / `track.json`)** from Step 2:
1. For every frame timestamp $t$, pair `u_A(t)` and time-interpolated `u_B(t)`:
   - **Both visible & $d_{\text{epi}} \le 10\text{ px}$:** Direct 3D ray-ray triangulation $\mathbf{X}(t) = (X, Y, Z)$ (reusing `pickleball_officiating.calibration.CameraRig.triangulate` or standalone 20-line Gauss-Newton triangulator!).
   - **Epipolar mismatch ($d_{\text{epi}} > 10\text{ px}$):** Reject the outlier view (kills neon yellow shoes, adjacent-court balls, and net flickers instantly!).
   - **Single-view occlusion:** Seamlessly bridge using the unoccluded camera!
2. Detect floor bounces directly in 3D ($Z(t) \to 0.037\text{ m}$ local minimum + $v_z$ flip from $< -1.2$ to $> +0.5\text{ m/s}$), cleanly separating paddle hits ($Z > 0.25\text{ m}$) and net cords ($Y \approx L/2, Z \approx 0.9\text{ m}$) without monocular ambiguity!
3. Fit pre/post 3D aerodynamic trajectories (reusing our already-verified `AerodynamicFactorGraphSolver` + `ProbabilisticLineCaller`!) to get sub-centimetre landing localization + calibrated `IN / OUT / FAULT / TOO CLOSE` verdicts!

### Step 6: Dual-View Visual & Quantitative Verification (`two_cam/render_dual.py` & `eval_dual.py`)
- Render **`runs/sync1/dual_sync_calls.mp4`**: synchronized side-by-side Cam A + Cam B frames with reprojected 3D ball + bounce crosshairs in **both** views, shared top-down 2D court map, live $Z(t)$ height meter, active stereo/single-cam indicator, and call banner.
- Generate **dual-view 5-frame zoomed bounce review sheets** (Cam A + Cam B side-by-side at each call) + epipolar residual & Level-1 vs Level-2 cross-camera agreement report (`cm`).
- Repeat the identical automated workflow on **`sync2`** once `sync1` passes all gates!

---

## 4. Planned File Layout (Additive Only — `two_cam/`)

```text
two_cam/
├── calibrate_and_rectify.py   # Curved-line + net calibration, 180-deg alignment, 1920x1080 undistorted proxy export
├── run_both_cams.sh           # Runs unmodified strobe/run_pipeline.sh on Cam A & Cam B (chunked, exact 30fps fix for cam1)
├── sync_time.py               # Epipolar ball-track time synchronization -> sync_AB.json
├── merge_halves.py            # Level-1 split-half officiating + cross-net FSM + corner/bias wrapper guards
├── stereo_fuse.py             # Level-2 3D ray-ray triangulation + epipolar filter + 3D aerodynamic bounce calling
├── render_dual.py             # Synced side-by-side Cam A + Cam B + top-down court + Z-height video renderer
└── eval_dual.py               # Calibration, epipolar residual, L1-vs-L2 cm agreement, and dual-view zoom review sheets
```
