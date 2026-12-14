# Product Audit & Technical Specification: ZipGrade-Equivalent OMR Assessment Platform

**Document Version:** 2.0 (Coolify PWA + Self-Hosted OpenCV OMR & Hybrid Free Vision API Edition)  
**Target Output:** Mobile-First Progressive Web App (PWA) Scanner & Web Portal + Python FastAPI OMR/PDF Service on Coolify  
**Purpose:** Provide an end-to-end product audit of ZipGrade and a complete, engineering-ready technical specification to build an equivalent—and technically superior—assessment grading platform with zero App Store fees and zero per-scan SaaS API costs.

---

## Table of Contents

1. [Section 1: Comprehensive Audit of Existing ZipGrade](#section-1-comprehensive-audit-of-existing-zipgrade)
2. [Section 2: System Architecture & Coolify-Native Tech Stack](#section-2-system-architecture--coolify-native-tech-stack)
3. [Section 3: Detailed OMR Computer Vision & Hybrid OCR Pipeline](#section-3-detailed-omr-computer-vision--hybrid-ocr-pipeline)
4. [Section 4: Canonical Answer Sheet Layout & Custom Wizard Schema](#section-4-canonical-answer-sheet-layout--custom-wizard-schema)
5. [Section 5: Data Model & Database Schema](#section-5-data-model--database-schema)
6. [Section 6: Grading Engine & Psychometric Formulas](#section-6-grading-engine--psychometric-formulas)
7. [Section 7: API Endpoints, Offline PWA Sync & Implementation Roadmap](#section-7-api-endpoints-offline-pwa-sync--implementation-roadmap)
8. [Section 8: Coolify Deployment Blueprint (`docker-compose.yml` & Env Config)](#section-8-coolify-deployment-blueprint)

---

## Section 1: Comprehensive Audit of Existing ZipGrade

### 1.1 Product Overview & Value Proposition

ZipGrade is an Optical Mark Recognition (OMR) assessment platform that turns standard consumer smartphones and tablets into portable optical test scanners, eliminating the need for dedicated legacy hardware (e.g., $1,000+ Scantron machines) and proprietary thick-cardstock answer forms.

- **Core Value Proposition:** Instant grading (~1–2 seconds per paper) on plain white copy paper, zero dependency on classroom Wi-Fi during scanning, and rich item-level analytics at a fraction of legacy institutional hardware costs.
- **Dual-Surface Architecture (Adapted for Coolify PWA):**
  1. **Mobile-First PWA Scanner (iOS Safari & Android Chrome via HTTPS):** Replaces native App Store binaries with an installable *"Add to Home Screen"* Next.js Progressive Web App using `getUserMedia`, in-browser `OpenCV.js` WASM auto-shutter, and `IndexedDB` (`Dexie.js`) + `Serwist` offline caching. Works offline in dead-zone classrooms and syncs asynchronously when connectivity resumes.
  2. **Web Portal & Self-Hosted Scan API (Coolify Cloud):** Centralized administration for bulk roster CSV imports, pre-populated PDF answer packet generation, the Custom Answer Sheet Wizard, unlimited self-hosted OpenCV OMR scanning, deep psychometric Item Analysis reports, data exports, and a remote online Student Portal.
- **Monetization / Cost Model:** Existing ZipGrade offers 100 free scans/month and ~$6.99/year Pro. By self-hosting OpenCV OMR on Coolify and pairing it with free-tier Vision APIs (`Gemini 2.5 Flash`, `Groq Vision`) only for handwritten boxes, operating cost is **$0 per scan** (just your existing Coolify VPS).

---

### 1.2 Feature-by-Feature Breakdown of Existing ZipGrade

#### A. Standard & Pre-Filled Answer Sheets
- **Standard Printable Formats:** Distributed as free, plain-paper PDFs/PNGs in **20-question**, **50-question**, and **100-question** layouts.
  - **20-Question Forms:** Available in 1-up, 2-up, and **4-up per page** variants so teachers can slice pages and save paper on daily exit tickets or short quizzes.
  - **50-Question Forms:** Available in 1-up and 2-up layouts; includes a Student ID grid (up to 9 digits) and Key Version selector.
  - **100-Question Forms:** Full-page layout with 5 choices (A–E) per item, Key Version grid, and extended Student ID grid.
- **Pre-Populated Roster PDF Packs:** From the web portal, teachers can select a Class and generate a single multi-page PDF where every student in the roster receives a personalized sheet with their **Name** and **Class** printed in the header, their **Student ID** printed in text, and their **ID bubbles pre-filled** automatically—eliminating student ID bubbling errors during test day.
- **Physical Durability:** Designed for black-and-white laser/inkjet printing on standard 80 gsm copy paper; supports lamination + dry-erase markers for reusable station activities.

#### B. Custom Answer Sheet Wizard
Accessed via the web portal (`Answer Sheets -> Custom Answer Sheet Wizard`), allowing educators to construct bespoke forms from modular blocks:
- **Header & Metadata Blocks:** Configurable title, student name line, date/period line, and optional custom instructions.
- **Student ID Grid:** Configurable length from **1 to 10 numeric digits** (0–9) with optional header labels.
- **Key Version Grid:** Optional block supporting **A–E** or **V.1–V.5** bubbles to identify test forms.
- **Alignment Architecture:** Automatically places **4 outer corner fiducial squares** plus **internal sub-block registration markers** around each question and ID group.
- **Modular Question Blocks:**
  - **Multiple Choice:** Configurable question count per block and **2 to 10 answer options** (e.g., T/F, A–B, A–D, A–E, A–J).
  - **Matching / Combination Rows:** Multi-letter selection supporting combinations of up to 3–5 letters per row.
  - **Gridded Numeric Responses:** Vertical digit columns (0–9) with optional leading negative sign (`-`), decimal point (`.`), and fraction slash (`/`) rows for math/science free-response entry.
  - **Teacher-Graded Rubric Rows:** Dedicated bubble rows labeled with point tiers (or A–E proxies) that the teacher darkens before scanning to incorporate partial credit or essay scores into the automated scan total.

#### C. Optical Mark Recognition (OMR) Camera Engine
- **Fiducial-Based Auto-Shutter:** The live camera viewfinder displays 4 target corner boxes. As soon as all 4 black corner squares on the paper align within the target viewfinders and camera focus stabilizes, the app captures the frame **automatically with zero button presses**.
- **Immediate Visual Feedback:** Plays an optional audio chime/haptic pulse and displays a live overlay with the student's **name**, **raw score**, **percentage**, and a thumbnail highlighting green (correct), red (incorrect), and yellow (missed correct answer) bubbles.
- **Tolerant Mark Detection:** Handles pencil, blue/black ink, highlighter streaks (when ignored properly), and standard eraser smudges reasonably well.
- **Post-Scan "Paper Review" Mode:** Every scanned paper retains a cropped, perspective-rectified image. Teachers can tap any paper, inspect the overlaid detected bubbles against the actual image, and tap to override false positives/negatives caused by stray marks or faint erasures.

#### D. Answer Key & Grading Engine
- **Dual Key Entry Modes:**
  1. **Manual Toggle:** Tap bubbles in a digital grid on mobile or web.
  2. **Scan as Key:** Fill out a physical master sheet and scan it with the camera to populate the key instantly.
- **Multiple Key Versions (Versions A–E):**
  - **Independent Keys:** Completely different answer keys per version (e.g., different tests).
  - **Question Mapping (Scrambled Tests):** When Questions 1–50 are identical across Versions A, B, and C but shuffled in order, the teacher defines a mapping (`Version B Q.1 -> Primary Key Q.14`). Grading uses Version B's order, while Item Analysis aggregates statistics onto the canonical Primary Key questions.
- **Flexible Scoring Policies:**
  - **Per-Question Point Weights:** Custom points (including decimals) per question.
  - **Alternate Correct Answers:** Multiple accepted choices (e.g., `A` *or* `C`) with independent point values.
  - **Partial Credit & Teacher Rubrics:** Assigning reduced point values to alternate answers or rubric bubbles (e.g., `A = 0 pts`, `B = 2 pts`, `C = 5 pts`).
  - **Negative Marking:** Deducting points for incorrect marks while awarding `0` for blanks.
  - **Multi-Bubble Combination Grading:** Requiring exact set match (e.g., `AC` must have both `A` and `C` bubbled) or awarding proportional partial credit per correct mark.

#### E. Classes, Students & Standards Tags
- **Roster Entities:** Students hold `First Name`, `Last Name`, `External Student ID` (school SIS ID), and a numeric `ZipGrade OMR ID` (typically 3–9 digits). Students belong to Classes in a many-to-many relationship.
- **Roster Ingestion:** Bulk CSV upload or clipboard paste with interactive column mapping, deduplication by External ID or OMR ID, and automatic OMR ID generation if missing.
- **Question Tags (Standards Tracking):** Free-form tags attached to individual questions (e.g., `CCSS.MATH.CONTENT.8.EE.A.1`, `Unit-4-Thermodynamics`, `DOK-3`). Tag reports aggregate student and class mastery across multiple quizzes over a semester.

#### F. Psychometric Analytics & Item Analysis
- **Quiz Summary Metrics:** Student count, Minimum, Maximum, Mean, Median, Standard Deviation, Score Distribution Histogram, and reliability coefficient.
- **Item-Level Analytics:**
  - **Facility Index ($p$-value):** Percentage of students answering the item correctly.
  - **Discriminant Factor:** Upper/lower performance split (or point-biserial correlation) identifying questions where high-scoring students performed poorly relative to low-scoring students—a strong signal of a miskeyed answer or ambiguous stem.
  - **Distractor Analysis:** Exact counts and percentages selecting each choice (`A`, `B`, `C`, `D`, `E`, `Blank`, `Multi-mark`).

#### G. Exports, Student Portal & LMS Integration
- **Export Formats:**
  - **CSV / Excel (`.xlsx`):** Raw student scores, item-by-item responses, or full item analysis tables.
  - **PDF Reports:** Class Summary PDF, Individual Full-Page Student Report PDFs, and **Paper-Saving Student Report Strips** (containing score breakdown, item table, and cropped scan image).
- **LMS Integration:** Primarily file-based—clean CSV exports formatted for import into **Canvas**, **Google Classroom**, **Schoology**, **Moodle**, and **Blackboard**.
- **Remote Student Portal:** Teachers can publish a quiz online with student access codes for fully digital or hybrid testing, and optionally allow students to log in to view graded paper scans and item feedback.

---

### 1.3 Audit of Weaknesses, Pain Points & Competitive Gaps

Real-world teacher feedback, academic evaluations, and support forums reveal five concrete pain points in existing ZipGrade. Our architecture directly solves each one:

| # | Existing ZipGrade Pain Point | Root Technical Cause | Our Engineered Solution |
|---|---|---|---|
| **1** | **Printer Scaling & Clipped Corner Errors** (`"Verifying Correct Form"` failure when users print with *"Fit to Page"* at ~94% or staple over a corner square). | Fixed expected aspect/scale tolerances and rigid 4-corner homography dependency on plain black squares without metadata encoding. | **Scale-Invariant ArUco/AprilTag Corner Fiducials + 3-Corner Fallback:** Encode `template_id` and corner ID (`TL/TR/BR/BL`) in compact markers. All coordinates are normalized relative to detected fiducial span, making 85%–105% uniform scaling transparent. If 1 corner is occluded by a staple, infer it via 3 corners + internal sub-block markers. |
| **2** | **Crumpled, Bowed, or Glare-Lit Paper Misreads** (bubble centers drift by 2–4 mm on curled sheets; uneven shadows or glossy paper cause false blanks/marks). | Single global 4-corner planar homography assumes an uncreased flat sheet; global intensity thresholds fail under shadow gradients. | **Piece-Wise Sub-Block Homography + CLAHE:** Re-align each 10-question or ID sub-block independently using its 4 local mini-fiducials. Apply local background-annulus contrast normalization (`R_bg` vs `R_inner`) and run real-time specular glare / shadow-gradient checks before auto-shutter. |
| **3** | **Friction Grading Open-Ended / Short-Answer Questions** (teachers must manually darken a rubric bubble on the student's paper before scanning). | Pure OMR pipeline with no digit recognition support; forces teachers to carry a pencil/marker and bubble tiny circles for partial scores. | **Optional Boxed Digit OCR & Hybrid Free Vision Router:** Support dedicated high-contrast rectangular score boxes and handwritten name fields on custom sheets, cropping only those boxes to **Gemini 2.5 Flash Free Tier** (15 RPM / 1,500 req/day) or **Groq Vision Free Tier**, with a self-hosted **PaddleOCR** fallback on Coolify, alongside classic OMR rubric bubbles. |
| **4** | **Dated UX & Manual CSV Gradebook Transfers** (2013-era web/mobile styling; teachers must download CSVs and re-upload to Google Classroom or Canvas). | Legacy standalone architecture lacking modern OAuth2 LMS API connectors. | **Modern PWA UI + Better-Auth + One-Click LMS Sync:** Clean responsive Next.js PWA UI with **Better-Auth** (Google OAuth stored in Coolify PostgreSQL) plus native **Google Classroom API**, **Canvas REST API**, and **LTI 1.3** grade passback, while retaining universal CSV/XLSX exports. |
| **5** | **Returning Physical Graded Feedback to Students** (digital grades sit in the teacher's phone; handing back unannotated blank-looking bubble sheets confuses students). | Printing individual PDF pages wastes paper; no streamlined compact strip batching or direct student distribution workflow. | **Compact Multi-Up Feedback Strips & Instant Delivery:** Batch 4–6 annotated student strips (showing missed items + cropped scan thumbnail) per A4/Letter sheet, support Bluetooth thermal/label sticker printers for physical sheets, and enable 1-click email or Student Portal release. |

---

## Section 2: System Architecture & Coolify-Native Tech Stack

### 2.1 Scanning API Strategy: Why Self-Hosted OpenCV + Free Vision APIs

Deploying on **Coolify** enables zero-cost, unlimited scanning without paying App Store developer fees ($99/yr + $25) or RapidAPI per-scan SaaS markups:

1. **Why Pure Vision LLM APIs Fail on 50–100 Bubble Grids:** Sending an entire 100-question sheet to a free Vision LLM (`Gemini Flash`, `Llama Vision`) and asking it to transcribe bubbles introduces **row-counting drift** (e.g., shifting Q34 to Q35), takes 3–6 seconds per page, and quickly exhausts 15 RPM free-tier limits during a 30-student stack scan.
2. **Why Third-Party OMR APIs Don't Scale for Free:** Commercial OMR APIs on RapidAPI typically cap free plans at 50–100 calls/month.
3. **The Optimal Hybrid Model:**
   - **Bubbles (`100% Free, Unlimited, < 80 ms`):** Run **Python 3.12 + FastAPI + `opencv-python-headless`** (using `OMRChecker`-style sub-block alignment) inside a Coolify container. Zero external network dependency, zero rate limits, `< 200 MB` RAM footprint, and `> 99.8%` deterministic accuracy.
   - **Handwritten Names, IDs & Rubric Boxes (`Free Cloud Tier + Local Fallback`):** FastAPI sends *only cropped handwriting bounding boxes* (`header_fields`, `ocr_score_boxes`) to **Google Gemini 2.5 Flash Free Tier** (primary) -> **Groq Cloud Vision Free Tier** (secondary) -> self-hosted **PaddleOCR** (offline/quota fallback).

---

### 2.2 High-Level System Architecture

Because **Coolify** provisions automatic **HTTPS (Let's Encrypt via Traefik/Caddy)**, mobile browsers (`iOS Safari` and `Android Chrome`) grant full access to `navigator.mediaDevices.getUserMedia`. The exact same `SheetLayoutDefinition` JSON generated by FastAPI's `ReportLab` engine drives both the in-browser `OpenCV.js` viewfinder and the server-side `opencv-python-headless` grader.

```mermaid
flowchart TD
    subgraph PWA["Mobile-First Next.js PWA (iOS Safari / Android Chrome)"]
        CAM["getUserMedia Camera Stream"] --> WASM["In-Browser OpenCV.js WASM + js-aruco2 (30 FPS Auto-Shutter)"]
        WASM --> IDB[("IndexedDB via Dexie.js + Serwist SW")]
        UI_MOB["Instant Overlay, Paper Review & Sheet Designer"] <--> IDB
        SYNC_M["PWA Background Sync Worker"] <--> IDB
    end

    subgraph Coolify["Coolify Single-VPS Deployment (Traefik Auto-HTTPS)"]
        WEB["Next.js App Container (Port 3000 + Better-Auth)"]
        API["FastAPI Service Container (Port 8000)"]
        OMR["OpenCV-Python-Headless / OMRChecker Engine"]
        PDF["ReportLab PDF + SheetLayoutDefinition Engine"]
        STATS["NumPy / SciPy Psychometric Engine"]
        OCR_R["Hybrid OCR Router"]
        PG[("Coolify 1-Click PostgreSQL 16")]

        WEB <--> PG
        API <--> PG
        API --> OMR
        API --> PDF
        API --> STATS
        API --> OCR_R
    end

    subgraph CloudExt["Free-Tier External Services"]
        R2[("Cloudflare R2 (10 GB/mo Free) or Coolify Volume")]
        GEMINI["Gemini 2.5 Flash API (Free Tier)"]
        GROQ["Groq Vision API (Free Tier) / Local PaddleOCR"]
        EXT_LMS["Google Classroom / Canvas / LTI 1.3"]
    end

    WASM -->|"POST /api/v1/scan (Pre-cropped Frame)"| API
    SYNC_M <-->|"HTTPS Delta Sync (Online Retry)"| API
    WEB <-->|"HTTPS / JSON"| API
    API <--> R2
    OCR_R -->|"Cropped Handwriting Only"| GEMINI
    OCR_R -->|"Fallback"| GROQ
    API -->|"OAuth2 Grade Passback"| EXT_LMS
```

---

### 2.3 Recommended Coolify-Native Tech Stack

| Layer | Recommended Stack | Engineering Rationale for Coolify & Zero-Cost Ops |
|---|---|---|
| **Mobile Scanner & Web Portal** | **Next.js (App Router, TypeScript, Tailwind CSS) as a PWA** | Single unified codebase. Teachers open your Coolify HTTPS URL on iOS/Android, tap *"Add to Home Screen"*, and scan directly via `getUserMedia`—no Apple/Google App Store fees or native build pipelines. |
| **Offline Persistence (Client)** | **`Serwist` (Service Worker) + `Dexie.js` (`IndexedDB`)** | Caches app shell, answer keys, rosters, and pending scan WebP blobs locally when classroom Wi-Fi drops. |
| **Live Viewfinder Auto-Shutter** | **`OpenCV.js` (WebAssembly) + `js-aruco2`** | Runs at 30 FPS inside a browser Web Worker for free. Detects the 4 ArUco corner tags, runs focus/glare checks, snaps a clean frame automatically, and optionally grades 100% offline in WASM if the Coolify server is unreachable. |
| **Scanning & PDF API (Coolify)** | **Python 3.12 + FastAPI + `opencv-python-headless` + `NumPy` + `SciPy`** | Self-hosted zero-cost scanning API (`< 80 ms` per sheet, unlimited volume). Wraps `OMRChecker`-style piece-wise block alignment and computes KR-20 / Cronbach's $\alpha$ / point-biserial statistics. |
| **Answer Sheet PDF Generator** | **`ReportLab` (Python)** inside FastAPI container | Deterministic vector rendering at exact physical points (`72 pt = 1 inch`) that simultaneously emits the printable PDF (A4/Letter, 1-up/2-up/4-up) and the canonical `SheetLayoutDefinition` JSON. |
| **Free Handwriting / OCR Add-on** | **Gemini 2.5 Flash Free Tier $\rightarrow$ Groq Vision Free Tier $\rightarrow$ Local `PaddleOCR`** | Invoked *only* on cropped `header_fields` (student name) or `ocr_score_boxes` (teacher-written score), staying comfortably within free-tier rate limits (`15 RPM`, `1,500 req/day`). |
| **Primary Database** | **PostgreSQL 16** (Coolify 1-Click Database) | Free managed service inside Coolify with `JSONB`, GIN array indexes for question `tags`, and automated volume snapshots. |
| **Image & PDF Storage** | **Cloudflare R2 (Free 10 GB/mo, $0 egress)** *or* **Coolify Volume / MinIO** | R2 stores ~60,000 compressed 150 KB WebP scans within its permanent free tier without filling VPS SSD; Coolify Persistent Volume works as a zero-external-account option. |
| **Authentication** | **Better-Auth** (backed by Coolify PostgreSQL) | $0 per-MAU cost, built-in Google OAuth (enabling seamless Google Classroom token scopes), email/password, and session management. |

---

## Section 3: Detailed OMR Computer Vision & Hybrid OCR Pipeline

To achieve sub-second scanning with near-zero false reads while keeping server costs minimal, the pipeline splits **real-time targeting (Browser WASM)** from **high-precision grading & optional handwriting OCR (Coolify FastAPI)**, with an optional full-WASM offline fallback.

### Stage 1: Browser Frame Acquisition & Downsampling (`getUserMedia` + Web Worker)
- **Camera Constraints:** Request `{ video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } } }` via `navigator.mediaDevices.getUserMedia` (requires Coolify HTTPS).
- **Live Preview Path (Targeting):** Draw each video frame to an offscreen `HTMLCanvasElement` downscaled to `1280 x 720`, extract `ImageData`, convert RGBA to single-channel Luminance (`Y = 0.299R + 0.587G + 0.114B`), and process inside a Web Worker with `OpenCV.js` / `js-aruco2` at 30 FPS so the main UI stays lag-free.
- **High-Resolution Capture Path:** Once Stage 4 (Stability & Focus Gate) triggers, grab the full-resolution `1920 x 1080` (or `ImageCapture.takePhoto()` on Android Chrome) canvas frame, crop tightly to the outer fiducial bounding box + 5% margin, JPEG/WebP-encode at `quality=0.90`, and `POST` to `/api/v1/scan` (or queue into `Dexie.js` `IndexedDB` + run local `OpenCV.js` grading when offline).

### Stage 2: Adaptive Preprocessing & Illumination Normalization
Executed in `opencv-python-headless` on FastAPI (and mirrored in `OpenCV.js` for offline mode):
- **Denoising:** Apply a `3 x 3` Gaussian blur (`cv2.GaussianBlur(gray, (3, 3), 0)`) to suppress sensor shot noise and paper grain without blurring fiducial edges.
- **Uneven Lighting Compensation (CLAHE):** Apply Contrast Limited Adaptive Histogram Equalization (`cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`) to neutralize directional classroom desk shadows.
- **Adaptive Binarization (for Fiducial Contour Detection):**
  ```python
  binary = cv2.adaptiveThreshold(
      blurred, 255,
      cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
      21, 7  # blockSize=21 (scaled with resolution), C=7
  )
  ```
- **Morphological Closing:** Apply a `3 x 3` rectangular closing kernel (`cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)`) to reconnect broken edges caused by low-toner printers or slight paper creases.
- **Specular Glare Check:** In the browser preview loop, compute the fraction of saturated pixels (`Y >= 250`) inside the page ROI. If $> 8\%$ of the expected bubble area is blown out by overhead fluorescent glare, inhibit auto-shutter and display `"Tilt slightly to reduce glare"`.

### Stage 3: Fiducial Marker Detection
Support both **Classic Solid Black Squares** (for backward-compatible simple sheets) and **4x4 Binary ArUco (`DICT_4X4_50`) Markers** (recommended for all generated templates to encode `template_id` and corner orientation `TL, TR, BR, BL`).

- **Candidate Extraction Algorithm:**
  1. Run `cv2.aruco.detectMarkers` (on FastAPI) / `js-aruco2` (in browser) first for instant sub-millisecond ID-tagged corner locking.
  2. Fallback / Solid Square Extraction: run `cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`, filter by area $0.0004 \cdot A_{\text{img}} \le A_{\text{contour}} \le 0.025 \cdot A_{\text{img}}$, approximate polygon (`cv2.approxPolyDP` with `0.04 * perimeter`), require `len == 4`, convex, **aspect ratio** $\in [0.70, 1.42]$, and **solidity** $\frac{A_{\text{contour}}}{A_{\text{hull}}} > 0.85$.
  3. **Interior & Quiet-Zone Verification:** Warp candidate quad to a `32 x 32` patch with an `8 px` border; require mean interior intensity $< 80$ and quiet-zone border intensity $> 170$ ($\Delta \mu \ge 70$).
- **Viewfinder Quadrant Assignment & 3-Corner Fallback:**
  - Group detected markers into Top-Left (`TL`), Top-Right (`TR`), Bottom-Right (`BR`), and Bottom-Left (`BL`) quadrants.
  - **Standard 4-Corner Lock:** All 4 outer corners present.
  - **3-Corner Staple/Clip Fallback:** If exactly 3 outer corners are found consistently (e.g., 1 corner was stapled or cut off), locate the nearest valid **internal sub-block registration squares** from `SheetLayoutDefinition` and solve an affine/homography transform using the 3 outer corners + at least 2 internal fiducials via `cv2.RANSAC`.

### Stage 4: Stability & Focus Gate (Auto-Shutter)
Prevent blurry motion-smear captures in the browser viewfinder while keeping scanning effortless:
1. **Temporal Stability:** Track the 4 detected corner centroids across consecutive preview frames in the Web Worker. Require all 4 corners to remain locked for $N = 4$ consecutive frames with maximum Euclidean corner displacement:
   $$\max_{k \in \{\text{TL,TR,BR,BL}\}} \| P_k^{(t)} - P_k^{(t-1)} \|_2 < 3.5\text{ px (at 720p)}$$
2. **Focus Sharpness Gate:** Compute Laplacian variance inside the bounding quad:
   $$\text{FocusScore} = \text{Var}(\nabla^2 I_{\text{ROI}})$$
   Require $\text{FocusScore} > \tau_{\text{focus}}$ (typically $\tau_{\text{focus}} \ge 120.0$ at 720p).
3. **Orientation & Aspect Sanity Check:** Verify the quadrilateral diagonals intersect internally and the projected aspect ratio matches the target template's `aspect_ratio` within $\pm 15\%$ (guards against extreme $> 35^\circ$ tilt).
4. **Trigger:** Capture frame automatically, play an audio chime/vibration (`navigator.vibrate(40)`), and dispatch to FastAPI (or local offline WASM grader).

### Stage 5: Global + Piece-Wise Sub-Block Homography
A single global perspective transform accurately flattens flat paper, but bowed or creased sheets introduce `2–4 mm` local coordinate drift in the center of the page. We solve this with a **Two-Tier Homography** (inspired by `OMRChecker` block alignment):

1. **Tier 1 — Global Page Rectification:**
   - Compute $H_{\text{global}} = \text{cv2.findHomography}(P_{\text{camera}}, P_{\text{canonical}})$ mapping the 4 outer fiducial centers to a fixed canonical canvas (e.g., $1600 \times 2200\text{ px}$ for Letter/A4 1-up, or scaled proportionally to template `canonical_raster_px`).
   - Warp the full-resolution grayscale image via `cv2.warpPerspective(..., cv2.INTER_LINEAR)` to produce `rectified_page`.
2. **Tier 2 — Piece-Wise Sub-Block Refinement:**
   - Each functional region in `SheetLayoutDefinition` (`student_id_grid`, `key_version_grid`, and each `question_block` of 10–15 questions) is bracketed by **4 local mini-fiducial squares** (e.g., `3.5 mm x 3.5 mm` black squares).
   - For each block $B_m$, search a small `±35 px` window around the globally predicted mini-fiducial centers in `rectified_page` to find their exact sub-pixel centroids $Q_m^{\text{obs}}$.
   - If all 4 local mini-fiducials are found with residuals $< 15\text{ px}$, compute a local affine or perspective refinement $H_{B_m}$ mapping canonical block coordinates to observed pixels.
   - If $< 4$ local fiducials are obstructed by stray pen marks, fall back gracefully to $H_{\text{global}}$ for that block only.

### Stage 6: Bubble ROI Sampling & Contrast-Normalized Fill Scoring
Because printer toner darkness, paper whiteness, and lighting vary, **never use raw pixel intensity thresholds**. Always measure bubble darkness relative to its immediate white-paper annulus.

For each bubble $(q, c)$ with refined center $(x_c, y_c)$ and canonical radius $r$ (typically $r \approx 14\text{–}18\text{ px}$ in $1600 \times 2200$ space):

1. **Inner Fill Disc ($R_{\text{inner}}$):** Pixels with Euclidean distance $0 \le d \le 0.72\,r$ from $(x_c, y_c)$. (The `0.72` factor intentionally excludes the printed bubble outline circle itself, preventing empty circle borders from adding darkness!).
2. **Local Background Annulus ($R_{\text{bg}}$):** Pixels in the ring $1.18\,r \le d \le 1.48\,r$ around $(x_c, y_c)$, trimmed to the **brightest 70% of pixels** (so adjacent filled bubbles or stray edge touches don't contaminate the paper-white estimate).
3. **Contrast-Normalized Fill Ratio:**
   $$S(q, c) = \frac{\mu_{\text{trim}}(R_{\text{bg}}) - \mu(R_{\text{inner}})}{\max(\mu_{\text{trim}}(R_{\text{bg}}),\, 1.0)}$$
   - Blank paper yields $S \approx 0.00\text{–}0.06$.
   - Faint pencil or partially filled bubble yields $S \approx 0.25\text{–}0.45$.
   - Solid pencil/pen fill yields $S \approx 0.55\text{–}0.88$.
4. **Erasure & Cross-Out Suppression:**
   - **Erasure Detection:** Compute the **dark pixel coverage fraction** $F_{\text{dark}}(q, c) = \frac{|\{p \in R_{\text{inner}} : I(p) < 0.78 \cdot \mu_{\text{trim}}(R_{\text{bg}})\}|}{|R_{\text{inner}}|}$ and the 90th-percentile darkness depth. A clean erasure leaves uniform light gray smudges ($S \approx 0.14\text{–}0.20$, low peak darkness), whereas even a lightly shaded real answer shows high-density strokes ($F_{\text{dark}} > 0.35$).
   - **Cross-Out Suppression (Optional Heuristic):** If a student scribbles/crosses out a mistakenly inked bubble with a bold `X` or slash extending outside the circle, the outer ring $R_{\text{bg}}$ exhibits sharp dark stroke intersections ($> 25\%$ dark pixels in the outer annulus $1.05r \le d \le 1.35r$ along diagonal rays). Flag such bubbles in `fill_scores_json` as `cross_out_suspected = true` and surface `needs_review = true` if no cleaner bubble exists in the row.

### Stage 7: Row Decision Logic (Relative + Absolute Thresholding)
Let a question row $q$ have $K$ choices with normalized fill scores $\{S(q, 1), S(q, 2), \dots, S(q, K)\}$. Sort them descending:
$$S_{(1)} \ge S_{(2)} \ge \dots \ge S_{(K)}$$

Let calibrated defaults (tunable per sensitivity profile: `Strict`, `Balanced`, `Lenient`) be:
- $\tau_{\text{blank}} = 0.22$ (minimum score to be considered marked)
- $\tau_{\text{margin}} = 0.12$ (minimum gap over second-highest mark to suppress erasures)
- $\tau_{\text{multi}} = 0.34$ (threshold above which multiple strong marks are treated as intentional multi-marks)
- $\delta_{\text{ambig}} = 0.05$ (ambiguity band triggering human review flag)

**Decision Tree per Row:**
1. **Blank:** If $S_{(1)} < \tau_{\text{blank}}$:
   - Decision: `[]` (`BLANK`).
   - If $S_{(1)} \ge \tau_{\text{blank}} - \delta_{\text{ambig}}$, set `needs_review = true` (possible very faint mark).
2. **Single-Choice Question (`SINGLE` / `RUBRIC`):**
   - If $S_{(1)} \ge \tau_{\text{blank}}$ and $(S_{(1)} - S_{(2)} \ge \tau_{\text{margin}} \text{ or } S_{(2)} < \tau_{\text{blank}})$:
     - Decision: `[choice(1)]`.
     - If $S_{(1)} < \tau_{\text{blank}} + \delta_{\text{ambig}}$ or $S_{(2)} \ge \tau_{\text{blank}} - 0.03$, set `needs_review = true` (e.g., incomplete erasure on $c_{(2)}$).
   - Else (two or more marks are both $\ge \tau_{\text{blank}}$ and close in darkness):
     - Decision: `[choice(i) for all i where S(q, i) >= max(tau_blank, S_(1) - 0.10)]`, marked `MULTI_MARK`, and set `needs_review = true`.
3. **Multi-Select / Combination / Matching Question (`MULTI`):**
   - Select all choices $c$ where $S(q, c) \ge \tau_{\text{multi}}$ OR ($S(q, c) \ge \tau_{\text{blank}}$ and $S(q, c) \ge 0.65 \cdot S_{(1)}$).
   - Flag `needs_review = true` if any choice sits inside $[\tau_{\text{blank}} - \delta_{\text{ambig}},\, \tau_{\text{multi}}]$.
4. **Student OMR ID & Key Version Grids:**
   - Apply **Single-Choice** column-by-column (Student ID) or row-by-row (Key Version). If any digit column in the Student ID grid is `BLANK` or `MULTI_MARK`, mark `student_match_confidence = LOW` and optionally trigger Stage 9 OCR on the handwritten `student_name` header box.

### Stage 8: Annotated Overlay & Cropped Evidence Generation
- Render an annotated RGB preview onto `rectified_page` (or return JSON bubble coordinates so the PWA renders crisp vector SVG rings directly over the rectified image):
  - **Green solid ring (`#16A34A`):** Student marked choice matches key (correct).
  - **Red solid ring (`#DC2626`):** Student marked choice does not match key (incorrect / multi-mark).
  - **Amber dashed ring (`#D97706`):** Correct choice missed by student.
  - **Blue highlight box:** Detected Student ID & Key Version.
- Encode `rectified_page` as **WebP (quality 72, max width 1200 px)** yielding ~**120–180 KB** per scan—allowing 60,000+ scans inside Cloudflare R2's 10 GB free tier.

### Stage 9: Hybrid Free-Tier OCR Routing (Handwritten Boxes & Fallback IDs)
Invoked asynchronously or inline *only* when the template defines `ocr_score_boxes` (teacher-written partial scores) or when `student_id_grid` is unreadable and `header_fields.student_name` needs transcription:
1. **Crop Strictly to Box ROI:** Slice `rectified_page` to the exact normalized `(u, v, w, h)` bounding box + `6 px` padding.
2. **Primary Free API — Google Gemini 2.5 Flash (`gemini-2.5-flash` via Google AI Studio Free Tier):**
   - Prompt with strict JSON structured output (`{"value": "14", "confidence": 0.96}` or `{"student_name": "Jane Doe"}`).
   - Free quota: up to `15 RPM` / `1,500 req/day`. Batch multiple cropped score boxes from one sheet into a single stitched strip image to use **1 API call per sheet** instead of 1 per question.
3. **Secondary Free API — Groq Cloud Vision (`llama-3.2-vision` / current Groq free vision model):**
   - Automatic failover if Gemini returns `HTTP 429` or `503`.
4. **Local Self-Hosted Fallback — `PaddleOCR` (inside Coolify FastAPI container):**
   - Zero-network, zero-quota fallback when external free limits are exhausted or in air-gapped deployments. Flag predictions with `confidence < 0.85` as `needs_review = true`.

---

## Section 4: Canonical Answer Sheet Layout & Custom Wizard Schema

Every standard sheet (20, 50, 100 questions) and every sheet created in the Custom Answer Sheet Wizard compiles down to a single immutable `SheetLayoutDefinition` JSON artifact. **The PDF renderer and the OMR scanner both read this exact JSON.**

All coordinates $(u, v)$ are **normalized to $[0.0, 1.0]$** relative to the outer fiducial span (`tl -> br`) or full page bounds, ensuring seamless scale invariance regardless of Letter vs. A4 paper or printer scaling.

### 4.1 `SheetLayoutDefinition` JSON Schema & Concrete Example

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "schema_version": "1.0.0",
  "template_id": "0193f1a2-7b80-7000-8000-000000000050",
  "name": "Standard 50-Question Form (v1)",
  "paper_size": "LETTER",
  "page_dimensions_pt": { "width": 612.0, "height": 792.0 },
  "multi_up": 1,
  "canonical_raster_px": { "width": 1600, "height": 2070 },
  "fiducials": {
    "type": "ARUCO_4X4_50",
    "outer_corners": {
      "tl": { "id": 0, "u": 0.055, "v": 0.045, "size_u": 0.032 },
      "tr": { "id": 1, "u": 0.945, "v": 0.045, "size_u": 0.032 },
      "br": { "id": 2, "u": 0.945, "v": 0.955, "size_u": 0.032 },
      "bl": { "id": 3, "u": 0.055, "v": 0.955, "size_u": 0.032 }
    }
  },
  "header_fields": [
    { "key": "student_name", "label": "Name", "u": 0.11, "v": 0.075, "w": 0.45, "h": 0.035 },
    { "key": "class_name",   "label": "Class", "u": 0.58, "v": 0.075, "w": 0.30, "h": 0.035 }
  ],
  "student_id_grid": {
    "enabled": true,
    "digits": 6,
    "orientation": "VERTICAL_COLUMNS",
    "values": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
    "bubble_radius_u": 0.0115,
    "block_fiducials": [
      { "u": 0.105, "v": 0.130 }, { "u": 0.365, "v": 0.130 },
      { "u": 0.365, "v": 0.355 }, { "u": 0.105, "v": 0.355 }
    ],
    "origin_u": 0.135,
    "origin_v": 0.155,
    "col_step_u": 0.036,
    "row_step_v": 0.020
  },
  "key_version_grid": {
    "enabled": true,
    "labels": ["A", "B", "C", "D", "E"],
    "orientation": "HORIZONTAL_ROW",
    "bubble_radius_u": 0.0115,
    "block_fiducials": [
      { "u": 0.420, "v": 0.130 }, { "u": 0.650, "v": 0.130 },
      { "u": 0.650, "v": 0.195 }, { "u": 0.420, "v": 0.195 }
    ],
    "origin_u": 0.445,
    "origin_v": 0.162,
    "col_step_u": 0.042
  },
  "question_blocks": [
    {
      "block_id": "qb_1_10",
      "block_type": "MULTIPLE_CHOICE",
      "question_start": 1,
      "question_end": 10,
      "choices": ["A", "B", "C", "D", "E"],
      "allow_multi_select": false,
      "bubble_radius_u": 0.0115,
      "block_fiducials": [
        { "u": 0.105, "v": 0.390 }, { "u": 0.365, "v": 0.390 },
        { "u": 0.365, "v": 0.630 }, { "u": 0.105, "v": 0.630 }
      ],
      "origin_u": 0.155,
      "origin_v": 0.415,
      "col_step_u": 0.038,
      "row_step_v": 0.021
    }
  ],
  "gridded_response_blocks": [
    {
      "block_id": "grid_51",
      "question_number": 51,
      "columns": [
        { "type": "SIGN", "values": ["-"] },
        { "type": "DIGIT", "values": [".", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"] },
        { "type": "DIGIT", "values": [".", "/", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"] },
        { "type": "DIGIT", "values": [".", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"] },
        { "type": "DIGIT", "values": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"] }
      ],
      "bubble_radius_u": 0.0105,
      "block_fiducials": [
        { "u": 0.690, "v": 0.130 }, { "u": 0.900, "v": 0.130 },
        { "u": 0.900, "v": 0.355 }, { "u": 0.690, "v": 0.355 }
      ],
      "origin_u": 0.715,
      "origin_v": 0.155,
      "col_step_u": 0.035,
      "row_step_v": 0.017
    }
  ],
  "ocr_score_boxes": [
    {
      "box_id": "rubric_ocr_52",
      "question_number": 52,
      "max_digits": 2,
      "u": 0.695,
      "v": 0.390,
      "w": 0.120,
      "h": 0.055
    }
  ]
}
```

### 4.2 Custom Answer Sheet Wizard Rules & Constraints

1. **Interactive Canvas Designer (Web Portal):**
   - Users choose Paper Size (`US Letter` or `A4`), Layout (`1-up`, `2-up`, `4-up`), Student ID Length (`0` to `10` digits), Key Version Count (`0` or `2–5`), and drag/add Question Sections.
   - **Section Types:**
     - *Standard MCQ:* `2` to `10` choices (`T/F`, `A–D`, `A–E`, `0–9`, `A–J`).
     - *Combination / Matching:* Multi-mark enabled rows (`A–E`, `A–H`).
     - *Gridded Numeric:* `3` to `6` columns supporting `-`, `.`, `/`, `0–9`.
     - *Rubric Row / OCR Score Box:* Pre-labeled point scales (`0, 1, 2, 3, 4, 5`) or rectangular teacher-handwritten digit boxes.
2. **Physical Density & OMR Safety Guards:**
   - Minimum bubble diameter: **`3.4 mm`** (`~9.6 pt`), minimum center-to-center spacing: **`5.2 mm`** (`~14.7 pt`), minimum inter-block gutter: **`6.0 mm`** to prevent bleed between adjacent marks or mini-fiducials.
   - Automatic chunking: Any section $> 15$ consecutive rows is automatically split into sub-blocks of `10` or `15` rows, each wrapped in its own 4 mini-fiducials so piece-wise homography remains accurate.
3. **Immutable Versioning:** Once a Custom Sheet Template is **Published**, its geometry is locked (`is_published = true`). Editing a published template creates a new version (`template_id` + `version`), ensuring previously printed paper stacks remain 100% scannable forever.

---

## Section 5: Data Model & Database Schema

Both **Coolify PostgreSQL 16** and **PWA Offline `IndexedDB` (`Dexie.js`)** share identical UUIDv7 primary keys, soft-delete timestamps (`deleted_at`), and monotonic revision metadata (`updated_at`) to guarantee deterministic offline sync.

### 5.1 Cloud PostgreSQL DDL (with Better-Auth Integration)

> **Better-Auth Tables:** `Better-Auth` manages its own `session`, `account` (storing Google OAuth / Google Classroom tokens), and `verification` tables in the same Coolify PostgreSQL 16 database, linking via `user_id -> users.id`.

```sql
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- 1. Organizations & Users
CREATE TABLE organizations (
    id              UUID PRIMARY KEY,
    name            TEXT NOT NULL,
    seat_limit      INTEGER NOT NULL DEFAULT 1,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE users (
    id              UUID PRIMARY KEY,
    org_id          UUID REFERENCES organizations(id),
    email           TEXT UNIQUE NOT NULL,
    email_verified  BOOLEAN NOT NULL DEFAULT FALSE,
    password_hash   TEXT,
    full_name       TEXT NOT NULL,
    image_url       TEXT,
    plan_tier       TEXT NOT NULL DEFAULT 'SELF_HOSTED' CHECK (plan_tier IN ('FREE', 'PRO', 'SCHOOL', 'SELF_HOSTED')),
    monthly_scan_count INTEGER NOT NULL DEFAULT 0,
    scan_quota_reset_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Answer Sheet Templates (Standard + Custom Wizard)
CREATE TABLE sheet_templates (
    id              UUID PRIMARY KEY,
    owner_user_id   UUID REFERENCES users(id), -- NULL for system standard 20/50/100 sheets
    name            TEXT NOT NULL,
    is_system       BOOLEAN NOT NULL DEFAULT FALSE,
    is_published    BOOLEAN NOT NULL DEFAULT FALSE,
    question_count  INTEGER NOT NULL,
    layout_json     JSONB NOT NULL, -- SheetLayoutDefinition (Section 4.1)
    pdf_object_key  TEXT,           -- Blank printable PDF in S3/R2
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ
);

-- 3. Classes & Students (M:N)
CREATE TABLE classes (
    id              UUID PRIMARY KEY,
    owner_user_id   UUID NOT NULL REFERENCES users(id),
    name            TEXT NOT NULL,
    academic_term   TEXT,
    lms_provider    TEXT CHECK (lms_provider IN ('GOOGLE_CLASSROOM', 'CANVAS', 'LTI', NULL)),
    lms_course_id   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ
);

CREATE TABLE students (
    id              UUID PRIMARY KEY,
    owner_user_id   UUID NOT NULL REFERENCES users(id),
    first_name      TEXT NOT NULL,
    last_name       TEXT NOT NULL,
    external_sis_id TEXT,
    omr_student_id  TEXT NOT NULL, -- 3-10 digit numeric string bubbled on sheets
    email           TEXT,
    portal_pin_hash TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ,
    UNIQUE (owner_user_id, omr_student_id)
);

CREATE TABLE class_enrollments (
    class_id        UUID NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    student_id      UUID NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    enrolled_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ,
    PRIMARY KEY (class_id, student_id)
);

-- 4. Quizzes & Multi-Version Answer Keys
CREATE TABLE quizzes (
    id              UUID PRIMARY KEY,
    owner_user_id   UUID NOT NULL REFERENCES users(id),
    sheet_template_id UUID NOT NULL REFERENCES sheet_templates(id),
    title           TEXT NOT NULL,
    quiz_date       DATE NOT NULL DEFAULT CURRENT_DATE,
    use_multi_version BOOLEAN NOT NULL DEFAULT FALSE,
    portal_enabled  BOOLEAN NOT NULL DEFAULT FALSE,
    portal_access_code TEXT,
    assigned_class_ids UUID[] NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ
);

CREATE TABLE answer_keys (
    id              UUID PRIMARY KEY,
    quiz_id         UUID NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    version_code    TEXT NOT NULL DEFAULT 'A', -- 'A', 'B', 'C', 'D', 'E'
    is_primary      BOOLEAN NOT NULL DEFAULT FALSE,
    -- Maps scrambled version question_number -> primary key canonical_question_number
    -- Example: {"1": 14, "2": 3, ...}; NULL if version uses independent questions
    question_mapping_json JSONB,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ,
    UNIQUE (quiz_id, version_code)
);

CREATE TABLE answer_key_items (
    id              UUID PRIMARY KEY,
    answer_key_id   UUID NOT NULL REFERENCES answer_keys(id) ON DELETE CASCADE,
    question_number INTEGER NOT NULL,
    grading_mode    TEXT NOT NULL DEFAULT 'EXACT'
                    CHECK (grading_mode IN ('EXACT', 'ANY_OF', 'PARTIAL_SET', 'RUBRIC', 'NUMERIC_GRID', 'OCR_SCORE')),
    primary_choices TEXT[] NOT NULL DEFAULT '{}', -- e.g. ['B'] or ['A','C'] or ['3.14']
    primary_points  NUMERIC(6,2) NOT NULL DEFAULT 1.00,
    penalty_points  NUMERIC(6,2) NOT NULL DEFAULT 0.00, -- Negative marking deduction on wrong answer
    -- Example: [{"choices": ["D"], "points": 0.5}, {"choices": ["C"], "points": 1.0}]
    alternate_answers_json JSONB NOT NULL DEFAULT '[]',
    tags            TEXT[] NOT NULL DEFAULT '{}',
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (answer_key_id, question_number)
);
CREATE INDEX idx_key_items_tags ON answer_key_items USING GIN (tags);

-- 5. Graded Scans & Per-Item Responses
CREATE TABLE scans (
    id              UUID PRIMARY KEY,
    quiz_id         UUID NOT NULL REFERENCES quizzes(id) ON DELETE CASCADE,
    student_id      UUID REFERENCES students(id) ON DELETE SET NULL,
    source          TEXT NOT NULL DEFAULT 'MOBILE_OMR' CHECK (source IN ('MOBILE_OMR', 'WEB_PORTAL', 'MANUAL')),
    detected_omr_id TEXT,
    detected_version TEXT DEFAULT 'A',
    raw_score       NUMERIC(8,2) NOT NULL DEFAULT 0.00,
    max_score       NUMERIC(8,2) NOT NULL DEFAULT 0.00,
    percentage      NUMERIC(6,2) NOT NULL DEFAULT 0.00,
    image_object_key TEXT, -- S3/R2 WebP rectified image path
    confidence_score NUMERIC(4,3) NOT NULL DEFAULT 1.000,
    needs_review    BOOLEAN NOT NULL DEFAULT FALSE,
    scanned_by_device_id TEXT,
    scanned_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ
);
CREATE INDEX idx_scans_quiz_student ON scans (quiz_id, student_id) WHERE deleted_at IS NULL;

CREATE TABLE scan_responses (
    id              UUID PRIMARY KEY,
    scan_id         UUID NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    question_number INTEGER NOT NULL,          -- Number on the physical sheet version
    canonical_question_number INTEGER NOT NULL,-- Mapped Primary Key question number for analytics
    detected_choices TEXT[] NOT NULL DEFAULT '{}',
    fill_scores_json JSONB NOT NULL DEFAULT '{}', -- {"A": 0.04, "B": 0.78, "C": 0.02, "D": 0.03}
    manual_override_choices TEXT[],            -- Non-null if teacher edited in Paper Review
    points_awarded  NUMERIC(6,2) NOT NULL DEFAULT 0.00,
    is_correct      BOOLEAN NOT NULL DEFAULT FALSE,
    needs_review    BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (scan_id, question_number)
);
```

### 5.2 PWA Offline Storage (`IndexedDB` via `Dexie.js`)

Mirror the PostgreSQL schema in client-side `IndexedDB` stores (`sheet_templates`, `classes`, `students`, `quizzes`, `answer_keys`, `answer_key_items`, `scans`, `scan_responses`) using ISO-8601 UTC strings and native JS objects, plus two local-only synchronization object stores:
- **`sync_metadata` store:** `{ table_name: string (PK), last_pulled_at: string }`
- **`sync_outbox` store:** `{ id: string (PK), entity_type: string, entity_id: string, operation: 'UPSERT' | 'DELETE', payload: object, image_blob?: Blob, image_uploaded: boolean, retry_count: number, created_at: string }`

---

## Section 6: Grading Engine & Psychometric Formulas

### 6.1 Grading Rules & Evaluation Algorithm

Both the PWA client (TypeScript + `OpenCV.js` offline fallback) and the FastAPI backend (Python) execute the exact same deterministic scoring logic so instant offline scores and server-side totals always match:

1. **Key Resolution:**
   - Read `detected_version` (default `'A'` if `key_version_grid` disabled or unmarked).
   - Fetch the matching `answer_keys` row for `(quiz_id, detected_version)`.
   - If `question_mapping_json` is present for question $q_{\text{sheet}}$, map $q_{\text{canonical}} = \text{mapping}[q_{\text{sheet}}]$ and evaluate against the Primary Key's `answer_key_items` for $q_{\text{canonical}}$; otherwise evaluate against the version's own `answer_key_items`.
2. **Effective Student Response:**
   - `effective = manual_override_choices ?? detected_choices`.
3. **Evaluation by `grading_mode`:**
   - **`EXACT` (Standard MCQ & Exact Multi-Letter Combination):**
     - Sort and compare sets: if `Set(effective) == Set(primary_choices)`, award `primary_points`, `is_correct = true`.
     - Else check `alternate_answers_json` in order; if any `Set(effective) == Set(alt.choices)`, award `alt.points` (`is_correct = alt.points >= primary_points`, or partial flag if `0 < alt.points < primary_points`).
     - Else if `effective` is non-empty, apply `-abs(penalty_points)` (negative marking); if `effective` is empty (`BLANK`), award `0.00`.
   - **`ANY_OF` (Any One of Accepted Choices):**
     - If `effective` has length `1` and `effective[0] in primary_choices`, award `primary_points`.
   - **`PARTIAL_SET` (Multi-Bubble Proportional Partial Credit):**
     - Let $C = \text{Set}(\text{primary\_choices})$ and $E = \text{Set}(\text{effective})$.
     - Award proportional credit penalized for over-selection:
       $$\text{points} = \max\left(0,\; \text{primary\_points} \times \frac{|E \cap C| - |E \setminus C|}{|C|}\right)$$
   - **`RUBRIC` (Teacher-Graded Scale):**
     - Teacher marks a letter (`A`–`E`) representing rubric points defined in `primary_choices` + `alternate_answers_json` (e.g., `A -> 0`, `B -> 2`, `C -> 4`, `D -> 5`). Max score of the question equals $\max(\text{primary\_points}, \max_{\text{alt}} \text{alt.points})$.
   - **`NUMERIC_GRID` (Gridded Math Response):**
     - Concatenate column selections (stripping blank columns) into string $s$ (e.g., `"-3/4"` or `".75"`).
     - Parse fraction (`a/b`) or decimal float. Compare numerically against `primary_choices[0]` with tolerance $\epsilon = 10^{-4}$ (if numeric equivalence enabled) or exact canonical string match.
   - **`OCR_SCORE` (Teacher Handwritten Box):**
     - Award the parsed integer/decimal value clamped to `[0, primary_points]`.

**Test-Level Score Calculation:**
$$\text{raw\_score} = \sum_{q=1}^{K} \text{points\_awarded}_q, \qquad \text{max\_score} = \sum_{q=1}^{K} \text{max\_points}_q, \qquad \text{percentage} = \frac{\text{raw\_score}}{\max(\text{max\_score},\, 1)} \times 100$$

---

### 6.2 Psychometric & Item Analysis Formulas

All item-analysis calculations operate on **`canonical_question_number`** so students taking scrambled Versions A, B, and C pool cleanly into one statistically valid cohort of size $N$.

#### 1. Summary Cohort Statistics
For student percentage (or raw) scores $\{X_1, X_2, \dots, X_N\}$:
- **Mean ($\bar{X}$):** $\bar{X} = \frac{1}{N} \sum_{j=1}^N X_j$
- **Sample Standard Deviation ($s_X$):** $s_X = \sqrt{\frac{1}{N - 1} \sum_{j=1}^N (X_j - \bar{X})^2}$
- **Median, Min, Max, Quartiles ($Q_1, Q_3$):** Computed over sorted scores.

#### 2. Facility Index (Item Difficulty, $p_i$)
Proportion of students answering canonical item $i$ with full credit (or mean item score divided by max item points for partial credit items):
$$p_i = \frac{1}{N} \sum_{j=1}^{N} \frac{\text{points\_awarded}_{j, i}}{\text{max\_points}_i} \in [0.0, 1.0]$$

#### 3. Upper-Lower 27% Discriminant Index ($D_i$)
Used when $N \ge 10$ to measure whether high-scoring students perform better on item $i$ than low-scoring students:
1. Sort all $N$ students descending by total test score $X_j$.
2. Let $n_g = \max(1, \lfloor 0.27 \cdot N \rfloor)$.
3. Let $U$ be the top $n_g$ students and $L$ be the bottom $n_g$ students.
4. Compute average fractional score on item $i$ in $U$ and $L$:
   $$D_i = \bar{p}_{i, U} - \bar{p}_{i, L} \in [-1.0, +1.0]$$

#### 4. Point-Biserial Correlation ($r_{\text{pbis}, i}$)
Exact Pearson correlation between binary (or continuous) item score $Y_{j,i} \in \{0, 1\}$ and total test score $X_j$ (for strict **Corrected Item-Total Correlation**, correlate against $X_j - \text{points}_{j,i}$ to avoid self-inflation on short quizzes):
$$r_{\text{pbis}, i} = \frac{\bar{X}_{1, i} - \bar{X}_{0, i}}{s_X} \sqrt{\frac{n_{1, i} \, n_{0, i}}{N(N - 1)}}$$
where $\bar{X}_{1, i}$ and $\bar{X}_{0, i}$ are mean total scores of the $n_{1, i}$ students who got item $i$ right and $n_{0, i}$ students who got it wrong.

#### 5. Test Reliability (KR-20 & Cronbach's Alpha)
- **Kuder-Richardson Formula 20 (KR-20)** for dichotomous items ($K \ge 2$, $\sigma_X^2 > 0$):
  $$\text{KR-20} = \frac{K}{K - 1} \left(1 - \frac{\sum_{i=1}^{K} p_i (1 - p_i)}{\sigma_X^2}\right)$$
- **Cronbach's Alpha ($\alpha$)** (generalizes KR-20 for partial-credit / rubric items with per-item variance $\sigma_i^2$):
  $$\alpha = \frac{K}{K - 1} \left(1 - \frac{\sum_{i=1}^{K} \sigma_i^2}{\sigma_X^2}\right)$$
  *(Target benchmark for classroom summative exams: $\alpha \ge 0.70$; standardized exams: $\alpha \ge 0.85$.)*

#### 6. Distractor Analysis & Automated Pedagogical Flags
For each canonical item $i$, tabulate count and percentage of responses per choice (`A`, `B`, `C`, `D`, `E`, `BLANK`, `MULTI_MARK`) stratified across **All Students**, **Top 27%**, and **Bottom 27%**.

Emit automated diagnostic badges in the UI:
- **`CHECK_KEY` (Critical Red):** $D_i < 0.00$ or $r_{\text{pbis}, i} < -0.05$ — Bottom students outperformed top students; likely an error in the answer key or a misleading stem.
- **`NON_FUNCTIONAL_DISTRACTOR` (Info):** A distractor option was chosen by $< 5\%$ of students (ineffective multiple-choice option).
- **`TOO_HARD` / `TOO_EASY` (Warning):** $p_i < 0.20$ or $p_i > 0.95$.
- **`LOW_DISCRIMINATION` (Warning):** $0.00 \le D_i < 0.15$ (when $0.20 \le p_i \le 0.85$).

---

## Section 7: API Endpoints, Offline PWA Sync & Implementation Roadmap

### 7.1 Core REST & Scanning API Endpoints

Base path: `/api/v1` (Better-Auth HTTP-only session cookie or Bearer JWT via TLS 1.3 provisioned by Coolify).

| Category | Method & Path | Purpose & Contract Details |
|---|---|---|
| **Auth (Better-Auth)** | `POST /api/auth/*` (handled by Next.js) | Email/password + Google OAuth (with optional Google Classroom scopes), stored in Coolify PostgreSQL 16. FastAPI verifies signed session JWTs. |
| **Live OMR Scan** | `POST /api/v1/scan` | Accepts multipart JPEG/WebP frame (pre-cropped by browser `OpenCV.js`), `quiz_id`, optional `scan_id` (UUIDv7), and `sensitivity`. Executes FastAPI `opencv-python-headless` Stages 2–8 (< 80 ms) + optional Stage 9 Hybrid Free OCR (`Gemini 2.5 Flash` / `Groq` / `PaddleOCR`) on cropped boxes. Returns graded `ScanResult` JSON, bubble fill scores, and WebP upload status. |
| **Delta Sync** | `POST /api/v1/sync/pull` | Request: `{ "since": "2026-12-14T00:00:00Z", "tables": [...] }`. Returns all rows across templates, classes, students, quizzes, keys, and scans where `updated_at > since` (including soft-deleted IDs via `deleted_at`). |
| **Delta Sync** | `POST /api/v1/sync/push` | Accepts batched mutations from PWA `Dexie.js` `sync_outbox` with client-generated UUIDv7s. Uses **Idempotent Upsert** (`ON CONFLICT (id) DO UPDATE WHERE EXCLUDED.updated_at >= target.updated_at` — Last-Write-Wins). Returns pre-signed Cloudflare R2 PUT URLs (or local Coolify volume upload endpoint) for pending WebP images. |
| **Sheets** | `POST /api/v1/sheets/render-pdf` | Input: `template_id`, optional `class_id` (to generate pre-filled Student Name + OMR ID bubbles), `paper_size` (`LETTER` \| `A4`). Returns binary PDF or download URL + `SheetLayoutDefinition` JSON. |
| **Rosters** | `POST /api/v1/rosters/import-csv` | Multipart CSV upload with column mapping (`first_name`, `last_name`, `external_sis_id`, `omr_student_id`); performs dry-run preview followed by transactional upsert. |
| **Analytics** | `GET /api/v1/quizzes/{quiz_id}/analytics` | Computes and caches (invalidated on new scan/override) summary stats, score histogram, KR-20/$\alpha$, item analysis, distractor matrix, and tag mastery rollup via `NumPy`/`SciPy`. |
| **Exports** | `GET /api/v1/quizzes/{quiz_id}/export` | Query param `format`: `csv_grades`, `xlsx_full`, `pdf_class_summary`, `pdf_student_strips_4up`, `pdf_student_pages`, `csv_canvas`, `csv_google_classroom`. |
| **LMS Sync** | `POST /api/v1/quizzes/{quiz_id}/lms-push` | Pushes grades directly via Google Classroom CourseWork API, Canvas Submissions API, or LTI 1.3 Assignment & Grade Services (AGS). |
| **Student Portal** | `POST /api/v1/portal/sessions`, `POST /api/v1/portal/submissions` | Students authenticate with `portal_access_code` + `omr_student_id` (and optional PIN) to submit digital answers or view returned graded scan overlays. |

---

### 7.2 Offline PWA Synchronization & Conflict Resolution Protocol

1. **Zero-Network Classroom Guarantee:** With `Serwist` Service Workers pre-caching the scanner route, `OpenCV.js` WASM binary, and `Dexie.js` holding active quizzes/keys/rosters in `IndexedDB`, teachers can scan offline in dead-zone classrooms using browser-side WASM grading and queue high-res scan blobs in `sync_outbox`.
2. **Idempotent Scan Creation:** Every scan receives a client-generated **UUIDv7** (`scans.id`) at shutter trigger time. Retrying a dropped `POST /api/v1/scan` or `/sync/push` request never duplicates a scan record.
3. **Two-Phase Image Sync:**
   - Phase A: When online, `POST /api/v1/scan` processes and stores the scan synchronously in ~80–150 ms; when offline, `Dexie.js` saves the compressed WebP `Blob` locally and grades via `OpenCV.js`.
   - Phase B: On `window` `online` event (or Service Worker `sync` trigger), flush `sync_outbox` metadata first, then stream pending WebP blobs to **Cloudflare R2** (via pre-signed PUT URL) or the Coolify Persistent Volume endpoint (`/api/v1/scans/{id}/image`).
4. **Conflict Resolution Policy:**
   - **Row-Level Last-Write-Wins (LWW)** based on UTC `updated_at` timestamps.
   - **Override Protection:** If a teacher manually overrides a bubble in `Paper Review` while offline, `manual_override_choices` takes precedence over auto-detected server choices and triggers deterministic score recalculation.

---

### 7.3 Phased Implementation Roadmap (MVP to V2)

#### Phase 1: Deterministic PDF Engine & OpenCV FastAPI OMR Core (Weeks 1–3)
- Build the Python/`ReportLab` vector PDF generator producing canonical `SheetLayoutDefinition` JSON and printable **20, 50, and 100-question** standard sheets with `4x4` ArUco (`DICT_4X4_50`) outer + internal mini-fiducials.
- Implement the `opencv-python-headless` pipeline (`Stages 2–8`) inside FastAPI with `POST /api/v1/scan` and a CLI accuracy test harness.
- **Verification Gate:** Benchmark against 200+ photographed test sheets covering 100% scale, 90% *"Fit-to-Page"* scale, 1 stapled/occluded corner, $25^\circ$ tilt, classroom desk shadows, erasures, and creased paper. Target **$\ge 99.8\%$ bubble accuracy** and **$< 100\text{ ms}$** server processing time.

#### Phase 2: Mobile-First Next.js PWA Scanner & Offline Queue (Weeks 4–6)
- Scaffold Next.js App Router + Tailwind + `Serwist` PWA + `Better-Auth` (connected to Coolify PostgreSQL 16).
- Build the mobile camera scanner page (`getUserMedia` + Web Worker running `OpenCV.js` WASM + `js-aruco2`) with auto-shutter focus/stability gate, glare alert, and instant SVG green/red bubble overlay.
- Implement `Dexie.js` (`IndexedDB`) offline storage, `Manual` + `Scan as Key` answer key setup, and the interactive `Paper Review` manual override drawer.

#### Phase 3: Coolify Deployment, Roster Packs, Item Analysis & Exports (Weeks 7–9)
- Deploy the `docker-compose.yml` stack (`web` + `api` + Coolify 1-Click PostgreSQL 16 + Cloudflare R2 / Volume) with Coolify auto-HTTPS.
- Build Roster CSV importer, Pre-Filled Student Answer Packet PDF generator, `NumPy`/`SciPy` Psychometric Analytics dashboard (Facility, 27% Discrimination, Point-Biserial, KR-20/$\alpha$, Distractor Matrix, Standards Tag Rollup), and CSV/XLSX/4-up PDF Strip exports.

#### Phase 4: Custom Sheet Wizard, Free Hybrid OCR & LMS Integration (Weeks 10–12)
- Build the interactive SVG/Canvas **Custom Answer Sheet Wizard** (MCQ 2–10 choices, Matching/Combination, Gridded Numeric, and Rubric/OCR boxes) outputting immutable `SheetLayoutDefinition` templates.
- Implement Stage 9 **Hybrid Free OCR Router** (`Gemini 2.5 Flash Free Tier` $\rightarrow$ `Groq Vision Free Tier` $\rightarrow$ local `PaddleOCR` fallback) for cropped handwritten score boxes and fallback student name reads.
- Implement Multi-Version Question Mapping (Versions A–E $\rightarrow$ Primary Key A), negative marking/partial credit, direct **Google Classroom / Canvas OAuth** grade push, and the **Student Online Portal**.

---

## Section 8: Coolify Deployment Blueprint

### 8.1 Production `docker-compose.yml` for Coolify

Deploy this as a **Docker Compose** resource inside Coolify alongside a **Coolify 1-Click PostgreSQL 16** database (or include `db` directly in the compose stack). A single **2 vCPU / 2–4 GB RAM VPS** easily handles concurrent classroom scanning.

```yaml
services:
  web:
    build:
      context: ./apps/web
      dockerfile: Dockerfile
    restart: unless-stopped
    ports:
      - "3000:3000"
    environment:
      NODE_ENV: production
      DATABASE_URL: ${DATABASE_URL}
      BETTER_AUTH_SECRET: ${BETTER_AUTH_SECRET}
      BETTER_AUTH_URL: ${APP_PUBLIC_URL}
      GOOGLE_CLIENT_ID: ${GOOGLE_CLIENT_ID}
      GOOGLE_CLIENT_SECRET: ${GOOGLE_CLIENT_SECRET}
      NEXT_PUBLIC_API_URL: ${API_PUBLIC_URL}
      INTERNAL_API_URL: http://api:8000
    depends_on:
      api:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "wget", "-qO-", "http://localhost:3000/api/health"]
      interval: 30s
      timeout: 5s
      retries: 3

  api:
    build:
      context: ./apps/api
      dockerfile: Dockerfile
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      PYTHONUNBUFFERED: "1"
      DATABASE_URL: ${DATABASE_URL}
      JWT_SHARED_SECRET: ${BETTER_AUTH_SECRET}
      STORAGE_BACKEND: ${STORAGE_BACKEND:-r2} # 'r2' or 'local'
      LOCAL_STORAGE_PATH: /data/scans
      R2_ENDPOINT: ${R2_ENDPOINT:-}
      R2_BUCKET: ${R2_BUCKET:-}
      R2_ACCESS_KEY_ID: ${R2_ACCESS_KEY_ID:-}
      R2_SECRET_ACCESS_KEY: ${R2_SECRET_ACCESS_KEY:-}
      GEMINI_API_KEY: ${GEMINI_API_KEY:-}
      GROQ_API_KEY: ${GROQ_API_KEY:-}
      ENABLE_LOCAL_PADDLEOCR: ${ENABLE_LOCAL_PADDLEOCR:-false}
    volumes:
      - scan_storage:/data/scans
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
      interval: 30s
      timeout: 5s
      retries: 3

volumes:
  scan_storage:
```

> **Note on `ENABLE_LOCAL_PADDLEOCR`:** Keep `false` on a 2 GB RAM VPS if Gemini/Groq free APIs are sufficient (keeps FastAPI container under `~220 MB` RAM). Set `true` only on a 4 GB+ RAM VPS when you need zero-internet self-hosted handwriting OCR.

---

### 8.2 Environment Variables & Free-Tier Service Matrix

| Variable | Required | Source / Free Tier Notes |
|---|---|---|
| `DATABASE_URL` | Yes | Internal connection string from **Coolify 1-Click PostgreSQL 16** (e.g., `postgresql://postgres:...@postgres:5432/omr_app`). |
| `BETTER_AUTH_SECRET` | Yes | 32+ byte random secret (`openssl rand -hex 32`); shared to verify sessions between Next.js and FastAPI. |
| `APP_PUBLIC_URL` / `API_PUBLIC_URL` | Yes | Coolify-assigned HTTPS domains (e.g., `https://grade.yourdomain.com` and `https://api.grade.yourdomain.com`, or path-routed `/api/*` via Traefik). |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | Optional | Google Cloud Console (free OAuth2 credentials) for teacher sign-in and Google Classroom gradebook passback. |
| `STORAGE_BACKEND` & `R2_*` | Yes (`local` or `r2`) | Use `r2` with **Cloudflare R2 Free Tier** (10 GB/mo storage, $0 egress) or `local` to write compressed WebP scans to Coolify's `scan_storage` persistent volume. |
| `GEMINI_API_KEY` | Optional | **Google AI Studio Free Tier** (`gemini-2.5-flash`, up to 15 RPM / 1,500 req/day) for cropped handwritten name/score boxes. |
| `GROQ_API_KEY` | Optional | **Groq Cloud Free Tier** secondary Vision failover for cropped OCR boxes. |

---

### 8.3 Coolify Operational Checklist

1. **Mandatory HTTPS for Camera Access:** iOS Safari and Android Chrome strictly block `navigator.mediaDevices.getUserMedia()` on plain HTTP. Verify Coolify's Traefik/Caddy proxy issues a valid Let's Encrypt TLS certificate for your domain before testing the PWA scanner on phones.
2. **Same-Origin Path Routing (Recommended):** Configure Coolify domains or a Next.js rewrite so `/api/v1/*` proxies to `api:8000` under the same HTTPS origin (`https://grade.yourdomain.com/api/v1/...`), eliminating CORS preflight latency and simplifying `Better-Auth` cookie sharing.
3. **Traefik Request Body Limit:** Ensure Coolify's reverse proxy allows at least `10 MB` request bodies (for batch roster CSVs and occasional burst multi-scan sync payloads; single pre-cropped scan frames are only `150–350 KB`).
4. **System Packages in FastAPI `Dockerfile`:** Install `libgl1` and `libglib2.0-0` (only if not using pure `opencv-python-headless`, though `opencv-python-headless` avoids X11/OpenGL dependencies and trims image size by ~300 MB).
5. **Backup Policy:** Enable Coolify's scheduled daily `pg_dump` backup to Cloudflare R2 or external S3 so grades, rosters, and answer keys are safely snapshotted.
