# Stage 8 — Independent Release Audit & Deployment Readiness Report

**Audit Status:** Release Candidate (`RC`) — Statistical corrections applied; immutable ML baseline preserved; Dependency advisory (`postcss`) and manual NVDA/VoiceOver assistive review tracked as remaining pre-launch gates before public Vercel deployment.

---

## 1. P0 — Immutable ML Baseline Verification
Verified via independent SHA-256 file hashing before and after Stage 8 audit tasks (`git status`: clean, `0` bytes changed on ML production scripts/predictions):
* `titanic_pipeline.py` (`50,901` bytes): `23d0f0450d91bc61aef712543d458bc572b0e02131219a09cea6b1d23904b600`
* `submission.csv` (`3,258` bytes): `4fa3a29977b5e146c2d25419f7ded4aa5ab77998bd098fa2d1dc72c753f02120`

---

## 2. P0 — Deterministic Export & Independent Statistical Audit
* **Determinism Check:** Two independent invocations of `build_web_archive_payload(train, test)` produced strictly identical dictionaries (`run1 == run2: True`, differing solely on ISO UTC `generated_utc`), with `0` diff keys (`[]`) against on-disk `web/src/data/atlantic_archive_v1.json`, `web/src/data/atlantic_archive_core_v2.json` (`172,624` bytes), and `web/public/data/passenger_manifest_v2.json` (`363,384` bytes).
* **Analytical Claim Discrepancy Register (Authorized & Applied):**
  The two wording/denominator precision refinements identified during audit are now **applied and recompiled**:

| # | Affected Location | Original Copy | Corrected Copy & Verified Basis (`train.csv`) | Status |
| --- | --- | --- | --- | --- |
| 1 | Ch 06 (`Chapter04To06DeepDive.tsx`) | `(85%–100% at size 5+)` | `(77.3%–100.0% per size bin; 87.1% (54/62) overall)` — matches `Size 5`: `80.0%` (`12/15`), `Size 6`: `77.3%` (`17/22`), `Sizes 7,8,11`: `100.0%`, pooled `Large (5+)` `54/62` = `87.1%` | **Applied & Verified** |
| 2 | Ch 12 (`export_web_archive.py` `final_verdict.established[1]`) | `"and 2nd-class men 6.7% (n=90)"` | `"and 2nd-class males >12 years: 6.7% (6/90) (strict adults >18: 7.1%, 6/84)"` — separates males `>12` (including `6` teens `13–18`) from strict adults `>18` | **Applied & Verified** |

---

## 3. P0 — Security, Secrets & Dependency Supply-Chain Audit
* **Secrets & Unsafe DOM Surfaces:** Secret grep across `src/eda/` and `web/` returned `0` secrets, tokens, `dangerouslySetInnerHTML`, `eval(`, `Function(`, or `child_process` calls. External Wikimedia links in `Chapter01And02Editorial.tsx` and `AtlanticArchiveExperience.tsx` now enforce `rel="noopener noreferrer"`.
* **HTTP Security Headers (`web/next.config.ts`):** Added `Content-Security-Policy` (`default-src 'self'`, `frame-ancestors 'none'`, `connect-src 'self'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: camera=(), microphone=(), geolocation=()`, alongside `poweredByHeader: false` and `Cache-Control` rules on `/images/*` and `/data/*`. Verified `0` console CSP violations in headless Chromium.
* **Dependency & Nested PostCSS Investigation (`npm --prefix web audit --json`, `npm ls`, `npm view`):**
  * Python environment: `python -m pip check` passed (`No broken requirements found`).
  * Exact vulnerable dependency path (`prod` tree via `npm ls --omit=dev postcss`): `atlantic-archive-web@0.1.0` $\rightarrow$ `next@15.5.29` (pins exact `"postcss": "8.4.31"` inside `node_modules/next/node_modules/postcss`). Top-level `node_modules/postcss` (used by `tailwindcss@3.4.19` and `autoprefixer@10.7.1`) is already `8.5.34` (unaffected).
  * Advisories on `postcss@8.4.31`: `GHSA-qx2v-qp2m-jg93` (Moderate `<8.5.10`), `GHSA-6g55-p6wh-862q` (High `<=8.5.11`), `GHSA-fxqj-rqcc-2cmp` (Moderate `<=8.5.22`), `GHSA-r28c-9q8g-f849` (High `<=8.5.17`).
  * Compatible patch search (`npm view next dist-tags` / `next@^15.5.29`): `15.5.29` (`backport` tag) is the latest Next 15 release and pins `postcss@8.4.31`. There is **no non-breaking Next 15 patch**; `next@16.5.0` (`latest`, breaking major bump) is the first release bundling `postcss@8.5.23`.
  * **Residual Risk & Gate:** Next invokes `postcss` during build-time CSS compilation over trusted local Tailwind CSS (`web/src/app/globals.css`), never on HTTP request input (`0` runtime user CSS ingestion). Remediating the CVE cleanly requires either a separate **Next.js 16 (`16.5.0`) migration plan** or formal risk acceptance—tracked as an **Outstanding Gate** before public deployment. `npm audit fix --force` was explicitly avoided.

---

## 4. P1 — Accessibility & Screen-Reader Readiness
* **Computed WCAG AA Contrast:** Audited `743` visible rendered DOM elements across Chapters `00–12`; resolved the single contrast outlier (`◆ Cohort A` `#4C9A83` on ivory `2.93:1` -> `#1F6A57` `5.63:1`), achieving **`743 / 743` (`100%`) AA pass** (`0` failures).
* **Keyboard Focus Management:** Updated `EvidenceDrawer.tsx` (`role="dialog" aria-modal="true"`) to move focus inside the dialog on open, wrap `Tab` / `Shift+Tab` inside the modal, and restore focus to the invoking trigger on close (`drawer_focus_moves_inside: true`, `drawer_focus_restores_on_esc: true`); updated `ArchiveNav.tsx` to restore focus to the `Index` trigger on `Escape`.
* **Semantics & Live Regions:** Chromium CDP full AXTree confirmed `0` unnamed interactive controls, sequential DOM heading hierarchy (`<h1>` -> 12 `<h2 >` chapters -> 9 `<h3>` synthesis items -> `<h2>` footer), WAI-ARIA `tablist`/`tab` roles, and `role="status" aria-live="polite"` feedback regions on dynamic comparison metrics and warnings. *(Note: manual assistive-technology testing with NVDA/VoiceOver on final hosted preview remains recommended before public launch.)*

---

## 5. P1 — Cold-Load Performance & Deployment Configurability
* **Chrome Telemetry (`npm --prefix web run start`):**
  * `TTFB`: `6 ms` | `DOMContentLoaded`: `24 ms` | `FCP`: `520 ms` | `LCP`: `520 ms` (`<img>` Hero backdrop) | `CLS`: `0` | Preset click latency: `0.3 ms`
  * Wire payloads: `/` HTML = `50,927` bytes gzip; async `/data/passenger_manifest_v2.json` = `45,472` bytes gzip (`8 ms` fetch); added `loading="lazy" decoding="async"` and exact `1920×1206` dimensions on below-the-fold Chapter 01 archival plates (`image_provenance.json` corrected from `1800px` placeholder bounds to exact JPEG headers `1920×1412` and `1920×1206`).
* **Configurable Vercel Target (Pre-Deploy Only):** Added [`web/vercel.json`](../../web/vercel.json) (`framework: nextjs`), [`web/.env.example`](../../web/.env.example) (`NEXT_PUBLIC_SITE_URL`), and dynamic metadata/sitemap resolution verified against custom `NEXT_PUBLIC_SITE_URL` builds without publishing to external hosting.
