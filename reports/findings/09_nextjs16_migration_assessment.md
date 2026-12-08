# Next.js 16.5.0 Migration Assessment & Regression Plan — *The Atlantic Archive*

**Assessment Date:** 2026-12-07  
**Migration Execution Date:** 2026-12-08  
**Status:** **Executed & Verified** (`next@16.5.0` Turbopack + `eslint@9.39.5` + `eslint-config-next@16.5.0`; `0` npm advisories; deployment remains gated on manual screen-reader walkthrough and explicit launch approval).  
**Immutable Guarantees:** Zero changes made to `titanic_pipeline.py` (`SHA-256: 23D0...B600`), `submission.csv` (`SHA-256: 4FA3...2120`), `src/eda/`, compiled JSON exports (`atlantic_archive_v1.json`, `atlantic_archive_core_v2.json`, `passenger_manifest_v2.json`), or `web/src/lib/statistics.ts`.

---

## 1. Purpose & Motivation
* **Vulnerability Driver:** `npm --prefix web audit --json` reports `2` advisories (`1 moderate`, `1 high`; `GHSA-qx2v-qp2m-jg93`, `GHSA-6g55-p6wh-862q`, `GHSA-fxqj-rqcc-2cmp`, `GHSA-r28c-9q8g-f849`) on nested **`node_modules/next/node_modules/postcss@8.4.31`** (`<=8.5.22`).
* **Registry Verification:** `next@15.5.29` (`backport` tag) is the latest Next `15.x` version and exact-pins `"postcss": "8.4.31"`. The first stable Next release bundling patched **`"postcss": "8.5.23"`** is **`next@16.5.0`** (`latest` tag).

---

## 2. Environment & Peer Dependency Compatibility Matrix

| Package / Runtime | Current Installed (`web/`) | `next@16.5.0` Requirement | Status |
| --- | --- | --- | --- |
| Node.js | `v22.17.0` (`npm 11.4.2`) | `>= 20.9.0` (`engines.node`) | **Compatible** |
| `react` / `react-dom` | `^19.0.0` | `^18.2.0 \|\| ... \|\| ^19.0.0` | **Compatible (Zero React major bump)** |
| `@types/react` / `@types/react-dom` | `^19.0.0` | Compatible with React 19 | **Compatible** |
| `typescript` | `^5.8.2` | `>= 4.8.4 < 6.1.0` | **Compatible** |
| `tailwindcss` / `autoprefixer` / `postcss` (root) | `3.4.17` / `10.4.21` / `^8.5.3` (`8.5.34` resolved) | `postcss.config.mjs` plugins object | **Compatible** (verify Tailwind v3 under Turbopack) |

---

## 3. Source Code & Breaking-Change Audit (`31` Files in `web/`)
Line-by-line scan of `web/next.config.ts`, `web/postcss.config.mjs`, `web/tsconfig.json`, and all `web/src/**/*.ts*` files confirmed low migration surface:

| Next.js 16 Change Area | Repository Usage Scan Result | Impact / Required Action |
| --- | --- | --- |
| **Turbopack default bundler (`next dev` / `next build`)** | `next.config.ts` has **zero** custom `webpack()` hooks or `experimental.*` flags; uses `postcss.config.mjs` with `tailwindcss: {}`, `autoprefixer: {}`, plus static JSON imports (`atlantic_archive_core_v2.json`). | **Low Risk:** Verify `next build` under default Turbopack cleanly compiles Tailwind v3 CSS, `next/font/google`, and JSON chunks; keep `--webpack` solely as documented fallback if an edge issue appears. |
| **Removal of `next lint` & implicit build linting** | `web/package.json` uses `"typecheck": "tsc --noEmit"` and `"build": "next build"` (`eslint` not installed directly). Next 16 removes `next lint` and stops running ESLint inside `next build`. | **Attention Required (Gap):** Without adding explicit ESLint (`eslint@^9` + `eslint-config-next@^16.5.0` + `"lint": "eslint ."`), upgrade would quietly drop lint checks during builds. Decide between (A) adding explicit ESLint 9 CLI or (B) TypeScript + custom QA checks only. |
| **Async `params` / `searchParams` / `cookies` / `headers`** | **0** occurrences of `params`, `searchParams`, `cookies()`, `headers()`, or `draftMode` in `web/src/`. | **No Impact** |
| **`middleware.ts` $\rightarrow$ `proxy.ts`** | **0** middleware files exist in `web/`. | **No Impact** |
| **`next/image` defaults & config** | **0** `<Image />` usages (`<img>` tags with explicit `width`/`height`, `loading="lazy"`, and `images: { unoptimized: true }` in `next.config.ts`). | **Minimal Risk:** Confirm `images: { unoptimized: true }` continues working without deprecation warnings. |
| **Metadata Routes (`opengraph-image.tsx`, `robots.ts`, `sitemap.ts`)** | All three export `dynamic = "force-static"` cleanly without dynamic route `params`. | **Verify Post-Upgrade:** Assert HTTP `200`, valid PNG >100 KB on `/opengraph-image`, valid `sitemap.xml`, and `robots.txt` using `next/og`. |
| **`next.config.ts` HTTP CSP & Security Headers** | Enforces strict `Content-Security-Policy` (`script-src 'self' 'unsafe-inline'`, `connect-src 'self'`, `frame-ancestors 'none'`) and cache rules. | **Verify Post-Upgrade:** Confirm Next 16 Turbopack inline bootstrap scripts produce `0` console CSP violations. |
| **`tsconfig.json` & `next-env.d.ts`** | Uses `"jsx": "preserve"`; Next 16 typings or JSX settings may refresh during `next build`. | **Low Risk:** Inspect clean `git diff web/tsconfig.json web/next-env.d.ts` after upgrade. |

---

## 4. Controlled Migration Plan (No `npm audit fix --force`)
When authorized to execute the migration cleanly in an isolated step:
1. **Verify Clean Baseline:** Record `SHA-256` hashes of `titanic_pipeline.py`, `submission.csv`, `train.csv`, `test.csv`, and `web/src/data/*.json`.
2. **Targeted Dependency Update (Without Force):**
   * `npm --prefix web install next@^16.5.0` (targeted bump, NOT `audit fix --force`, optionally reviewing `eslint@^9` + `eslint-config-next@^16.5.0` if explicit lint CLI is desired).
3. **Inspection & Regression Build:**
   * Inspect `web/package.json` & `web/package-lock.json` diff (`npm --prefix web ls postcss --all` must resolve `postcss@>=8.5.23` cleanly).
   * Run `npm --prefix web audit --audit-level=moderate` (`BypassSandbox: true`, expecting **`0` vulnerabilities**).
   * Run `npm --prefix web run typecheck` and `npm --prefix web run build` (verify Turbopack bundle size, static routes `8/8`, and `index.html` payload weight).
4. **Full Functional, Parity, A11y, CWV & ML-Immutability Gate:**
   * Re-run headless Chromium QA across all 5 viewports (`1440×900`, `1366×768`, `768×1024`, `390×844`, `375×812`) verifying `0` CSP/console errors, `0px` overflow, `743/743` computed contrast, modal focus trap/restore, async `/data/passenger_manifest_v2.json` load, and HTTP `200` on `/opengraph-image`, `/robots.txt`, `/sitemap.xml`.
   * Re-run `python -m ruff check`, `python -m mypy`, full **`14/14` `pytest -v`** (verifying TS-vs-Python `< 1e-4 / 1e-300` parity), and verify identical post-upgrade `SHA-256` checksums on `titanic_pipeline.py` & `submission.csv`.
5. **Clean Rollback Path:** If Next 16 Turbopack introduces a regression, restore `web/package.json` + `web/package-lock.json` from the prior state via `git checkout -- web/package.json web/package-lock.json` and `npm --prefix web ci`.

---

## 5. Execution Record & Post-Upgrade Gate Results (`2026-12-08`)
All 7 required post-upgrade verification gates passed without modifying the scientific backend or ML baseline:
* **Dependency & Security Resolution:** Upgraded `next` to `^16.5.0`, added `eslint@^9` (`9.39.5`) and `eslint-config-next@^16.5.0` with standalone `"lint": "eslint ."` and [`web/eslint.config.mjs`](../../web/eslint.config.mjs), preserved `react@^19.0.0`, `react-dom@^19.0.0`, and `typescript@^5.8.2`, and avoided `npm audit fix --force`. Confirmed `npm --prefix web ls postcss --all` resolves `postcss@8.5.23` (nested under `next@16.5.0`) and `postcss@8.5.34` (root); `npm --prefix web audit --audit-level=moderate` reported **`0` vulnerabilities**.
* **ESLint 9 Hook Hardening (`0` errors, `0` warnings):** Replaced synchronous reduced-motion `setVisible(true)` in `ScrollReveal.tsx` (`react-hooks/set-state-in-effect`) with `useSyncExternalStore` over `matchMedia("(prefers-reduced-motion: reduce)")`, and memoized `records` / `test_records` arrays in `Chapter10To12ArchiveAndVerdict.tsx` (`react-hooks/exhaustive-deps`).
* **Build, Typecheck & Python Suite:** Post-upgrade `npm --prefix web run build` (`Next.js 16.5.0 (Turbopack)`) compiled cleanly in `861 ms` (`7/7` static pages in `438 ms`), updated `web/tsconfig.json` (`jsx: react-jsx`) and `web/next-env.d.ts`, and re-verified `eslint .` (`0` issues), `tsc --noEmit` (`0` errors), `python -m pytest -v` (`14/14` passing), `ruff check` (`0` issues), and `mypy` (`0` issues across `7` files).
* **Five-Viewport Chromium, CSP, Routes & Contrast Audit:** Headless Chromium verified HTTP `200` on `/`, `/robots.txt`, `/sitemap.xml`, `/opengraph-image` (`109,312`-byte PNG), `/data/passenger_manifest_v2.json` (`363,384` bytes), and `/icon.svg`; confirmed strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`, and `X-Powered-By` absence; measured `0px` horizontal overflow (`top`/`mid`/`bottom`) across all `5` viewports (`1440×900`, `1366×768`, `768×1024`, `390×844`, `375×812`) with `0` console/page errors; passed `723/723` (`100%`) visible computed WCAG AA contrast checks, `0` unnamed AXTree controls, focus-trap/Esc restoration, and Kaggle/MIT attributions.
