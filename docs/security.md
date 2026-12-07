# Security & Compliance Assessment — Titanic Survival Prediction & The Atlantic Archive

## 1. Data Security & Competition Rules Compliance
* **Public Historical Dataset:** `train.csv` and `test.csv` contain 1912 RMS *Titanic* manifest records published via Kaggle (`titanic` competition).
* **Anti-Cheating & Non-Fabrication Compliance:** Under Kaggle competition rules, hand-labeling or importing external survival answers for the `418` test rows is strictly isolated. Both [`titanic_pipeline.py`](../titanic_pipeline.py) and [`export_web_archive.py`](../src/eda/export_web_archive.py) / [`web/`](../web) preserve `test_records` cleanly with `survived: null` (`Outcome Unknown`) excluded from every survival denominator.

## 2. Privacy & Secrets Management
* **Living PII:** None. All records pertain to 1912 passengers in Kaggle's public competition dataset.
* **Credentials:** `%USERPROFILE%\.kaggle\access_token` resides outside the repository. Secret scans confirm `0` keys, tokens, or passwords in Python, TypeScript, JSON, or build config files.

## 3. Dependency & Supply-Chain Security
* **Python Dependencies:** Verified via `python -m pip check` (`No broken requirements found`) and pinned in [`requirements.txt`](../requirements.txt); zero `pickle`/untrusted `.joblib` deserialization.
* **Web Dependencies (`web/package-lock.json`):**
  * `npm --prefix web ls postcss --all` & `npm --prefix web ls --omit=dev postcss`: confirms top-level `postcss@8.5.34` (`tailwindcss`, `autoprefixer`) is patched, while `next@15.5.29` directly pins exact `"postcss": "8.4.31"` inside its `prod` tree (`node_modules/next/node_modules/postcss`).
  * `npm --prefix web audit --json`: reports `2` advisories (`GHSA-qx2v-qp2m-jg93`, `GHSA-6g55-p6wh-862q`, `GHSA-fxqj-rqcc-2cmp`, `GHSA-r28c-9q8g-f849` across `<= 8.5.22`) affecting `postcss@8.4.31`.
  * `npm view "next@^15.5.29"` & `dist-tags`: confirms `15.5.29` (`backport`) is the latest `15.x` build (`0` compatible Next 15 patches); `next@16.5.0` (`latest`, breaking major bump) is the first release bundling `postcss@8.5.23`.
  * *Residual Risk & Release Gate:* Next.js uses nested `postcss@8.4.31` strictly for local build-time CSS compilation (zero untrusted CSS input at runtime). Complete advisory clearance requires either a scheduled Next 16 migration or formal risk acceptance prior to public Vercel hosting (`npm audit fix --force` intentionally blocked).

## 4. Web Application Security Controls (`web/`)
* **Zero Unsafe DOM Execution:** Confirmed `0` instances of `dangerouslySetInnerHTML`, `eval(`, `new Function(`, or `child_process` across `web/src/`. External Wikimedia Commons attribution links enforce `rel="noopener noreferrer"`.
* **HTTP Response Security Headers ([`web/next.config.ts`](../web/next.config.ts)):**
  * `Content-Security-Policy`: `default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'`
  * `X-Content-Type-Options: nosniff`
  * `X-Frame-Options: DENY`
  * `Referrer-Policy: strict-origin-when-cross-origin`
  * `Permissions-Policy: camera=(), microphone=(), geolocation=()`
  * `poweredByHeader: false`
