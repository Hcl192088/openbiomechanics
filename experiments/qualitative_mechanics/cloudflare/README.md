# Cloudflare qualitative mechanics preview

This is a minimal Cloudflare deployment target for the qualitative mechanics labeling prototype.

It keeps the local Python prototype separate and reimplements the same core API with:

- Cloudflare Worker for `/api/*`
- Cloudflare D1 for coaches, sessions, tasks, and labels
- Cloudflare D1 for the POI metrics needed by the pilot dashboard
- Worker static assets for the HTML UI and motion JSON files

## Local preparation

Run these from `D:\baseball\pitching\obp\experiments\qualitative_mechanics\cloudflare`.

```powershell
$env:PYTHONIOENCODING='utf-8'
& 'D:\baseball\pitching\obp\baseball_pitching_env\Scripts\python.exe' .\scripts\build_seed_sql.py --write
& 'D:\baseball\pitching\obp\baseball_pitching_env\Scripts\python.exe' .\scripts\prepare_assets.py
npm install
npm run check
```

`seed.sql` and `public/web_motion/` are generated deployment artifacts and are intentionally git-ignored.

If login fails with a PBKDF2 iteration-count error, rebuild `seed.sql` with the current script and rerun both D1 commands below. Cloudflare Workers support up to 100,000 PBKDF2 iterations, so the Cloudflare preview seed intentionally uses 100,000 instead of the local Python prototype's 200,000.

## Cloudflare setup

Create the D1 database:

```powershell
npx wrangler d1 create qualitative-mechanics-labeling
```

Copy the returned `database_id` into `wrangler.toml`.

Apply schema and seed data:

```powershell
npx wrangler d1 execute qualitative-mechanics-labeling --remote --file .\schema.sql
npx wrangler d1 execute qualitative-mechanics-labeling --remote --file .\seed.sql
```

For an existing database that already has labels, add the dashboard cache table without dropping data:

```powershell
npx wrangler d1 execute qualitative-mechanics-labeling --remote --file .\migrations\0001_analysis_cache.sql
```

For the lead-leg-block max angular velocity reference, add the new POI column and rerun the generated seed to upsert POI metrics without replacing labels:

```powershell
npx wrangler d1 execute qualitative-mechanics-labeling --remote --file .\migrations\0002_add_lead_knee_extension_max.sql
& 'D:\baseball\pitching\obp\baseball_pitching_env\Scripts\python.exe' .\scripts\build_seed_sql.py --write
npx wrangler d1 execute qualitative-mechanics-labeling --remote --file .\seed.sql
```

Run a preview:

```powershell
npx wrangler dev
```

Deploy:

```powershell
npx wrangler deploy
```

## Preview account

- Coach name: `hcl`
- Password: `0000`

- Coach name: `ayung`
- Password: `0000`

Both preview accounts are marked as requiring a password reset after login. This is only for preview testing. Before opening it to other coaches, use per-coach accounts with unique passwords and avoid sharing accounts.

## Dashboard scope

The `Pilot Dashboard` mirrors the original local `/dashboard` intent: qualitative label groups are joined to selected POI metrics and shown as group `n`, `mean`, and `sd`. For metrics with exactly two label groups, the Worker also reports Welch p-value, t, df, mean difference, and Cohen d.

`Reload cached results` only reads the stored analysis JSON. `Recompute analysis` is an explicit admin action that recalculates the pilot statistics and writes one cache entry for all coaches plus one entry per coach. If the cache has not been computed yet, `/api/analysis` returns an error instead of silently doing an on-demand calculation.

Pooled metric tables are shown only for items that pass the coach-agreement gate. Items below the agreement threshold remain listed with the gate reason.

Validate the Worker Welch approximation against SciPy with:

```powershell
& 'D:\baseball\pitching\obp\baseball_pitching_env\Scripts\python.exe' .\scripts\validate_welch_against_scipy.py
```

The validation uses local `labels_long.csv` and `baseball_pitching/data/poi/poi_metrics.csv`.

## Current security notes

- SQL statements use D1 prepared statements with bound parameters.
- Login and label APIs enforce JSON body, name, and password length limits. Free-text notes are not exposed in the UI.
- Session tokens are random bearer tokens stored in D1 and expire after 7 days.
- Password hashes use PBKDF2-SHA256 with 100,000 iterations, which is the Cloudflare Workers WebCrypto limit.
- The app does not yet have brute-force rate limiting, admin account management, or first-class audit logs.
