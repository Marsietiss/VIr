# VIr Handbook site

Starlight renders VIr's handbook as a local static site. It has no deployment target.

## Run locally

Use Node.js 22.23.4 or newer and npm 9.6.5 or newer. From the repository root:

```powershell
cd docs/site
npm ci --ignore-scripts --no-audit --no-fund
npm run dev
```

Open <http://127.0.0.1:4321/>. The package pins the site dependencies, and `npm ci` installs the versions recorded in `package-lock.json`. The install may fetch those packages from the registry; it does not publish the site.

To check a production render locally, stop the dev server and run these commands from `docs/site`:

```powershell
npm run build
npm run preview
```

The build synchronizes content, writes static pages to `dist/`, and verifies the output. Preview serves that build at the same loopback address. The site scripts disable Astro telemetry. Neither workflow needs a new worktree or builds the VIr executable.

## Edit the source, not the output

- Edit handbook chapters in [`docs/handbook/`](../handbook/). Update [`sidebar.mjs`](sidebar.mjs) when adding, moving, or removing a page in the navigation.
- The switch data lives in [`switches.tsv`](../../crates/larp-gpu/src/pipeline/manifest/switches.tsv). Make registry changes there and follow the existing registry generation and verification workflow. The site projects [`docs/settings-for-players.md`](../settings-for-players.md) and [`docs/switches.md`](../switches.md) into the player settings and full switch reference. Do not edit the generated tables by hand. A successful site build does not replace the registry checks.
- Dev and build synchronize the site content automatically. Do not edit or commit `src/content/docs/`, `.astro/`, `node_modules/`, or `dist/`. Commit the source, configuration, and lockfile, not the rendered site.
