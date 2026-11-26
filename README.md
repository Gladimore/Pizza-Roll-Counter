# Pizza Roll Counter

Counts pizza rolls on a plate from a photo. Everything runs in the browser: a plate finder places the ring,
a counter finds every roll. It uses the GPU (WebGPU) when the browser offers it, otherwise the CPU.

## Publish
Upload every file in this folder (including the hidden ones: `.nojekyll`, `.assetsignore`) to a GitHub repository, then:

- **Cloudflare (Workers / Pages):** connect the repository; the deploy command `npx wrangler deploy` uses `wrangler.jsonc`.
  `_headers` turns on cross-origin isolation, so the CPU path runs multi-threaded.
- **GitHub Pages:** Settings > Pages > Deploy from a branch, `main`, `/ (root)`. (No multi-threading there: Pages can't send headers.)

Every file is under 25 MiB (the runtimes are stored gzipped and unpacked in the browser).
Add `?engine=cpu` or `?engine=gpu` to the address to compare the two.
