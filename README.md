# Pizza Roll Counter

Counts pizza rolls on a plate from a photo. Everything runs in the browser: a plate finder places the ring,
a counter finds every roll. It uses the GPU (WebGPU) when the browser offers it, otherwise the CPU.

## Publish on GitHub Pages
1. Create a new repository on GitHub and upload every file in this folder (including the hidden `.nojekyll`).
2. Settings > Pages > Build and deployment: Source "Deploy from a branch", branch `main`, folder `/ (root)`. Save.
3. After a minute the site is live at `https://<your-username>.github.io/<repository-name>/`.

Open it over https (GitHub Pages does this) - the page will not work from a file opened directly on your computer.
Add `?engine=cpu` or `?engine=gpu` to the address to compare the two.
