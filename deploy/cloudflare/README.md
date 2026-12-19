# Deploying the web app to Cloudflare

The site at https://networkdynamicsengine.com runs on [Cloudflare Containers](https://developers.cloudflare.com/containers/):
a Worker on the custom domain forwards every request (including the run-progress WebSocket)
to one container that runs `unde serve` with the built web interface.

| File | What it is |
| --- | --- |
| `Dockerfile` | Builds `web/` with Node, then installs `unde[usde]` (no PySR/Julia) with uv. Build context is the repository root. |
| `wrangler.jsonc` | Worker `network-dynamics-engine`, custom domains `networkdynamicsengine.com` and `www.` (redirects to the apex), one container class `App`. |
| `src/index.ts` | Durable Object `App`: starts the container on first request, waits for `/api/meta`, then proxies. |

## What to expect

- Containers need the **Workers Paid** plan. Usage is billed per active container time; the
  instance (`standard-1`: 1/2 vCPU, 4 GiB) sleeps after 30 minutes without requests.
- The first request after a sleep takes a few seconds while the container starts.
- Everyone shares the one container. Saved results and uploads live on its disk and are
  **lost when it sleeps or is redeployed**. Users who want to keep a result should export it.
- The app has no login: anyone with the address can run simulations.

## Deploy

Needs Docker running and a Cloudflare login that owns the `networkdynamicsengine.com` zone.

```sh
cd deploy/cloudflare
npm ci
npx wrangler login        # once
npx wrangler deploy       # builds the image (linux/amd64), pushes it, publishes the Worker
```

On a slow upload the push to Cloudflare's registry can fail with `timeout awaiting response
headers`. Run `npx wrangler deploy` again: the registry keeps the layers that finished, and the
Dockerfile keeps every layer small for this reason.

The first deploy takes several minutes to provision the container. Check with
`npx wrangler containers list` and open the site.

## Test the image locally

```sh
docker build -f deploy/cloudflare/Dockerfile -t nde-web .
docker run --rm -p 8080:8080 nde-web
UNDE_URL=http://localhost:8080 node web/e2e/flow-results.cjs
```
