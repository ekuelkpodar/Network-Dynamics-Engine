import { DurableObject } from "cloudflare:workers";

// One container serves everyone: runs, uploaded networks and saved results live in its
// memory and disk, so they last while it is awake and are lost when it sleeps.
const PORT = 8080;
const INSTANCE = "standard-1"; // 1/2 vCPU, 4 GiB memory, 8 GB disk
const INACTIVITY_TIMEOUT_MS = 30 * 60 * 1000;
const READY_PATH = "/api/meta";

export class App extends DurableObject<Env> {
	private starting: Promise<void> | undefined;

	constructor(ctx: DurableObjectState, env: Env) {
		super(ctx, env);
		const container = ctx.container;
		if (container?.running) {
			void ctx.blockConcurrencyWhile(() => container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS));
		}
	}

	async fetch(request: Request): Promise<Response> {
		this.starting ??= this.startAndWaitForPort().finally(() => {
			this.starting = undefined;
		});
		await this.starting;

		const url = new URL(request.url);
		url.protocol = "http:";
		url.host = "container";
		const forwarded = new Request(url, request);
		forwarded.headers.delete("host");
		return this.ctx.container!.getTcpPort(PORT).fetch(forwarded);
	}

	private async startAndWaitForPort(): Promise<void> {
		const container = this.ctx.container!;
		if (!container.running) {
			container.start({ image: container.images.base, instance: INSTANCE, enableInternet: true });
		}
		await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

		// cold start: Python imports and the model registry take a while to load
		const port = container.getTcpPort(PORT);
		let lastError: unknown;
		for (let attempt = 0; attempt < 300; attempt++) {
			try {
				const response = await port.fetch(`http://container${READY_PATH}`, { signal: AbortSignal.timeout(2000) });
				await response.body?.cancel();
				if (response.ok) return;
				lastError = new Error(`readiness check returned ${response.status}`);
			} catch (error) {
				lastError = error;
			}
			await scheduler.wait(300);
		}
		throw new Error(`Container did not become ready on port ${PORT}`, { cause: lastError });
	}
}

export default {
	async fetch(request: Request, env: Env): Promise<Response> {
		const url = new URL(request.url);
		if (url.hostname.startsWith("www.")) {
			url.hostname = url.hostname.slice(4);
			return Response.redirect(url.toString(), 301);
		}
		try {
			return await env.APP.getByName("main").fetch(request);
		} catch (error) {
			console.error("container request failed", error);
			return new Response("The app is starting up. Please reload in a minute.", {
				status: 503,
				headers: { "Retry-After": "30", "Content-Type": "text/plain; charset=utf-8" },
			});
		}
	},
} satisfies ExportedHandler<Env>;
