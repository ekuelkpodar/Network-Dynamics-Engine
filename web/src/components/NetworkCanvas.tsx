import { forwardRef, useCallback, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Button } from "react-aria-components";
import { decode, get, type Layout } from "../api";
import { cssVar, useApp } from "../state";

export interface CanvasHandle {
  /** Set the colour of some nodes. */
  paint: (nodes: ArrayLike<number>, colors: ArrayLike<string> | ((i: number) => string)) => void;
  /** Set the colour of every node from a function of its index. */
  paintAll: (color: (node: number) => string) => void;
}

interface Scene {
  n: number;
  x: Float32Array;
  y: Float32Array;
  edges: Int32Array;
  colors: string[];
  neutral: string;
}

function baseRadius(n: number): number {
  if (n <= 100) return 6;
  if (n <= 500) return 4;
  if (n <= 2000) return 2.6;
  if (n <= 10000) return 1.7;
  return 1.2;
}

/**
 * A drawing of the network on two stacked 2-D canvases: links below (redrawn
 * only when the view changes), nodes above (redrawn when colours change).
 * Purely a display: every number it shows is also given as text or in a chart.
 *
 * Mouse: wheel to zoom, drag to pan, double-click to reset.
 * Keyboard (when focused): + and - to zoom, arrow keys to pan, 0 to reset.
 */
export const NetworkCanvas = forwardRef<CanvasHandle, { networkId: string; drawable: boolean; label: string; onReady?: () => void }>(
  function NetworkCanvas({ networkId, drawable, label, onReady }, ref) {
    const { theme } = useApp();
    const wrap = useRef<HTMLDivElement>(null);
    const edgeCanvas = useRef<HTMLCanvasElement>(null);
    const nodeCanvas = useRef<HTMLCanvasElement>(null);
    const scene = useRef<Scene | null>(null);
    const view = useRef({ zoom: 1, cx: 0, cy: 0 });
    const size = useRef({ w: 1, h: 1, dpr: 1 });
    const pending = useRef({ nodes: false, edges: false, frame: 0 });
    const [status, setStatus] = useState<"loading" | "ready" | "error" | "too-big">(drawable ? "loading" : "too-big");
    const [info, setInfo] = useState<Layout | null>(null);
    const [error, setError] = useState("");
    const onReadyRef = useRef(onReady);
    onReadyRef.current = onReady;

    const draw = useCallback(() => {
      const p = pending.current;
      p.frame = 0;
      const sc = scene.current;
      const ec = edgeCanvas.current, nc = nodeCanvas.current;
      if (!sc || !ec || !nc) return;
      const { w, h, dpr } = size.current;
      const { zoom, cx, cy } = view.current;
      const scale = (Math.min(w, h) / 2 - 14) * zoom;
      const ox = w / 2 - cx * scale, oy = h / 2 - cy * scale;
      if (p.edges) {
        p.edges = false;
        const ctx = ec.getContext("2d")!;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        ctx.strokeStyle = cssVar("--edge");
        ctx.lineWidth = sc.n > 2000 ? 0.5 : 0.9;
        ctx.beginPath();
        const e = sc.edges;
        for (let i = 0; i < e.length; i += 2) {
          const a = e[i]!, b = e[i + 1]!;
          ctx.moveTo(ox + sc.x[a]! * scale, oy + sc.y[a]! * scale);
          ctx.lineTo(ox + sc.x[b]! * scale, oy + sc.y[b]! * scale);
        }
        ctx.stroke();
      }
      if (p.nodes) {
        p.nodes = false;
        const ctx = nc.getContext("2d")!;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);
        const r = baseRadius(sc.n) * Math.sqrt(zoom);
        const buckets = new Map<string, number[]>();
        for (let i = 0; i < sc.n; i++) {
          const c = sc.colors[i]!;
          let b = buckets.get(c);
          if (!b) buckets.set(c, (b = []));
          b.push(i);
        }
        // neutral nodes first, so that nodes in other states are drawn on top of them
        const order = [...buckets.keys()].sort((a, b) => (a === sc.neutral ? -1 : b === sc.neutral ? 1 : 0));
        for (const color of order) {
          ctx.fillStyle = color;
          const list = buckets.get(color)!;
          if (r < 1.6) {
            const d = Math.max(1.5, 2 * r);
            for (const i of list) ctx.fillRect(ox + sc.x[i]! * scale - d / 2, oy + sc.y[i]! * scale - d / 2, d, d);
          } else {
            ctx.beginPath();
            for (const i of list) {
              const px = ox + sc.x[i]! * scale, py = oy + sc.y[i]! * scale;
              ctx.moveTo(px + r, py);
              ctx.arc(px, py, r, 0, 6.2832);
            }
            ctx.fill();
          }
        }
      }
    }, []);

    const schedule = useCallback((nodes: boolean, edges: boolean) => {
      const p = pending.current;
      p.nodes ||= nodes;
      p.edges ||= edges;
      if (!p.frame) p.frame = requestAnimationFrame(draw);
    }, [draw]);

    useImperativeHandle(ref, () => ({
      paint: (nodes, colors) => {
        const sc = scene.current;
        if (!sc) return;
        const fn = typeof colors === "function" ? colors : (i: number) => colors[i]!;
        for (let i = 0; i < nodes.length; i++) sc.colors[nodes[i]!] = fn(i);
        schedule(true, false);
      },
      paintAll: (color) => {
        const sc = scene.current;
        if (!sc) return;
        sc.neutral = cssVar("--node-neutral");
        for (let i = 0; i < sc.n; i++) sc.colors[i] = color(i);
        schedule(true, false);
      },
    }), [schedule]);

    // load the layout
    useEffect(() => {
      scene.current = null;
      if (!drawable) return setStatus("too-big");
      setStatus("loading");
      const ctrl = new AbortController();
      get<Layout>(`/api/networks/${networkId}/layout`, ctrl.signal)
        .then((lay) => {
          const neutral = cssVar("--node-neutral");
          scene.current = {
            n: lay.n, x: decode(lay.x) as Float32Array, y: decode(lay.y) as Float32Array, edges: decode(lay.edges) as Int32Array,
            colors: new Array<string>(lay.n).fill(neutral), neutral,
          };
          view.current = { zoom: 1, cx: 0, cy: 0 };
          setInfo(lay);
          setStatus("ready");
          schedule(true, true);
          onReadyRef.current?.();
        })
        .catch((err: unknown) => {
          if (err instanceof DOMException && err.name === "AbortError") return;
          setError(err instanceof Error ? err.message : String(err));
          setStatus("error");
        });
      return () => ctrl.abort();
    }, [networkId, drawable, schedule]);

    // keep the canvases the size of their container
    useEffect(() => {
      const el = wrap.current;
      if (!el) return;
      const fit = () => {
        const w = el.clientWidth, h = el.clientHeight, dpr = window.devicePixelRatio || 1;
        size.current = { w, h, dpr };
        for (const c of [edgeCanvas.current, nodeCanvas.current]) {
          if (!c) continue;
          c.width = Math.round(w * dpr);
          c.height = Math.round(h * dpr);
        }
        schedule(true, true);
      };
      fit();
      const ro = new ResizeObserver(fit);
      ro.observe(el);
      return () => {
        ro.disconnect();
        cancelAnimationFrame(pending.current.frame);
        pending.current.frame = 0;
      };
    }, [schedule]);

    // link colour follows the theme; node colours are repainted by the owner, which knows the states
    useEffect(() => schedule(false, true), [theme, schedule]);

    const zoomBy = useCallback((factor: number, px?: number, py?: number) => {
      const { w, h } = size.current;
      const v = view.current;
      const next = Math.min(40, Math.max(0.5, v.zoom * factor));
      if (px !== undefined && py !== undefined) {
        // keep the point under the cursor fixed
        const base = Math.min(w, h) / 2 - 14;
        const gx = v.cx + (px - w / 2) / (base * v.zoom), gy = v.cy + (py - h / 2) / (base * v.zoom);
        v.cx = gx - (px - w / 2) / (base * next);
        v.cy = gy - (py - h / 2) / (base * next);
      }
      v.zoom = next;
      schedule(true, true);
    }, [schedule]);
    const panBy = useCallback((dx: number, dy: number) => {
      const { w, h } = size.current;
      const v = view.current;
      const s = (Math.min(w, h) / 2 - 14) * v.zoom;
      v.cx -= dx / s;
      v.cy -= dy / s;
      schedule(true, true);
    }, [schedule]);
    const reset = useCallback(() => {
      view.current = { zoom: 1, cx: 0, cy: 0 };
      schedule(true, true);
    }, [schedule]);

    useEffect(() => {
      const el = wrap.current;
      if (!el) return;
      const onWheel = (e: WheelEvent) => {
        e.preventDefault();
        const r = el.getBoundingClientRect();
        zoomBy(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
      };
      el.addEventListener("wheel", onWheel, { passive: false });
      return () => el.removeEventListener("wheel", onWheel);
    }, [zoomBy]);

    const drag = useRef<{ x: number; y: number } | null>(null);
    return (
      <div className="stack tight">
        <div
          ref={wrap}
          className="canvas-wrap"
          tabIndex={status === "ready" ? 0 : -1}
          role="img"
          aria-label={`${label}. Use plus and minus to zoom, arrow keys to pan, zero to reset.`}
          onPointerDown={(e) => { drag.current = { x: e.clientX, y: e.clientY }; (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); }}
          onPointerMove={(e) => { if (!drag.current) return; panBy(e.clientX - drag.current.x, e.clientY - drag.current.y); drag.current = { x: e.clientX, y: e.clientY }; }}
          onPointerUp={() => { drag.current = null; }}
          onPointerCancel={() => { drag.current = null; }}
          onDoubleClick={reset}
          onKeyDown={(e) => {
            const step = 40;
            if (e.key === "+" || e.key === "=") zoomBy(1.3);
            else if (e.key === "-" || e.key === "_") zoomBy(1 / 1.3);
            else if (e.key === "0") reset();
            else if (e.key === "ArrowLeft") panBy(step, 0);
            else if (e.key === "ArrowRight") panBy(-step, 0);
            else if (e.key === "ArrowUp") panBy(0, step);
            else if (e.key === "ArrowDown") panBy(0, -step);
            else return;
            e.preventDefault();
          }}
        >
          <canvas ref={edgeCanvas} aria-hidden="true" />
          <canvas ref={nodeCanvas} aria-hidden="true" />
          {status === "ready" && (
            <div className="canvas-tools">
              <Button className="btn small" aria-label="Zoom in" onPress={() => zoomBy(1.4)}>+</Button>
              <Button className="btn small" aria-label="Zoom out" onPress={() => zoomBy(1 / 1.4)}>−</Button>
              <Button className="btn small" aria-label="Reset the view" onPress={reset}>Reset</Button>
            </div>
          )}
          {status === "loading" && <div className="canvas-msg">Laying out the network…</div>}
          {status === "too-big" && (
            <div className="canvas-msg">
              <p>This network is too large to draw.<br />Runs still work; the charts show what happens.</p>
            </div>
          )}
          {status === "error" && (
            <div className="canvas-msg">
              <p>The network could not be drawn ({error}).<br />Runs and charts are not affected.</p>
            </div>
          )}
        </div>
        {status === "ready" && info && (
          <p className="small muted">
            Positions are for display only. Scroll to zoom, drag to pan, double-click to reset.
            {info.edges_shown < info.edges_total && ` Showing ${info.edges_shown.toLocaleString("en-US")} of ${info.edges_total.toLocaleString("en-US")} links, chosen at random.`}
          </p>
        )}
      </div>
    );
  },
);
