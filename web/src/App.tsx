import { useEffect, useRef, useState } from "react";
import { FilesetResolver, PoseLandmarker } from "@mediapipe/tasks-vision";

const API = import.meta.env.VITE_API_URL ?? "http://localhost:5080";
const FPS = 2; // same sampling as the Python version
const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/wasm";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task";
const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];

type Landmarks = number[][]; // 33 × [x, y, visibility], x and y from 0 to 1
type Frame = { timeS: number; landmarks: Landmarks | null };
type Tip = { startS: number; endS: number; name: string; message: string };
type Result = { framesChecked: number; climbingFrames: number; climbS: number; straightArmsPct: number | null; tips: Tip[] };

// Short label and color family for each kind of tip
const KINDS: Record<string, { label: string; tone: "arms" | "feet" | "flow" }> = {
  rest_on_bent_arms: { label: "Bent arms", tone: "arms" },
  hands_overhead: { label: "Hands high", tone: "arms" },
  feet_off: { label: "Feet off", tone: "feet" },
  feet_low_on_reach: { label: "Feet low", tone: "feet" },
  long_pause: { label: "Long pause", tone: "flow" },
};

const fmt = (t: Tip) => (t.startS === t.endS ? `${t.startS}s` : `${t.startS}–${t.endS}s`);

type Theme = "light" | "dark";

/** The theme index.html already applied before first paint (saved choice, else the device setting). */
const startTheme = (): Theme => (document.documentElement.dataset.theme === "light" ? "light" : "dark");

function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(startTheme);
  const next: Theme = theme === "dark" ? "light" : "dark";
  function toggle() {
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* private mode: still switches, just not remembered */ }
    setTheme(next);
  }
  return (
    <button className="theme-toggle" onClick={toggle} aria-label={`Switch to ${next} theme`} title={`Switch to ${next} theme`}>
      {theme === "dark" ? (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
          <circle cx="12" cy="12" r="4" />
          <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
        </svg>
      ) : (
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" />
        </svg>
      )}
    </button>
  );
}

function Logo() {
  return (
    <svg className="logo" viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="8" fill="var(--hold-bg)" />
      <path d="M9 21.5c-1.4-3.2-.4-7.6 3-9.9 2.6-1.8 6.4-2.3 9.3-.8 2.6 1.3 3.7 4.2 2.4 6.6-1.1 2-3.4 2.6-5.3 3.6-1.7.9-2.6 2.6-4.3 3.4-2 .9-4.2-.6-5.1-2.9Z" fill="var(--accent)" />
      <circle cx="17.5" cy="15.5" r="1.8" fill="var(--hold-bg)" />
    </svg>
  );
}

/** The whole climb as a bar, with a mark where each tip happens. Click a mark to jump there. */
function Timeline({ tips, duration, now, onJump }: { tips: Tip[]; duration: number; now: number; onJump: (t: number) => void }) {
  const pct = (t: number) => `${(100 * t) / duration}%`;
  return (
    <div className="timeline">
      {tips.map((t) => (
        <button
          key={`${t.name}-${t.startS}`}
          className={`mark ${KINDS[t.name]?.tone ?? "flow"}`}
          style={{ left: pct(t.startS), width: `max(8px, ${pct(t.endS - t.startS)})` }}
          onClick={() => onJump(t.startS)}
          aria-label={`${KINDS[t.name]?.label ?? t.name} at ${fmt(t)}`}
          title={`${KINDS[t.name]?.label ?? t.name}, ${fmt(t)}`}
        />
      ))}
      <span className="now" style={{ left: pct(now) }} aria-hidden="true" />
    </div>
  );
}

let landmarker: Promise<PoseLandmarker> | null = null;
function getLandmarker() {
  // Downloaded once (about 9 MB), then reused for every video
  landmarker ??= FilesetResolver.forVisionTasks(WASM).then((vision) =>
    PoseLandmarker.createFromOptions(vision, { baseOptions: { modelAssetPath: MODEL }, runningMode: "VIDEO" }),
  );
  return landmarker;
}

function seek(video: HTMLVideoElement, t: number) {
  return new Promise<void>((done) => {
    video.addEventListener("seeked", () => done(), { once: true });
    video.currentTime = t;
  });
}

export default function App() {
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [src, setSrc] = useState<string>();
  const [frames, setFrames] = useState<Frame[]>([]);
  const [result, setResult] = useState<Result>();
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState(0); // 0 to 1 while finding the body
  const [now, setNow] = useState(0); // video time, to highlight the tip being played
  const [fileName, setFileName] = useState("");

  function pick(file?: File) {
    if (!file) return;
    if (src) URL.revokeObjectURL(src);
    setSrc(URL.createObjectURL(file)); // stays in the browser, never uploaded
    setFrames([]);
    setResult(undefined);
    setStatus("");
    setFileName(file.name);
  }

  async function analyze() {
    const v = video.current!;
    setBusy(true);
    setResult(undefined);
    try {
      setStatus("Loading pose model…");
      const pose = await getLandmarker();
      v.pause();
      const found: Frame[] = [];
      for (let t = 0; t < v.duration; t += 1 / FPS) {
        await seek(v, t);
        const r = pose.detectForVideo(v, Math.round(t * 1000));
        found.push({
          timeS: Math.round(t * 10) / 10,
          landmarks: r.landmarks[0]?.map((p) => [p.x, p.y, p.visibility ?? 0]) ?? null,
        });
        setProgress(t / v.duration);
        setStatus("Finding your body…");
      }
      setFrames(found);
      setStatus("Getting tips…");
      const res = await fetch(`${API}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ width: v.videoWidth, height: v.videoHeight, frames: found }),
      });
      if (!res.ok) throw new Error(await res.text());
      setResult(await res.json());
      setStatus("");
      setProgress(0);
      await seek(v, 0);
    } catch (e) {
      setProgress(0);
      setStatus(`Something went wrong: ${e instanceof Error ? e.message : e}. Is the API running?`);
    } finally {
      setBusy(false);
    }
  }

  // Draw the skeleton from the nearest analyzed frame as the video plays or seeks
  useEffect(() => {
    const v = video.current, c = canvas.current;
    if (!v || !c) return;
    const draw = () => {
      setNow(v.currentTime);
      c.width = v.videoWidth;
      c.height = v.videoHeight;
      const ctx = c.getContext("2d")!;
      ctx.clearRect(0, 0, c.width, c.height);
      const near = frames.reduce<Frame | null>((best, f) =>
        !best || Math.abs(f.timeS - v.currentTime) < Math.abs(best.timeS - v.currentTime) ? f : best, null);
      const lms = near && Math.abs(near.timeS - v.currentTime) <= 0.5 / FPS + 0.05 ? near.landmarks : null;
      if (!lms) return;
      ctx.strokeStyle = "#50dc50";
      ctx.lineWidth = Math.max(3, c.width / 250);
      for (const [a, b] of BONES) {
        if (lms[a][2] < 0.5 || lms[b][2] < 0.5) continue;
        ctx.beginPath();
        ctx.moveTo(lms[a][0] * c.width, lms[a][1] * c.height);
        ctx.lineTo(lms[b][0] * c.width, lms[b][1] * c.height);
        ctx.stroke();
      }
    };
    v.addEventListener("timeupdate", draw);
    v.addEventListener("seeked", draw);
    draw();
    return () => {
      v.removeEventListener("timeupdate", draw);
      v.removeEventListener("seeked", draw);
    };
  }, [frames, src]);

  const active = result?.tips.find((t) => now >= t.startS - 0.25 && now <= t.endS + 0.25);

  return (
    <>
      <header className="bar">
        <Logo />
        <span className="brand">Climbing Coach</span>
        <ThemeToggle />
      </header>

      <main>
        <section className="intro">
          <h1>See what your climb is telling you.</h1>
          <p className="lead">
            Drop in a video filmed from behind. Your body is tracked right here in the browser, and only the body
            points are sent for coaching, never the video.
          </p>
        </section>

        <div className="controls">
          <label className={src ? "drop has-file" : "drop"}>
            <input type="file" accept="video/*" onChange={(e) => pick(e.target.files?.[0])} />
            <span className="drop-title">{fileName || "Choose a climbing video"}</span>
            <span className="drop-hint">{src ? "Click to pick a different one" : "MP4 or MOV, whole body in frame"}</span>
          </label>
          <button className="go" onClick={analyze} disabled={!src || busy}>
            {busy ? "Analyzing…" : "Analyze climb"}
          </button>
        </div>

        {busy && (
          <div className="progress" role="progressbar" aria-label="Analysis progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress * 100)}>
            <span style={{ transform: `scaleX(${progress})` }} />
          </div>
        )}
        {status && <p className={status.startsWith("Something") ? "status error" : "status"} role="status">{status}</p>}

        {!src && (
          <ul className="howto" aria-label="Filming tips">
            <li><strong>Film from behind.</strong> That's how the app tells climbing from walking away.</li>
            <li><strong>Keep your whole body in frame,</strong> hands to feet, for the full climb.</li>
            <li><strong>Any length works.</strong> It checks two moments every second.</li>
          </ul>
        )}

        {src && (
          <div className="layout">
            <div>
              <div className="player">
                <video ref={video} src={src} controls playsInline />
                <canvas ref={canvas} aria-hidden="true" />
              </div>
              {result && video.current?.duration ? (
                <Timeline tips={result.tips} duration={video.current.duration} now={now} onJump={(t) => video.current && seek(video.current, t)} />
              ) : null}
            </div>

            {result ? (
              <section className="tips" aria-label="Coaching tips">
                <h2>{result.tips.length === 0 ? "Clean climb" : `${result.tips.length} thing${result.tips.length === 1 ? "" : "s"} to work on`}</h2>
                <p className="meta">
                  On the wall {result.climbS}s
                  {result.straightArmsPct !== null && <>, straight arms {result.straightArmsPct}% of the time</>}
                </p>
                {result.tips.length === 0 && <p className="empty">Nothing to flag. Straight arms, feet on, no long stops.</p>}
                <ol>
                  {result.tips.map((t, i) => (
                    <li key={`${t.name}-${t.startS}`} className={t === active ? "tip active" : "tip"} style={{ animationDelay: `${i * 60}ms` }}>
                      <button className="time" onClick={() => video.current && seek(video.current, t.startS)} aria-label={`Jump to ${fmt(t)}`}>
                        {fmt(t)}
                      </button>
                      <div>
                        <span className={`kind ${KINDS[t.name]?.tone ?? "flow"}`}>{KINDS[t.name]?.label ?? t.name}</span>
                        <p>{t.message}</p>
                      </div>
                    </li>
                  ))}
                </ol>
              </section>
            ) : (
              <section className="tips waiting" aria-label="Coaching tips">
                <h2>Ready when you are</h2>
                <p className="meta">Press <strong>Analyze climb</strong>. Tips show up here, and clicking one jumps the video to that moment.</p>
              </section>
            )}
          </div>
        )}
      </main>
    </>
  );
}
