import React, { useEffect, useRef, useState } from "react";

// Muestra el procesamiento mientras ocurre: las etapas con su duración, el
// sub-paso en curso, las vistas extraídas del video y la salida del proceso.

const steps = [
  ["extracting", "Vistas del video"],
  ["calibrating", "Cámaras (COLMAP)"],
  ["segmenting", "Siluetas del objeto"],
  ["review", "Revisión"],
  ["reconstructing", "Nube de puntos densa"],
  ["meshing", "Malla"],
  ["publishing", "Archivos de descarga"],
];
const order = steps.map(([k]) => k);
const PREPARE_STAGES = ["extracting", "calibrating", "segmenting"];

const seconds = (s) =>
  s < 60
    ? Math.round(s) + " s"
    : Math.floor(s / 60) + " min " + String(Math.round(s % 60)).padStart(2, "0") + " s";

// Índice de la etapa en curso (o donde se detuvo) y si terminó con error.
function position(job) {
  const { stage, mode } = job;
  if (order.includes(stage)) return { at: order.indexOf(stage) };
  if (stage === "done") return { at: order.length };
  if (stage === "failed" || stage === "recapture") {
    const at = order.indexOf(job.failedStage);
    return { at: at >= 0 ? at : mode === "preparar" ? 0 : 4, failed: true };
  }
  // queued / starting: aún no empieza la primera etapa de la fase.
  return { at: mode === "preparar" ? 0 : 4, waiting: true };
}

// Segundos transcurridos en la etapa actual, con el reloj del servidor.
function useElapsed(job, active) {
  const skew = useRef(0);
  const [, tick] = useState(0);
  useEffect(() => {
    if (job.now) skew.current = Date.now() / 1000 - job.now;
  }, [job]);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [active]);
  if (!job.stageSince) return null;
  return Math.max(0, Date.now() / 1000 - skew.current - job.stageSince);
}

export function Steps({ job }) {
  const { at, failed, waiting } = position(job);
  const running = !failed && !["done", "review"].includes(job.stage);
  const elapsed = useElapsed(job, running);
  const times = job.stageSeconds || {};
  const total = order.reduce((sum, k) => sum + (k === "review" ? 0 : times[k] || 0), 0);
  return (
    <details className="steps" open={running || failed}>
      <summary>
        Etapas del procesamiento
        {total > 0 && <small> · {seconds(total)} de cálculo</small>}
      </summary>
      <ol>
        {steps.map(([key, label], i) => {
          const state =
            i < at ? "done" : i > at ? "pending" : failed ? "failed" : waiting ? "pending" : "current";
          const current = state === "current";
          const time = current ? elapsed : times[key];
          return (
            <li key={key} className={state}>
              <span className="mark" aria-hidden="true">
                {state === "done" ? "✓" : state === "failed" ? "✕" : ""}
              </span>
              <span className="label">
                {label}
                {state === "pending" && i === at && waiting && (
                  <small> · {job.stage === "queued" ? "en espera" : "iniciando"}</small>
                )}
              </span>
              {time != null && key !== "review" && <small className="time">{seconds(time)}</small>}
              {current && job.detail && <small className="detail">{job.detail}</small>}
              {current && key !== "review" && (
                <span
                  className={"bar" + (job.progress == null ? " indeterminate" : "")}
                  role="progressbar"
                  aria-valuenow={job.progress ?? undefined}
                  aria-valuemin={0}
                  aria-valuemax={100}
                >
                  <span style={job.progress == null ? undefined : { width: job.progress + "%" }} />
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </details>
  );
}

// Tira de miniaturas de las vistas extraídas. Tras calibrar marca las vistas sin
// cámara; tras segmentar, el fondo de cada miniatura aparece oscurecido.
export function Frames({ job, api }) {
  const [frames, setFrames] = useState([]);
  const strip = useRef();
  const { id, stage, revision } = job;
  useEffect(() => {
    let cancelled = false;
    api("/jobs/" + id + "/frames")
      .then((list) => !cancelled && setFrames(list))
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [id, stage, revision]);
  // Durante la segmentación, la tira sigue a la última silueta calculada.
  const lastMask = frames.reduce((n, f, i) => (f.mask ? i : n), -1);
  useEffect(() => {
    if (stage !== "segmenting" || lastMask < 0) return;
    strip.current?.children[lastMask]?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [lastMask, stage]);
  if (!frames.length) return null;
  const registered = frames.filter((f) => f.registered).length;
  const masks = frames.filter((f) => f.mask).length;
  return (
    <section className="frames">
      <p>
        {frames.length} vistas extraídas
        {frames[0].registered != null && <> · {registered} con cámara ubicada</>}
        {masks > 0 && <> · {masks} siluetas</>}
      </p>
      <div className="strip" ref={strip}>
        {frames.map((f) => (
          <figure key={f.name} className={f.registered === false ? "lost" : ""}>
            <img
              loading="lazy"
              alt={"Vista a los " + f.seconds.toFixed(1) + " s"}
              src={"/jobs/" + id + "/frames/" + f.name + (f.mask ? "?m=1" : "")}
            />
            <figcaption>
              {f.seconds.toFixed(1)} s{f.registered === false && " · sin cámara"}
            </figcaption>
          </figure>
        ))}
      </div>
    </section>
  );
}

// Últimas líneas que imprimió el proceso (COLMAP, avisos del pipeline).
export function Log({ job }) {
  const box = useRef();
  const lines = job.log || [];
  useEffect(() => {
    if (box.current) box.current.scrollTop = box.current.scrollHeight;
  }, [lines.length, job.revision]);
  if (!lines.length) return null;
  const failed = ["failed", "recapture"].includes(job.stage);
  return (
    <details className="log" open={failed}>
      <summary>Registro del proceso</summary>
      <pre ref={box}>{lines.join("\n")}</pre>
    </details>
  );
}

// Nombre de lo que muestra el visor durante el cálculo.
export function previewLabel(job) {
  const name = job.preview || "";
  const pts = job.points ? " · " + job.points.toLocaleString("es") + " puntos" : "";
  if (name === "dispersa.glb") return "Nube dispersa de COLMAP: un punto por rasgo emparejado entre vistas";
  if (name.startsWith("parcial-"))
    return "Nube parcial con " + name.slice(8, -4) + " mapas de profundidad, aún sin filtrar" + pts;
  if (name === "nube.glb") return "Nube densa filtrada" + pts + " · ahora se construye la malla";
  return "";
}

export { PREPARE_STAGES };
