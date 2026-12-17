import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { uploadCache } from "./uploadCache";
import Review from "./Review";
import { Frames, Log, PREPARE_STAGES, Steps, previewLabel } from "./Processing";
import "./style.css";

// Aplicación principal: grabar o importar un video, subirlo por fragmentos,
// seguir el avance (SSE), revisar las máscaras y ver/descargar la nube de puntos.

// El visor 3D (Three.js) se carga solo cuando hace falta.
const LazyViewer = React.lazy(() => import("./Viewer"));
function Viewer(props) {
  return (
    <React.Suspense fallback={<p>Cargando visor…</p>}>
      <LazyViewer {...props} />
    </React.Suspense>
  );
}

const titles = {
  uploading: "Subiendo video",
  queued: "En espera",
  starting: "Iniciando proceso",
  extracting: "Seleccionando vistas",
  calibrating: "Ubicando cámaras",
  segmenting: "Separando el objeto",
  review: "Revisión de siluetas",
  reconstructing: "Generando nube de puntos",
  meshing: "Construyendo la malla",
  publishing: "Preparando descargas",
  done: "Modelo terminado",
  recapture: "Nueva toma necesaria",
  failed: "Proceso interrumpido",
};
// Petición a la API con la cabecera X-Capture; lanza un Error con el mensaje del servidor.
async function api(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: { "X-Capture": "1", ...options.headers },
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    const e = Error(data.error || res.statusText);
    e.status = res.status;
    throw e;
  }
  return res.status === 204 ? null : res.json();
}
const fmt = (n) => (n / 1048576).toFixed(1) + " MiB";
// Graba con la cámara del dispositivo (MediaRecorder) o, si la página no es
// segura (HTTP), abre la cámara nativa del teléfono. Sin límite de duración.
function Recorder({ setFile, report }) {
  const nativeCapture = useRef(null);
  const video = useRef(),
    stream = useRef(),
    rec = useRef(),
    mounted = useRef(true);
  const [active, setActive] = useState(false),
    [seconds, setSeconds] = useState(0),
    [opening, setOpening] = useState(false);
  useEffect(
    () => () => {
      mounted.current = false;
      if (rec.current?.state === "recording") rec.current.stop();
      stream.current?.getTracks().forEach((t) => t.stop());
    },
    [],
  );
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, [active]);
  async function start() {
    if (
      !window.isSecureContext ||
      !navigator.mediaDevices?.getUserMedia ||
      !window.MediaRecorder
    ) {
      nativeCapture.current.click();
      return;
    }
    setOpening(true);
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      if (!mounted.current) {
        media.getTracks().forEach((t) => t.stop());
        return;
      }
      stream.current = media;
      video.current.srcObject = media;
      const mime = [
        "video/webm;codecs=vp9",
        "video/webm;codecs=vp8",
        "video/mp4",
      ].find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(
          media,
          mime ? { mimeType: mime } : undefined,
        ),
        parts = [];
      recorder.ondataavailable = (e) => {
        if (e.data.size) parts.push(e.data);
      };
      recorder.onstop = () => {
        media.getTracks().forEach((t) => t.stop());
        if (!mounted.current) return;
        setActive(false);
        setFile(
          new File(
            parts,
            "captura." + (recorder.mimeType.includes("mp4") ? "mp4" : "webm"),
            { type: recorder.mimeType },
          ),
        );
      };
      rec.current = recorder;
      recorder.start(1000);
      setSeconds(0);
      setActive(true);
    } catch (e) {
      stream.current?.getTracks().forEach((t) => t.stop());
      report(e);
    } finally {
      if (mounted.current) setOpening(false);
    }
  }
  return (
    <>
      <input
        ref={nativeCapture}
        type="file"
        accept="video/*"
        capture="environment"
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) setFile(file);
        }}
      />
      <video
        className={active ? "record" : "hidden"}
        autoPlay
        muted
        playsInline
        ref={video}
      />
      {active && (
        <p>{seconds} s · Rodea el objeto hasta volver al punto de partida.</p>
      )}
      <button
        className="primary"
        disabled={opening}
        onClick={() => (active ? rec.current.stop() : start())}
      >
        {active
          ? "Terminar grabación"
          : opening
            ? "Abriendo cámara…"
            : "Grabar con la cámara"}
      </button>
    </>
  );
}
// Pantalla principal: historial de capturas a la izquierda y la captura activa.
function App() {
  const [job, setJob] = useState(null),
    [file, setFile] = useState(null),
    [url, setUrl] = useState(""),
    [err, setErr] = useState("");
  const [working, setWorking] = useState(false),
    [demo, setDemo] = useState(false),
    [demoLvl, setDemoLvl] = useState(4);
  const [demoAvailable, setDemoAvailable] = useState(false),
    [history, setHistory] = useState([]);
  const [poster, setPoster] = useState(false);
  // Al terminar se puede alternar entre la malla y la nube de puntos.
  const [shown, setShown] = useState("malla.glb");
  const fileInput = useRef();
  // Modelo .glb abierto desde el disco (no se sube al servidor), p. ej. el
  // resultado de scripts/procesar.sh.
  const [local, setLocal] = useState(null);
  const modelInput = useRef();
  useEffect(() => () => local && URL.revokeObjectURL(local.url), [local]);
  const report = (e) => setErr(e.message || String(e));
  const refreshHistory = () => api("/jobs").then(setHistory).catch(report);
  useEffect(() => {
    refreshHistory();
    api("/demo")
      .then((x) => {
        setDemoAvailable(x.available);
        setPoster(x.poster);
      })
      .catch(() => {});
    const id = localStorage.getItem("capture.active");
    if (id)
      api("/jobs/" + id)
        .then(setJob)
        .catch((e) => {
          if (e.status === 404) localStorage.removeItem("capture.active");
          else report(e);
        });
  }, []);
  useEffect(() => {
    if (!file) {
      setUrl("");
      return;
    }
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  const id = job?.id,
    stage = job?.stage;
  useEffect(() => {
    let cancelled = false;
    if (id && stage === "uploading")
      uploadCache(id, "read")
        .then((saved) => {
          if (saved && !cancelled) setFile(saved);
        })
        .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [id, stage]);
  useEffect(() => {
    if (id) refreshHistory();
  }, [id, stage]);
  useEffect(() => {
    if (
      !id ||
      ["done", "failed", "recapture", "review", "uploading"].includes(stage)
    )
      return;
    const source = new EventSource("/jobs/" + id + "/events");
    let stopped = false,
      timer;
    source.onmessage = (e) => setJob(JSON.parse(e.data));
    source.onerror = () => {
      source.close();
      async function poll() {
        if (stopped) return;
        try {
          const next = await api("/jobs/" + id);
          if (!stopped) setJob(next);
        } catch (e) {
          if (e.status === 404) {
            report(e);
            return;
          }
        }
        if (!stopped) timer = setTimeout(poll, 2500);
      }
      poll();
    };
    return () => {
      stopped = true;
      clearTimeout(timer);
      source.close();
    };
  }, [id, stage]);
  async function selectFile(f) {
    if (!f) return;
    setErr("");
    setFile(f);
  }
  function choose(j) {
    setLocal(null);
    setJob(j);
    setShown("malla.glb");
    setDemo(false);
    setErr("");
    setFile(null);
    if (j) localStorage.setItem("capture.active", j.id);
    else localStorage.removeItem("capture.active");
    refreshHistory();
  }
  // Sube un fragmento y devuelve el nuevo desplazamiento. Ante un corte de red
  // reintenta con espera creciente; si el servidor responde 409 (el fragmento sí
  // llegó, o el desplazamiento no coincide) continúa desde el que tiene el servidor.
  async function sendChunk(jobId, pos, end) {
    let body;
    try {
      // Se lee antes de enviar: así un fallo al leer el archivo no se confunde con uno de red.
      body = await file.slice(pos, end).arrayBuffer();
    } catch (e) {
      throw Error(
        "El dispositivo no pudo leer el video en " + fmt(pos) + " (" + e.message +
          "). Copia el video a la memoria del teléfono y vuelve a seleccionarlo.",
      );
    }
    for (let attempt = 1; ; attempt++) {
      try {
        const part = await api("/jobs/" + jobId + "/video", {
          method: "PATCH",
          headers: { "Upload-Offset": String(pos) },
          body,
        });
        return part.offset;
      } catch (e) {
        if (e.status === 409) {
          const now = await api("/jobs/" + jobId);
          if (now.stage !== "uploading") throw e;
          return now.offset;
        }
        if (e.status || attempt >= 6)
          throw Error(
            "La subida se cortó en " + fmt(pos) + " de " + fmt(file.size) + " (" + e.message +
              "). Revisa la conexión y pulsa «Procesar video» para continuar desde ahí.",
          );
        setErr("Conexión interrumpida en " + fmt(pos) + "; reintento " + attempt + " de 5…");
        await new Promise((r) => setTimeout(r, 2000 * attempt));
      }
    }
  }
  async function send() {
    setWorking(true);
    setErr("");
    try {
      let j = job;
      // Se recalcula la huella antes de reanudar para no mezclar dos grabaciones distintas.
      const { sha256 } = await import("@noble/hashes/sha2.js");
      const hash = sha256.create();
      for (let at = 0; at < file.size; at += 4194304)
        hash.update(
          new Uint8Array(await file.slice(at, at + 4194304).arrayBuffer()),
        );
      const digest = Array.from(hash.digest(), (b) =>
        b.toString(16).padStart(2, "0"),
      ).join("");
      if (!j) {
        j = await api("/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ size: file.size, digest }),
        });
        localStorage.setItem("capture.active", j.id);
        setJob(j);
      } else {
        j = await api("/jobs/" + j.id);
        if (j.size !== file.size || j.digest !== digest)
          throw Error(
            "Selecciona el mismo archivo para reanudar o crea una nueva captura.",
          );
      }
      try {
        await uploadCache(j.id, "write", file);
      } catch {
        setErr(
          "Tu navegador no pudo guardar una copia local. Mantén esta pestaña abierta durante la subida.",
        );
      }
      let pos = j.offset;
      while (pos < file.size) {
        pos = await sendChunk(j.id, pos, Math.min(pos + 4194304, file.size));
        setJob({ ...j, offset: pos });
      }
      setErr("");
      setJob(await api("/jobs/" + j.id + "/submit", { method: "POST" }));
      await uploadCache(j.id, "remove").catch(() => {});
      setFile(null);
      refreshHistory();
    } catch (e) {
      report(e);
    } finally {
      setWorking(false);
    }
  }
  const action = async (path) => {
    try {
      setErr("");
      setJob(await api("/jobs/" + id + path, { method: "POST" }));
    } catch (e) {
      report(e);
    }
  };
  const artifact = (name) =>
    "/jobs/" + id + "/artifacts/" + name + "?attempt=" + job.attempt;
  const showCapture = !demo && !local && (!job || stage === "uploading");
  return (
    <div className="shell">
      <header>
        <a href="/" className="brand">
          <b className="brandmark">N</b> Nube de puntos
        </a>
        <span>Estudio de captura</span>
      </header>
      <main>
        <aside>
          <h2>Capturas</h2>
          <button
            className="new"
            disabled={working}
            onClick={() => choose(null)}
          >
            ＋ Nueva captura
          </button>
          <button
            className="new"
            disabled={working}
            onClick={() => modelInput.current.click()}
          >
            Abrir modelo 3D
          </button>
          <input
            ref={modelInput}
            type="file"
            accept=".glb"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (!f) return;
              choose(null);
              setLocal({ url: URL.createObjectURL(f), name: f.name });
            }}
          />
          {history.map((x) => (
            <button
              className={"entry " + (id === x.id ? "selected" : "")}
              key={x.id}
              disabled={working}
              onClick={() =>
                api("/jobs/" + x.id)
                  .then(choose)
                  .catch(report)
              }
            >
              {titles[x.stage]}
              <small>{new Date(x.updated * 1000).toLocaleString("es")}</small>
            </button>
          ))}
          {demoAvailable && (
            <button
              className="entry"
              disabled={working}
              onClick={() => {
                choose(null);
                setDemo(true);
              }}
            >
              Ver escena de ejemplo<small>DTU · Frutas</small>
            </button>
          )}
        </aside>
        <article>
          <h1>
            {local
              ? "Modelo 3D · " + local.name
              : demo
                ? "Escena de ejemplo"
                : showCapture
                  ? "Capturar un objeto"
                  : titles[stage]}
          </h1>
          {err && (
            <p className="error" role="alert">
              {err}
            </p>
          )}
          {showCapture && (
            <>
              <p className="intro">
                Graba una vuelta alrededor de un objeto inmóvil o importa una
                toma existente.
              </p>
              <section>
                <div className="capturepane">
                  {url ? (
                    <video className="record" src={url} controls playsInline />
                  ) : (
                    <div className="framing">
                      {poster ? (
                        <img
                          className="poster"
                          src="/demo/encuadre.jpg"
                          alt="Objeto completo y centrado en una vista de la escena de frutas"
                        />
                      ) : (
                        <div className="target">◎</div>
                      )}
                      <span>
                        {poster ? "Encuadre de ejemplo" : "Video del objeto"}
                      </span>
                    </div>
                  )}
                  <div className="tools">
                    {!job && file && (
                      <button disabled={working} onClick={() => setFile(null)}>
                        Repetir toma
                      </button>
                    )}
                    {!job && !file && (
                      <Recorder setFile={selectFile} report={report} />
                    )}
                    <input
                      type="file"
                      accept="video/*,.mov,.webm,.mp4"
                      className="hidden"
                      ref={fileInput}
                      onChange={(e) => selectFile(e.target.files[0])}
                    />
                    <button
                      disabled={working}
                      onClick={() => fileInput.current.click()}
                    >
                      {file
                        ? "Cambiar video"
                        : job
                          ? "Seleccionar video para reanudar"
                          : "Importar video"}
                    </button>
                    {file && (
                      <button
                        disabled={working}
                        className="primary"
                        onClick={send}
                      >
                        {working ? "Subiendo…" : "Procesar video"}
                      </button>
                    )}
                  </div>
                </div>
                {file && (
                  <p>
                    {file.name} · {fmt(file.size)}
                  </p>
                )}
                {job && (
                  <p role="status">
                    {fmt(job.offset)} de {fmt(job.size)} subidos
                  </p>
                )}
              </section>
              <div className="guide">
                <div>
                  <h3>Recorrido</h3>
                  <p>
                    Una vuelta horizontal continua. Eleva la cámara si quieres
                    captar la parte superior.
                  </p>
                </div>
                <div>
                  <h3>Encuadre</h3>
                  <p>
                    Objeto completo, lente 1× y luz uniforme. Mantén el enfoque.
                  </p>
                </div>
                <div>
                  <h3>Archivo</h3>
                  <p>Cualquier duración, tamaño u orientación (vertical u horizontal).</p>
                </div>
              </div>
            </>
          )}
          {local && (
            <>
              <Viewer key={local.url} url={local.url} />
              <p>
                Archivo local: se muestra en el navegador y no se sube al
                servidor.
              </p>
            </>
          )}
          {demo && (
            <>
              <Viewer url={"/demo/lod" + demoLvl + ".glb"} />
              <div className="tools">
                {[4, 2].map((n) => (
                  <button key={n} onClick={() => setDemoLvl(n)}>
                    {n === 4 ? "Primera superficie" : "Más detalle"}
                  </button>
                ))}
              </div>
            </>
          )}
          {!demo && job && !showCapture && (
            <>
              {job.calibration && stage === "review" && (
                <p>
                  {job.calibration.registered} de {job.calibration.selected}{" "}
                  cámaras registradas · Error de reproyección{" "}
                  {job.calibration.reprojection_px.toFixed(2)} px
                </p>
              )}
              {stage === "review" && (
                <Review
                  id={id}
                  api={api}
                  report={report}
                  onContinue={() => action("/continue")}
                />
              )}
              <Steps job={job} />
              {(PREPARE_STAGES.includes(stage) ||
                (job.mode === "preparar" &&
                  ["queued", "starting", "failed", "recapture"].includes(stage))) && (
                <Frames job={job} api={api} />
              )}
              {job.preview && stage !== "review" && (
                <>
                  {stage !== "done" && previewLabel(job) && (
                    <p className="previewlabel">{previewLabel(job)}</p>
                  )}
                  <Viewer
                    key={id}
                    url={artifact(stage === "done" ? shown : job.preview)}
                  />
                </>
              )}
              <Log job={job} />
              {stage === "done" && (
                <>
                  <div className="tools">
                    {[
                      ["malla.glb", "Ver malla"],
                      ["nube.glb", "Ver nube de puntos"],
                    ].map(([name, label]) => (
                      <button
                        key={name}
                        className={shown === name ? "primary" : ""}
                        onClick={() => setShown(name)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <div className="tools">
                    <a
                      className="primary"
                      href={artifact("malla.ply")}
                      download
                    >
                      Descargar malla PLY
                    </a>
                    <a href={artifact("malla.glb")} download="malla.glb">
                      Malla GLB
                    </a>
                    <a href={artifact("nube.ply")} download>
                      Nube PLY
                    </a>
                    <a href={artifact("nube.glb")} download="nube.glb">
                      Nube GLB
                    </a>
                  </div>
                  <p>
                    {(job.triangles ?? 0).toLocaleString("es")} triángulos ·{" "}
                    {(job.points ?? 0).toLocaleString("es")} puntos
                  </p>
                </>
              )}
              {stage === "done" && (
                <p>
                  {job.firstPreviewAt && job.created
                    ? "Primera vista previa a los " +
                      Math.round(job.firstPreviewAt - job.created) +
                      " s. "
                    : ""}
                  {job.peakProcessRamMiB
                    ? "Pico de RAM por proceso: " +
                      job.peakProcessRamMiB +
                      " MiB."
                    : ""}{" "}
                  Escala relativa.
                </p>
              )}
              {job.warning && <p role="status">{job.warning}</p>}
              {job.error && (
                <p className="error" role="alert">
                  {job.error}
                </p>
              )}
              {stage === "failed" && (
                <div className="tools">
                  <button onClick={() => action("/retry")}>
                    Revisar y reintentar
                  </button>
                  {["nube", "ligero"].includes(job.mode) && (
                    <button onClick={() => action("/retry?lean=1")}>
                      Reducir resolución
                    </button>
                  )}
                </div>
              )}
              {stage === "recapture" && (
                <button onClick={() => choose(null)}>Grabar otra toma</button>
              )}
            </>
          )}
          {job &&
            ["done", "review", "failed", "recapture", "uploading"].includes(
              stage,
            ) &&
            !working && (
              <button
                className="delete"
                onClick={async () => {
                  if (
                    confirm(
                      "¿Eliminar esta captura, el video y sus resultados?",
                    )
                  ) {
                    try {
                      await api("/jobs/" + id, { method: "DELETE" });
                      await uploadCache(id, "remove").catch(() => {});
                      choose(null);
                    } catch (e) {
                      report(e);
                    }
                  }
                }}
              >
                Eliminar captura
              </button>
            )}
        </article>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")).render(<App />);
