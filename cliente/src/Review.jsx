import React, { useEffect, useRef, useState } from "react";

// Revisión antes de generar la nube: el usuario pinta sobre cada vista para
// corregir la silueta del objeto y puede ajustar la caja de reconstrucción
// (dibujada en amarillo con las proyecciones que envía el servidor).
export default function Review({ id, api, onContinue, report }) {
  const [names, setNames] = useState([]),
    [index, setIndex] = useState(0),
    [add, setAdd] = useState(true);
  const [dirty, setDirty] = useState(false),
    [ready, setReady] = useState(false);
  const [box, setBox] = useState(null),
    [numbers, setNumbers] = useState([]),
    [saving, setSaving] = useState(false);
  const boxRef = useRef(null);
  const canvas = useRef(),
    photo = useRef(),
    mask = useRef(),
    drawing = useRef(false);
  const name = names[index],
    base = "/jobs/" + id + "/views/";
  useEffect(() => {
    api(base.slice(0, -1)).then(setNames).catch(report);
  }, [id]);
  function applyBox(data) {
    boxRef.current = data;
    setBox(data);
    setNumbers(
      data
        ? [...data.center, data.radius].map((v) =>
            String(Number(v.toPrecision(6))),
          )
        : [],
    );
    if (photo.current && canvas.current && mask.current) paint();
  }
  useEffect(() => {
    api("/jobs/" + id + "/box")
      .then(applyBox)
      .catch(report);
  }, [id]);
  async function adjust(auto) {
    setSaving(true);
    try {
      await save();
      const data = await api("/jobs/" + id + "/box", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(
          auto
            ? { auto: true }
            : {
                center: numbers.slice(0, 3).map(Number),
                radius: Number(numbers[3]),
              },
        ),
      });
      applyBox(data);
    } catch (e) {
      report(e);
    } finally {
      setSaving(false);
    }
  }
  function paint() {
    const el = canvas.current,
      ctx = el.getContext("2d");
    ctx.drawImage(photo.current, 0, 0);
    const layer = mask.current
      .getContext("2d")
      .getImageData(0, 0, el.width, el.height);
    for (let i = 0; i < layer.data.length; i += 4) {
      const active = layer.data[i] > 127;
      layer.data[i] = 32;
      layer.data[i + 1] = 220;
      layer.data[i + 2] = 167;
      layer.data[i + 3] = active ? 95 : 0;
    }
    const tint = document.createElement("canvas");
    tint.width = el.width;
    tint.height = el.height;
    tint.getContext("2d").putImageData(layer, 0, 0);
    ctx.drawImage(tint, 0, 0);
    const corners = boxRef.current?.projections[name];
    if (corners) {
      ctx.strokeStyle = "#ffd978";
      ctx.lineWidth = Math.max(2, el.width / 450);
      corners.forEach((a, i) =>
        [1, 2, 4].forEach((bit) => {
          const j = i ^ bit,
            b = corners[j];
          if (i >= j || !a || !b) return;
          ctx.beginPath();
          ctx.moveTo(...a);
          ctx.lineTo(...b);
          ctx.stroke();
        }),
      );
    }
  }
  useEffect(() => {
    if (!name) return;
    let stale = false;
    setReady(false);
    async function load() {
      const pics = await Promise.all(
        ["image", "mask"].map(async (kind) => {
          const response = await fetch(base + name + "/" + kind, {
            cache: "no-store",
          });
          if (!response.ok) throw Error("No se pudo leer la vista.");
          return createImageBitmap(await response.blob());
        }),
      );
      if (stale) {
        pics.forEach((p) => p.close());
        return;
      }
      const [image, binary] = pics;
      photo.current?.close();
      photo.current = image;
      const el = canvas.current;
      el.width = image.width;
      el.height = image.height;
      mask.current = document.createElement("canvas");
      mask.current.width = image.width;
      mask.current.height = image.height;
      mask.current.getContext("2d").drawImage(binary, 0, 0);
      binary.close();
      paint();
      setDirty(false);
      setReady(true);
    }
    load().catch(report);
    return () => {
      stale = true;
    };
  }, [name]);
  function brush(e) {
    if (!ready || !drawing.current) return;
    const el = canvas.current,
      b = el.getBoundingClientRect(),
      ctx = mask.current.getContext("2d");
    ctx.fillStyle = add ? "white" : "black";
    ctx.beginPath();
    ctx.arc(
      ((e.clientX - b.left) * el.width) / b.width,
      ((e.clientY - b.top) * el.height) / b.height,
      el.width * 0.018,
      0,
      Math.PI * 2,
    );
    ctx.fill();
    paint();
    setDirty(true);
  }
  async function save() {
    if (!dirty) return;
    const blob = await new Promise((resolve) =>
      mask.current.toBlob(resolve, "image/png"),
    );
    await api(base + name + "/mask", { method: "PUT", body: blob });
    setDirty(false);
  }
  async function move(i) {
    setSaving(true);
    try {
      await save();
      setIndex(i);
    } catch (e) {
      report(e);
    } finally {
      setSaving(false);
    }
  }
  return (
    <section>
      <h2>Revisar el objeto</h2>
      <p>
        El verde señala la superficie incluida. Pinta para corregir la silueta
        antes de reconstruir.
      </p>
      <canvas
        className="mask"
        ref={canvas}
        onPointerDown={(e) => {
          e.currentTarget.setPointerCapture(e.pointerId);
          drawing.current = true;
          brush(e);
        }}
        onPointerMove={brush}
        onPointerUp={() => (drawing.current = false)}
        onPointerCancel={() => (drawing.current = false)}
      />
      <div className="tools">
        <button disabled={saving || !ready} onClick={() => setAdd(!add)}>
          {add ? "Pincel: incluir" : "Pincel: excluir"}
        </button>
        <button
          disabled={saving || !ready || index === 0}
          onClick={() => move(index - 1)}
        >
          Anterior
        </button>
        <select
          aria-label="Vista"
          value={index}
          disabled={saving || !ready}
          onChange={(e) => move(Number(e.target.value))}
        >
          {names.map((n, i) => (
            <option key={n} value={i}>
              {i + 1} / {names.length} · {n}
            </option>
          ))}
        </select>
        <button
          disabled={saving || !ready || index + 1 >= names.length}
          onClick={() => move(index + 1)}
        >
          Siguiente
        </button>
      </div>
      <details className="boxsettings">
        <summary>Caja de reconstrucción</summary>
        <p>
          La caja amarilla debe contener el objeto en varias vistas. Recalcula
          tras corregir las máscaras o ajusta el centro y el radio.
        </p>
        {box && (
          <div className="tools">
            {["X", "Y", "Z", "Radio"].map((key, i) => (
              <label key={key}>
                {key}{" "}
                <input
                  type="number"
                  step="any"
                  value={numbers[i]}
                  onChange={(e) =>
                    setNumbers(
                      numbers.map((v, j) => (i === j ? e.target.value : v)),
                    )
                  }
                />
              </label>
            ))}
            <button disabled={saving} onClick={() => adjust(false)}>
              Aplicar caja
            </button>
          </div>
        )}
        <button disabled={saving} onClick={() => adjust(true)}>
          Recalcular con máscaras
        </button>
      </details>
      <button
        className="primary"
        disabled={saving || !ready}
        onClick={async () => {
          try {
            await save();
            await onContinue();
          } catch (e) {
            report(e);
          }
        }}
      >
        Confirmar y reconstruir
      </button>
    </section>
  );
}
