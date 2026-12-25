function installDetsliceExport({ frames, filename, getState }) {
  const control = (name) => document.getElementById(`detslice-export-${name}`);
  const trigger = document.getElementById("detslice-export");
  const dialog = control("dialog");
  const form = control("form");
  const start = control("start");
  const end = control("end");
  const startSlider = control("start-slider");
  const endSlider = control("end-slider");
  const step = control("step");
  const grid = control("grid");
  const highlighted = control("range");
  const submit = control("download");
  const error = control("error");
  const lastTick = frames.length - 1;
  const basename = filename.replace(/\.stim$/i, "") || "detslice";
  let state;
  let layout = "step";
  let busy = false;
  let opening = 0;

  for (const input of [start, end, startSlider, endSlider]) {
    input.min = "0";
    input.max = String(lastTick);
    input.step = "1";
  }
  for (const slider of [startSlider, endSlider]) slider.disabled = lastTick === 0;

  function readTick(input) {
    const value = input.valueAsNumber;
    return Number.isInteger(value) && value >= 0 && value <= lastTick ? value : null;
  }

  function refresh(failure = "") {
    const first = readTick(start);
    const last = readTick(end);
    const reversed = first !== null && last !== null && first > last;
    const message = first === null || last === null
      ? `Use whole ticks from 0 to ${lastTick}.`
      : reversed ? "Start tick must be at or before end tick." : failure;

    startSlider.value = String(first ?? 0);
    endSlider.value = String(last ?? lastTick);
    start.setAttribute("aria-invalid", String(first === null || reversed));
    end.setAttribute("aria-invalid", String(last === null || reversed));
    error.textContent = message;
    error.hidden = !message;
    step.setAttribute("aria-pressed", String(layout === "step"));
    grid.setAttribute("aria-pressed", String(layout === "grid"));
    submit.disabled = busy || first === null || last === null || reversed;
    submit.textContent = busy ? "Preparing…" : layout === "grid" ? "Download SVG" : "Download ZIP";
    form.setAttribute("aria-busy", String(busy));
  }

  function setRange(range) {
    start.value = String(range.start);
    end.value = String(range.end);
    refresh();
  }

  function setLayout(mode) {
    layout = mode;
    refresh();
  }

  const currentTick = () => ({ start: state.tick, end: state.tick });
  trigger.disabled = false;
  trigger.addEventListener("click", () => {
    opening++;
    busy = false;
    state = getState();
    layout = state.view;
    highlighted.hidden = !state.range;
    setRange(state.range ?? currentTick());
    dialog.showModal();
  });

  dialog.addEventListener("keydown", (event) => event.stopPropagation());
  control("cancel").addEventListener("click", () => dialog.close());
  step.addEventListener("click", () => setLayout("step"));
  grid.addEventListener("click", () => setLayout("grid"));
  control("current").addEventListener("click", () => setRange(currentTick()));
  highlighted.addEventListener("click", () => setRange(state.range));
  control("all").addEventListener("click", () => setRange({ start: 0, end: lastTick }));
  start.addEventListener("input", () => refresh());
  end.addEventListener("input", () => refresh());
  startSlider.addEventListener("input", () => {
    start.value = String(Math.min(startSlider.valueAsNumber, readTick(end) ?? lastTick));
    refresh();
  });
  endSlider.addEventListener("input", () => {
    end.value = String(Math.max(endSlider.valueAsNumber, readTick(start) ?? 0));
    refresh();
  });

  // The notebook iframe allows downloads but blocks native form submission.
  submit.addEventListener("click", async (event) => {
    event.preventDefault();
    const first = readTick(start);
    const last = readTick(end);
    if (busy || first === null || last === null || first > last) return;

    const { showRegions } = state;
    const selection = first === last ? `tick${first}` : `ticks${first}-${last}`;
    const suffix = showRegions ? "" : "-ops-only";
    const exportGrid = layout === "grid";
    const ticks = Array.from({ length: last - first + 1 }, (_, offset) => first + offset);
    const session = opening;
    busy = true;
    refresh();
    // Give large selections a chance to show the busy state before assembling the file.
    await new Promise((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
    if (session !== opening || !dialog.open) return;

    let failure = "";
    try {
      const serializer = new XMLSerializer();
      const graphic = (tick, prefix) => makeDetsliceSvg(frames[tick], {
        showRegions, prefix, operationId: state.range?.id,
      });
      const name = `${basename}-${selection}`;
      const blob = exportGrid
        ? detsliceExportGrid(ticks, graphic, serializer)
        : detsliceExportZip(ticks.map((tick) => ({
            name: `tick_${String(tick).padStart(3, "0")}.svg`,
            contents: serializer.serializeToString(graphic(tick)),
          })));
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = exportGrid ? `${name}-grid${suffix}.svg` : `${name}${suffix}.zip`;
      dialog.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      dialog.close();
    } catch {
      failure = "Could not prepare the export. Try again.";
    }
    busy = false;
    refresh(failure);
  });
}

function detsliceExportGrid(ticks, graphic, serializer) {
  const panelWidth = 304;
  const panelHeight = 332;
  const inset = 12;
  const gap = 12;
  const margin = 16;
  const columns = Math.ceil(Math.sqrt(ticks.length));
  const rows = Math.ceil(ticks.length / columns);
  const width = 2 * margin + columns * panelWidth + (columns - 1) * gap;
  const height = 2 * margin + rows * panelHeight + (rows - 1) * gap;
  const panels = ticks.map((tick, index) => {
    const svg = graphic(tick, `panel-${index}-`);
    const top = 32;
    svg.setAttribute("x", String(inset));
    svg.setAttribute("y", String(top));
    svg.setAttribute("width", String(panelWidth - 2 * inset));
    svg.setAttribute("height", String(panelHeight - top - inset));
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    const x = margin + (index % columns) * (panelWidth + gap);
    const y = margin + Math.floor(index / columns) * (panelHeight + gap);
    return `<g transform="translate(${x} ${y})">
  <rect width="${panelWidth}" height="${panelHeight}" rx="10" fill="#FFFFFF" stroke="#DCE3E1"/>
  <text x="${inset}" y="24" fill="#182F35" font-family="sans-serif" font-size="14" font-weight="600">Tick ${tick}</text>
  ${serializer.serializeToString(svg)}
</g>`;
  });
  const contents = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">
<title>Detector slice grid</title>
<rect width="${width}" height="${height}" fill="#F5F2EA"/>
${panels.join("\n")}
</svg>`;
  return new Blob([contents], { type: "image/svg+xml;charset=utf-8" });
}

function detsliceExportZip(files) {
  const maxOffset = 0xffffffff;
  if (files.length > 0xffff) throw new RangeError("Too many frames for a ZIP archive");

  // Store each UTF-8 SVG as a local entry and index it in the ZIP central directory.
  const encoder = new TextEncoder();
  const table = Uint32Array.from({ length: 256 }, (_, value) => {
    for (let bit = 0; bit < 8; bit++) {
      value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
    }
    return value;
  });
  const entries = [];
  const directory = [];
  let offset = 0;
  let directorySize = 0;

  for (const file of files) {
    const name = encoder.encode(file.name);
    const data = encoder.encode(file.contents);
    const local = new Uint8Array(30 + name.length);
    if (offset + local.length + data.length > maxOffset) throw new RangeError("ZIP archive is too large");

    let crc = 0xffffffff;
    for (const byte of data) crc = table[(crc ^ byte) & 0xff] ^ (crc >>> 8);
    const header = new DataView(local.buffer);
    header.setUint32(0, 0x04034b50, true);
    header.setUint16(4, 20, true); // ZIP 2.0
    header.setUint16(6, 0x0800, true); // UTF-8 names
    header.setUint16(12, 33, true); // DOS date 1980-01-01
    header.setUint32(14, crc ^ 0xffffffff, true);
    header.setUint32(18, data.length, true);
    header.setUint32(22, data.length, true);
    header.setUint16(26, name.length, true);
    local.set(name, 30);

    const record = new Uint8Array(46 + name.length);
    const central = new DataView(record.buffer);
    central.setUint32(0, 0x02014b50, true);
    central.setUint16(4, 20, true);
    record.set(local.subarray(4, 28), 6);
    central.setUint32(42, offset, true);
    record.set(name, 46);

    entries.push(local, data);
    directory.push(record);
    offset += local.length + data.length;
    directorySize += record.length;
  }

  const footer = new DataView(new ArrayBuffer(22));
  footer.setUint32(0, 0x06054b50, true);
  footer.setUint16(8, files.length, true);
  footer.setUint16(10, files.length, true);
  footer.setUint32(12, directorySize, true);
  footer.setUint32(16, offset, true);
  return new Blob([...entries, ...directory, footer.buffer], { type: "application/zip" });
}
