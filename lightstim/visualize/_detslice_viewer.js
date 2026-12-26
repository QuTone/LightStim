const PLAYBACK_INTERVAL = 900;
const MIN_ZOOM = 50;
const MAX_ZOOM = 200;
const FIT_ZOOM = 100;
const CANVAS_INSET = 8;
const $ = (id) => document.getElementById(id);
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function status(message = "") {
  $("status").textContent = message;
  $("status").hidden = !message;
  $("canvas").setAttribute("aria-busy", "false");
}

async function loadSnapshot() {
  const encoded = $("detslice-data").textContent.trim();
  const bytes = Uint8Array.from(atob(encoded), (character) => character.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

function startViewer({ frames, circuit, filename, operations = [] }) {
  if (!Array.isArray(frames) || frames.length === 0) throw new Error("No detector slices");
  const viewer = $("viewer");
  const controls = $("controls");
  const filmstrip = $("filmstrip");
  const track = $("track");
  const canvas = $("canvas");
  const stepCaption = $("step-caption");
  const detectorStrip = $("detector-strip");
  const grid = $("grid");
  const stepButton = $("view-step");
  const gridButton = $("view-grid");
  const previous = $("previous");
  const next = $("next");
  const play = $("play");
  const regions = $("regions");
  const zoomInput = $("zoom");
  const zoomOut = $("zoom-out");
  const zoomIn = $("zoom-in");
  const fit = $("fit");
  const download = $("download");
  const operationMenu = $("operation");
  const operationTrack = $("operation-track");
  const operationButtons = [];
  const trace = installDetsliceTrace({ canvas, strip: detectorStrip, frames });
  const last = frames.length - 1;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const visibleThumbnails = new Set();
  const urls = new Map();
  let tick = -1;
  let view = "step";
  let tiles;
  let showRegions = true;
  let range = null;
  let focusedId;
  let timer = null;
  let gesture = null;
  let zoom = FIT_ZOOM;
  let pan = { x: 0, y: 0 };
  let panGesture = null;
  let canvasDragged = false;
  let frameAspect = 1;
  let graphicId = 0;

  function frameUrl(index) {
    const key = showRegions ? index : index + frames.length;
    if (!urls.has(key)) {
      // Putting the SVG in an image keeps diagram markup out of the viewer DOM.
      let style = showRegions ? "" : `${DETSLICE_REGIONS}{display:none}`;
      if (range?.occupied?.has(index)) {
        style += `.ds-gate:not(.ds-op-${range.id}){opacity:0.17}`;
      }
      const svg = style
        ? frames[index].replace(/<svg\b[^>]*>/, `$&<style>${style}</style>`)
        : frames[index];
      const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
      urls.set(key, URL.createObjectURL(blob));
    }
    return urls.get(key);
  }

  function showThumbnail(image) {
    image.src = frameUrl(Number(image.dataset.tick));
  }

  function setFrameAspect(svg) {
    const viewBox = svg.match(/\bviewBox="([^"]+)"/)?.[1];
    const [, , width, height] = viewBox?.trim().split(/[\s,]+/).map(Number) ?? [];
    frameAspect = width > 0 && height > 0 ? width / height : 1;
    positionCanvas(pan.x, pan.y);
  }

  function positionCanvas(x, y) {
    const width = Math.max(0, canvas.clientWidth - 2 * CANVAS_INSET);
    const height = Math.max(0, canvas.clientHeight - 2 * CANVAS_INSET);
    const fittedWidth = Math.min(width, height * frameAspect);
    const fittedHeight = fittedWidth / frameAspect;
    const scale = zoom / FIT_ZOOM;
    const limitX = Math.max(0, (fittedWidth * scale - width) / 2);
    const limitY = Math.max(0, (fittedHeight * scale - height) / 2);
    pan = { x: clamp(x, -limitX, limitX), y: clamp(y, -limitY, limitY) };
    canvas.style.setProperty("--pan-x", `${pan.x}px`);
    canvas.style.setProperty("--pan-y", `${pan.y}px`);
  }

  function updateCanvasHeight() {
    const reserved = controls.offsetHeight + stepCaption.offsetHeight + detectorStrip.offsetHeight;
    viewer.style.setProperty("--reserved-height", `${reserved}px`);
    if (view === "step") positionCanvas(pan.x, pan.y);
  }

  function refreshZoomControls() {
    const atFit = zoom === FIT_ZOOM;
    zoomInput.value = zoom;
    zoomInput.setAttribute("aria-valuetext", view === "step" && atFit ? "Fit" : `${zoom}%`);
    zoomOut.disabled = zoom === MIN_ZOOM;
    zoomIn.disabled = zoom === MAX_ZOOM;
    fit.setAttribute("aria-pressed", String(atFit));
  }

  function changeZoom(value) {
    zoom = clamp(value, MIN_ZOOM, MAX_ZOOM);
    canvas.dataset.zoomed = String(zoom > FIT_ZOOM);
    canvas.style.setProperty("--step-zoom", String(zoom / FIT_ZOOM));
    grid.style.setProperty("--tile-size", `${155 + (285 * (zoom - MIN_ZOOM)) / (MAX_ZOOM - MIN_ZOOM)}px`);
    finishPan();
    positionCanvas(0, 0);
    refreshZoomControls();
    if (view === "grid") followGridTick();
  }

  function render(animate) {
    let graphic;
    try {
      graphic = document.importNode(makeDetsliceSvg(frames[tick], {
        showRegions,
        prefix: `frame-${++graphicId}-`,
        operationId: range?.id,
      }), true);
    } catch {
      canvas.replaceChildren();
      status(`Could not display tick ${tick}.`);
      return;
    }
    graphic.classList.add("diagram");
    graphic.setAttribute("role", "img");
    graphic.setAttribute("aria-label", `Detector slice at tick ${tick}`);

    setFrameAspect(frames[tick]);
    const outgoing = canvas.lastElementChild;
    if (animate && outgoing && !reducedMotion.matches) {
      // Fade the old frame late so both the paper and the outgoing gates stay steady.
      outgoing.classList.remove("incoming");
      outgoing.classList.add("outgoing");
      outgoing.setAttribute("aria-hidden", "true");
      graphic.classList.add("incoming");
      canvas.replaceChildren(outgoing, graphic);
      graphic.addEventListener("animationend", () => outgoing.remove(), { once: true });
    } else {
      canvas.replaceChildren(graphic);
    }
    trace.applyFocus();
    status();
  }

  function followFilmstripTick(button) {
    const start = button.offsetLeft;
    const end = start + button.offsetWidth;
    if (start < filmstrip.scrollLeft) filmstrip.scrollLeft = start;
    else if (end > filmstrip.scrollLeft + filmstrip.clientWidth) {
      filmstrip.scrollLeft = end - filmstrip.clientWidth;
    }
  }

  function followGridTick() {
    const bounds = tiles[tick].getBoundingClientRect();
    const top = Math.max(0, controls.getBoundingClientRect().bottom) + 8;
    const bottom = window.innerHeight - 8;
    if (bounds.top >= top && bounds.bottom <= bottom) return;
    const alignTop = bounds.top < top || bounds.height > bottom - top;
    window.scrollBy(0, alignTop ? bounds.top - top : bounds.bottom - bottom);
  }

  function markCurrent(before, active) {
    if (before) {
      before.removeAttribute("aria-current");
      before.tabIndex = -1;
    }
    active.setAttribute("aria-current", "step");
    active.tabIndex = 0;
  }

  function contains(selection, index) {
    return selection.occupied?.has(index) ?? (index >= selection.start && index <= selection.end);
  }

  function markRange(items) {
    items?.forEach((item, index) => {
      item.toggleAttribute("data-in-range", range !== null && contains(range, index));
    });
  }

  function changeRange(selection, operationIndex = -1) {
    operationTrack.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    operationMenu.selectedIndex = operationIndex + 1;
    operationButtons[operationIndex]?.setAttribute("aria-pressed", "true");
    // A select change event already exposes the new option in selectedIndex.
    const focusChanged = focusedId !== selection?.id;
    focusedId = selection?.id;
    if (!focusChanged && range?.start === selection?.start && range?.end === selection?.end) return;
    range = selection?.ticks?.length === 0 ? null : selection;
    markRange(buttons);
    markRange(tiles);
    if (focusChanged) {
      // Two distinct operations can occupy exactly the same tick(s).
      for (const url of urls.values()) URL.revokeObjectURL(url);
      urls.clear();
      for (const image of visibleThumbnails) showThumbnail(image);
      if (tick >= 0) {
        showActiveOperations();
        if (view === "step") render(false);
      }
    }
  }

  function operationLabel({ op, targets, logical, rounds }, index) {
    const name = logical ? `${logical} · ${op}` : op;
    const count = rounds > 1 ? ` ×${rounds}` : "";
    return `${index + 1}. ${name}${count}${targets.length ? " · " + targets.join(", ") : ""}`;
  }

  function showActiveOperations() {
    const active = $("active-operations");
    const selected = operations[operationMenu.selectedIndex - 1];
    const event = selected?.ticks?.length === 0;
    active.replaceChildren(event ? `No physical gates · At tick ${tick}` : `At tick ${tick}`);
    operations.forEach((operation, index) => {
      const isActive = contains(operation, tick);
      operationButtons[index].toggleAttribute("data-active", isActive);
      if (!isActive) return;
      const chip = document.createElement(operation.ticks ? "button" : "span");
      chip.textContent = operationLabel(operation, index);
      if (operation.ticks) {
        if (operation.parts?.[tick]) chip.textContent += ` · ${operation.parts[tick].join(", ")}`;
        chip.type = "button";
        chip.setAttribute("aria-pressed", String(operation === selected));
        chip.addEventListener("click", () => operationButtons[index].click());
      }
      active.append(chip);
    });
    if (!active.childElementCount) active.append(" · No annotated operation");
    if (range?.occupied?.has(tick) && !frames[tick].includes('class="ds-gate')) {
      active.append(" · Gate highlight unavailable");
    }
  }

  function select(index, { animate = false, focus, followStrip = true, followGrid = true } = {}) {
    const selected = Math.max(0, Math.min(last, index));
    if (selected === tick) {
      if (view === "grid" && followGrid) followGridTick();
      return;
    }

    const active = buttons[selected];
    markCurrent(buttons[tick], active);
    if (tiles) markCurrent(tiles[tick], tiles[selected]);
    tick = selected;
    track.style.setProperty("--selected-x", `${((tick + 0.5) / frames.length) * 100}%`);
    $("tick").textContent = tick;
    $("step-tick").textContent = tick;
    if (operations.length) showActiveOperations();
    previous.disabled = tick === 0;
    next.disabled = tick === last;
    if (focus === "filmstrip") active.focus({ preventScroll: true });
    if (focus === "grid") tiles[tick].focus({ preventScroll: true });
    if (followStrip) followFilmstripTick(active);
    trace.update(tick, showRegions);
    if (view === "step") render(animate);
    else if (followGrid) followGridTick();
  }

  function setPlaying(playing) {
    if (playing === (timer !== null)) return;
    if (playing && last > 0) {
      // A one-tick initialization is often selected on opening the viewer.
      // Playing it in a loop would appear to freeze the animation.
      if (focusedId !== undefined && (!range || range.ticks.length < 2)) changeRange(null);
      timer = setInterval(
        () => {
          const firstTick = range?.start ?? 0;
          const lastTick = range?.end ?? last;
          const next = range?.ticks
            ? range.ticks[range.ticks.indexOf(tick) + 1] ?? firstTick
            : tick < firstTick || tick >= lastTick ? firstTick : tick + 1;
          select(next, { animate: true });
        },
        PLAYBACK_INTERVAL,
      );
    } else {
      clearInterval(timer);
      timer = null;
    }
    play.setAttribute("aria-label", timer === null ? "Play" : "Pause");
    play.setAttribute("aria-pressed", String(timer !== null));
  }

  function step(index, options, preserveRange = false) {
    setPlaying(false);
    const selected = clamp(index, 0, last);
    if ((!preserveRange && !range?.occupied) || !range || !contains(range, selected)) {
      changeRange(null);
    }
    select(selected, options);
  }

  function observeThumbnails(options) {
    if (typeof IntersectionObserver !== "function") return null;
    return new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (entry.isIntersecting) {
          visibleThumbnails.add(entry.target);
          showThumbnail(entry.target);
        } else {
          visibleThumbnails.delete(entry.target);
        }
      }
    }, options);
  }

  function buildFrameButtons(container, className, imageObserver) {
    const fragment = document.createDocumentFragment();
    const result = frames.map((_, index) => {
      const button = document.createElement("button");
      const label = `Tick ${index}`;
      button.type = "button";
      button.className = className;
      button.dataset.tick = index;
      button.setAttribute("aria-label", label);
      button.tabIndex = -1;
      const image = new Image();
      image.alt = "";
      image.draggable = false;
      image.decoding = "async";
      image.dataset.tick = index;
      button.append(image, document.createTextNode(container === track ? String(index) : label));
      fragment.append(button);
      if (imageObserver) imageObserver.observe(image);
      else {
        visibleThumbnails.add(image);
        showThumbnail(image);
      }
      return button;
    });
    container.prepend(fragment);
    return result;
  }

  filmstrip.style.setProperty("--frame-count", String(frames.length));
  const buttons = buildFrameButtons(
    track,
    "frame",
    observeThumbnails({ root: filmstrip, rootMargin: "0px 90px" }),
  );

  if (operations.length) {
    function selectOperation(index) {
      setPlaying(false);
      const operation = operations[index];
      changeRange(operation ?? null, index);
      if (!operation) return;
      const tabStop = operationTrack.querySelector('[tabindex="0"]');
      tabStop.tabIndex = -1;
      const button = operationButtons[index];
      button.tabIndex = 0;
      const target = operation.occupied?.has(tick) ? tick : operation.start;
      select(target, { followStrip: false });
      followFilmstripTick(buttons[target]);
      const bounds = button.getBoundingClientRect();
      const above = bounds.top - filmstrip.getBoundingClientRect().top;
      const below = bounds.bottom - track.getBoundingClientRect().top;
      filmstrip.scrollTop += Math.min(0, above) || Math.max(0, below);
    }
    operations.forEach((operation, index) => {
      if (operation.ticks) {
        operation.occupied = new Set(operation.ticks);
        operation.start = operation.ticks[0] ?? clamp(operation.anchor, 0, last);
        operation.end = operation.ticks.at(-1) ?? operation.start;
      }
      const { start, end } = operation;
      const ticks = operation.ticks?.length === 0 ? "no physical gates"
        : operation.ticks && operation.ticks.length !== end - start + 1 ? `ticks ${operation.ticks.join(", ")}`
        : start === end ? `tick ${start}` : `ticks ${start}–${end}`;
      const label = `${operationLabel(operation, index)} · ${ticks}`;
      operationMenu.add(new Option(label, String(index)));
      const button = document.createElement("button");
      button.type = "button";
      button.tabIndex = index === 0 ? 0 : -1;
      button.dataset.op = operation.op;
      button.toggleAttribute("data-event", operation.ticks?.length === 0);
      button.style.gridColumn = `${start + 1} / span ${end - start + 1}`;
      button.textContent = operation.op;
      button.title = label;
      button.setAttribute("aria-label", label);
      button.setAttribute("aria-pressed", "false");
      button.addEventListener("click", () => selectOperation(index));
      operationTrack.append(button);
      operationButtons.push(button);
    });
    $("operation-bar").hidden = false;
    operationTrack.hidden = false;
    operationMenu.addEventListener("change", () => selectOperation(operationMenu.selectedIndex - 1));
    const initial = operations.findIndex((op) => op.occupied?.has(0));
    if (initial !== -1) selectOperation(initial);
    operationTrack.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      event.stopPropagation();
      const index = operationButtons.indexOf(event.target);
      const next = clamp(index + (event.key === "ArrowRight" ? 1 : -1), 0, operations.length - 1);
      selectOperation(next);
      operationButtons[next].focus({ preventScroll: true });
    });
  }

  function changeView(mode) {
    if (mode === view) return;
    trace.clearHover();
    view = mode;
    const showingGrid = view === "grid";
    viewer.dataset.view = view;
    stepButton.setAttribute("aria-pressed", String(!showingGrid));
    gridButton.setAttribute("aria-pressed", String(showingGrid));
    canvas.hidden = showingGrid;
    stepCaption.hidden = showingGrid;
    grid.hidden = !showingGrid;
    finishPan();
    positionCanvas(0, 0);
    refreshZoomControls();
    updateCanvasHeight();
    if (showingGrid) {
      canvas.replaceChildren();
      if (!tiles) {
        tiles = buildFrameButtons(grid, "grid-tile", observeThumbnails({ rootMargin: "160px 0px" }));
        markCurrent(null, tiles[tick]);
        markRange(tiles);
      }
      followGridTick();
    } else {
      render(false);
    }
  }

  function finishPan(event) {
    if (event && panGesture?.pointerId !== event.pointerId) return;
    panGesture = null;
    canvas.removeAttribute("data-dragging");
  }

  canvas.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    canvasDragged = false;
    if (zoom <= FIT_ZOOM) return;
    panGesture = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, pan };
  });
  canvas.addEventListener("pointermove", (event) => {
    const drag = panGesture;
    if (drag?.pointerId !== event.pointerId) return;
    const dx = event.clientX - drag.x;
    const dy = event.clientY - drag.y;
    if (!canvasDragged) {
      if (Math.hypot(dx, dy) < 4) return;
      canvasDragged = true;
      canvas.setPointerCapture(event.pointerId);
      canvas.setAttribute("data-dragging", "");
      trace.clearHover();
    }
    positionCanvas(drag.pan.x + dx, drag.pan.y + dy);
  });
  canvas.addEventListener("pointerup", finishPan);
  canvas.addEventListener("pointercancel", finishPan);
  canvas.addEventListener("lostpointercapture", (event) => {
    if (event.target === canvas) finishPan(event);
  });
  canvas.addEventListener("click", (event) => {
    if (!canvasDragged) return;
    canvasDragged = false;
    event.stopImmediatePropagation();
  }, true);

  function scrub(drag, clientX) {
    const { left, width } = track.getBoundingClientRect();
    const x = Math.max(
      filmstrip.scrollLeft,
      Math.min(filmstrip.scrollLeft + filmstrip.clientWidth - 1, clientX - left),
    );
    track.style.setProperty("--pointer-x", `${x}px`);
    const selected = clamp(Math.floor((x / width) * frames.length), 0, last);
    changeRange(selected === drag.startTick ? null : {
      start: Math.min(drag.startTick, selected),
      end: Math.max(drag.startTick, selected),
    });
    select(selected, { followStrip: false, followGrid: false });
  }

  function scrollAtEdge(drag) {
    drag.scrollFrame = null;
    if (gesture !== drag) return;
    const { left, right } = filmstrip.getBoundingClientRect();
    const edge = 24;
    const delta = Math.max(0, drag.clientX - right + edge) - Math.max(0, left + edge - drag.clientX);
    const speed = Math.sign(delta) * Math.min(14, Math.ceil(Math.abs(delta) / 2));
    const before = filmstrip.scrollLeft;
    filmstrip.scrollLeft += speed;
    if (filmstrip.scrollLeft === before) return;
    scrub(drag, drag.clientX);
    drag.scrollFrame = requestAnimationFrame(() => scrollAtEdge(drag));
  }

  function finishScrub(event) {
    if (gesture?.pointerId !== event.pointerId) return;
    if (gesture.scrollFrame !== null) cancelAnimationFrame(gesture.scrollFrame);
    gesture = null;
    track.style.removeProperty("--pointer-x");
  }

  track.addEventListener("pointerdown", (event) => {
    const button = event.target.closest(".frame");
    if (!button || !event.isPrimary || event.button !== 0) return;
    gesture = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startTick: Number(button.dataset.tick),
      clientX: event.clientX,
      moved: false,
      scrollFrame: null,
    };
    track.setPointerCapture(event.pointerId);
    step(gesture.startTick, { followStrip: false, followGrid: false });
  });
  track.addEventListener("pointermove", (event) => {
    const drag = gesture;
    if (drag?.pointerId !== event.pointerId) return;
    if (!drag.moved && Math.abs(event.clientX - drag.startX) < 4) return;
    drag.moved = true;
    drag.clientX = event.clientX;
    scrub(drag, drag.clientX);
    if (drag.scrollFrame === null) {
      drag.scrollFrame = requestAnimationFrame(() => scrollAtEdge(drag));
    }
  });
  track.addEventListener("pointerup", (event) => {
    if (gesture?.pointerId !== event.pointerId) return;
    if (gesture.moved) scrub(gesture, event.clientX);
    finishScrub(event);
    if (view === "grid") followGridTick();
  });
  track.addEventListener("pointercancel", finishScrub);
  track.addEventListener("lostpointercapture", (event) => {
    if (event.target === track) finishScrub(event);
  });
  track.addEventListener("click", (event) => {
    // Native keyboard activation. Mouse and touch already select on contact.
    const button = event.target.closest(".frame");
    if (button && event.detail === 0) step(Number(button.dataset.tick));
  });

  previous.addEventListener("click", () => step(tick - 1, undefined, true));
  next.addEventListener("click", () => step(tick + 1, undefined, true));
  play.addEventListener("click", () => setPlaying(timer === null));
  zoomOut.addEventListener("click", () => changeZoom(zoom - 25));
  zoomIn.addEventListener("click", () => changeZoom(zoom + 25));
  zoomInput.addEventListener("input", () => changeZoom(zoomInput.valueAsNumber));
  fit.addEventListener("click", () => changeZoom(FIT_ZOOM));
  stepButton.addEventListener("click", () => changeView("step"));
  gridButton.addEventListener("click", () => changeView("grid"));
  grid.addEventListener("click", (event) => {
    const tile = event.target.closest(".grid-tile");
    if (tile) step(Number(tile.dataset.tick), { followGrid: false });
  });
  grid.addEventListener("dblclick", (event) => {
    const tile = event.target.closest(".grid-tile");
    if (!tile) return;
    step(Number(tile.dataset.tick), { followGrid: false });
    changeView("step");
    buttons[tick].focus({ preventScroll: true });
  });
  regions.addEventListener("click", () => {
    showRegions = !showRegions;
    regions.setAttribute("aria-checked", String(showRegions));
    for (const image of visibleThumbnails) showThumbnail(image);
    trace.update(tick, showRegions);
    if (view === "step") render(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (target !== document.body && !viewer.contains(target)) return;
    if (target.closest("input, select, textarea") || document.querySelector("dialog[open]")) return;
    const focus = target.closest(".frame")
      ? "filmstrip"
      : target.closest(".grid-tile")
        ? "grid"
        : undefined;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      step(tick + (event.key === "ArrowLeft" ? -1 : 1), { focus }, true);
    } else if (event.key === " " && (focus || !target.closest("button, a"))) {
      event.preventDefault();
      if (!event.repeat) setPlaying(timer === null);
    }
  });

  const circuitUrl = URL.createObjectURL(new Blob([circuit], { type: "text/plain;charset=utf-8" }));
  download.href = circuitUrl;
  download.download = filename;
  installDetsliceExport({ frames, filename, getState: () => ({ tick, view, showRegions, range }) });
  $("last").textContent = last;
  play.disabled = last === 0;
  regions.disabled = false;
  stepButton.disabled = false;
  gridButton.disabled = false;
  zoomInput.disabled = false;
  fit.disabled = false;
  if (typeof ResizeObserver === "function") {
    const resize = new ResizeObserver(updateCanvasHeight);
    for (const element of [controls, canvas, stepCaption, detectorStrip]) resize.observe(element);
  }
  window.addEventListener("resize", updateCanvasHeight);
  updateCanvasHeight();
  changeZoom(FIT_ZOOM);
  select(0);
}

async function loadViewer() {
  if (typeof DecompressionStream !== "function") {
    status("This browser cannot open the compressed detector slices.");
    return;
  }
  try {
    startViewer(await loadSnapshot());
  } catch {
    status("Could not open this detector slice viewer.");
  }
}

void loadViewer();
