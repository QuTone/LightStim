"use strict";

const PLAYBACK_INTERVAL = 900;
const $ = (id) => document.getElementById(id);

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

function startViewer({ frames, circuit, filename }) {
  if (!Array.isArray(frames) || frames.length === 0) throw new Error("No detector slices");
  const viewer = $("viewer");
  const controls = $("controls");
  const filmstrip = $("filmstrip");
  const track = $("track");
  const canvas = $("canvas");
  const grid = $("grid");
  const stepButton = $("view-step");
  const gridButton = $("view-grid");
  const previous = $("previous");
  const next = $("next");
  const play = $("play");
  const regions = $("regions");
  const download = $("download");
  const last = frames.length - 1;
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const visibleThumbnails = new Set();
  const urls = new Map();
  let tick = -1;
  let view = "step";
  let tiles;
  let showRegions = true;
  let timer = null;
  let gesture = null;
  let renderVersion = 0;

  function frameUrl(index) {
    const key = showRegions ? index : index + frames.length;
    if (!urls.has(key)) {
      // Putting the SVG in an image keeps diagram markup out of the viewer DOM.
      const svg = showRegions
        ? frames[index]
        : frames[index].replace(/<svg\b[^>]*>/, "$&<style>.ds-det{display:none}</style>");
      const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
      urls.set(key, URL.createObjectURL(blob));
    }
    return urls.get(key);
  }

  function showThumbnail(image) {
    image.src = frameUrl(Number(image.dataset.tick));
  }

  async function render(animate) {
    const version = ++renderVersion;
    const image = new Image();
    image.className = "diagram";
    image.alt = `Detector slice at tick ${tick}`;
    image.src = frameUrl(tick);
    try {
      await image.decode();
    } catch {
      if (version === renderVersion) status(`Could not display tick ${tick}.`);
      return;
    }
    if (version !== renderVersion) return;

    const outgoing = canvas.lastElementChild;
    if (animate && outgoing && !reducedMotion.matches) {
      // Fade the old frame late so both the paper and the outgoing gates stay steady.
      outgoing.classList.remove("incoming");
      outgoing.classList.add("outgoing");
      outgoing.setAttribute("aria-hidden", "true");
      image.classList.add("incoming");
      canvas.replaceChildren(outgoing, image);
      image.addEventListener("animationend", () => outgoing.remove(), { once: true });
    } else {
      canvas.replaceChildren(image);
    }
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
    previous.disabled = tick === 0;
    next.disabled = tick === last;
    if (focus === "filmstrip") active.focus({ preventScroll: true });
    if (focus === "grid") tiles[tick].focus({ preventScroll: true });
    if (followStrip) followFilmstripTick(active);
    if (view === "step") void render(animate);
    else if (followGrid) followGridTick();
  }

  function setPlaying(playing) {
    if (playing === (timer !== null)) return;
    if (playing && last > 0) {
      timer = setInterval(
        () => select(tick === last ? 0 : tick + 1, { animate: true }),
        PLAYBACK_INTERVAL,
      );
    } else {
      clearInterval(timer);
      timer = null;
    }
    play.setAttribute("aria-label", timer === null ? "Play" : "Pause");
    play.setAttribute("aria-pressed", String(timer !== null));
  }

  function step(index, options) {
    setPlaying(false);
    select(index, options);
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

  track.style.setProperty("--frame-count", String(frames.length));
  const buttons = buildFrameButtons(
    track,
    "frame",
    observeThumbnails({ root: filmstrip, rootMargin: "0px 90px" }),
  );

  function changeView(mode) {
    if (mode === view) return;
    view = mode;
    const showingGrid = view === "grid";
    viewer.dataset.view = view;
    stepButton.setAttribute("aria-pressed", String(!showingGrid));
    gridButton.setAttribute("aria-pressed", String(showingGrid));
    canvas.hidden = showingGrid;
    grid.hidden = !showingGrid;
    if (showingGrid) {
      // No Step image is needed while the grid is visible.
      renderVersion++;
      if (!tiles) {
        tiles = buildFrameButtons(grid, "grid-tile", observeThumbnails({ rootMargin: "160px 0px" }));
        markCurrent(null, tiles[tick]);
      }
      followGridTick();
    } else {
      void render(false);
    }
  }

  function scrub(clientX) {
    const { left, width } = track.getBoundingClientRect();
    const x = Math.max(
      filmstrip.scrollLeft,
      Math.min(filmstrip.scrollLeft + filmstrip.clientWidth - 1, clientX - left),
    );
    track.style.setProperty("--pointer-x", `${x}px`);
    select(Math.floor((x / width) * frames.length), { followStrip: false, followGrid: false });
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
    scrub(drag.clientX);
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
      clientX: event.clientX,
      moved: false,
      scrollFrame: null,
    };
    track.setPointerCapture(event.pointerId);
    setPlaying(false);
    select(Number(button.dataset.tick), { followStrip: false, followGrid: false });
  });
  track.addEventListener("pointermove", (event) => {
    const drag = gesture;
    if (drag?.pointerId !== event.pointerId) return;
    if (!drag.moved && Math.abs(event.clientX - drag.startX) < 4) return;
    drag.moved = true;
    drag.clientX = event.clientX;
    scrub(drag.clientX);
    if (drag.scrollFrame === null) {
      drag.scrollFrame = requestAnimationFrame(() => scrollAtEdge(drag));
    }
  });
  track.addEventListener("pointerup", (event) => {
    if (gesture?.pointerId !== event.pointerId) return;
    if (gesture.moved) scrub(event.clientX);
    finishScrub(event);
    if (view === "grid") followGridTick();
  });
  track.addEventListener("pointercancel", finishScrub);
  track.addEventListener("lostpointercapture", finishScrub);
  track.addEventListener("click", (event) => {
    // Native keyboard activation. Mouse and touch already select on contact.
    const button = event.target.closest(".frame");
    if (button && event.detail === 0) step(Number(button.dataset.tick));
  });

  previous.addEventListener("click", () => step(tick - 1));
  next.addEventListener("click", () => step(tick + 1));
  play.addEventListener("click", () => setPlaying(timer === null));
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
    if (view === "step") void render(false);
  });
  viewer.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const focus = event.target.closest(".frame")
      ? "filmstrip"
      : event.target.closest(".grid-tile")
        ? "grid"
        : undefined;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      step(tick + (event.key === "ArrowLeft" ? -1 : 1), { focus });
    } else if (event.key === " " && (focus || !event.target.closest("button, a"))) {
      event.preventDefault();
      if (!event.repeat) setPlaying(timer === null);
    }
  });

  const circuitUrl = URL.createObjectURL(new Blob([circuit], { type: "text/plain;charset=utf-8" }));
  download.href = circuitUrl;
  download.download = filename;
  $("last").textContent = last;
  play.disabled = last === 0;
  regions.disabled = false;
  stepButton.disabled = false;
  gridButton.disabled = false;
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
