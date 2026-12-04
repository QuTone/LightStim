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
  const filmstrip = $("filmstrip");
  const track = $("track");
  const canvas = $("canvas");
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

  function followTick(button) {
    const start = button.offsetLeft;
    const end = start + button.offsetWidth;
    if (start < filmstrip.scrollLeft) filmstrip.scrollLeft = start;
    else if (end > filmstrip.scrollLeft + filmstrip.clientWidth) {
      filmstrip.scrollLeft = end - filmstrip.clientWidth;
    }
  }

  function select(index, { animate = false, focus = false, follow = true } = {}) {
    const selected = Math.max(0, Math.min(last, index));
    if (selected === tick) return;

    const before = buttons[tick];
    if (before) {
      before.removeAttribute("aria-current");
      before.tabIndex = -1;
    }
    tick = selected;
    const active = buttons[tick];
    active.setAttribute("aria-current", "step");
    active.tabIndex = 0;
    track.style.setProperty("--selected-x", `${((tick + 0.5) / frames.length) * 100}%`);
    $("tick").textContent = tick;
    previous.disabled = tick === 0;
    next.disabled = tick === last;
    if (focus) active.focus({ preventScroll: true });
    if (follow) followTick(active);
    void render(animate);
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

  function step(index, focus = false) {
    setPlaying(false);
    select(index, { focus });
  }

  const observer = typeof IntersectionObserver === "function"
    ? new IntersectionObserver((entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            visibleThumbnails.add(entry.target);
            showThumbnail(entry.target);
          } else {
            visibleThumbnails.delete(entry.target);
          }
        }
      }, { root: filmstrip, rootMargin: "0px 90px" })
    : null;

  track.style.setProperty("--frame-count", String(frames.length));
  const fragment = document.createDocumentFragment();
  const buttons = frames.map((_, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "frame";
    button.dataset.tick = index;
    button.setAttribute("aria-label", `Tick ${index}`);
    button.tabIndex = -1;
    const image = new Image();
    image.alt = "";
    image.draggable = false;
    image.decoding = "async";
    image.dataset.tick = index;
    button.append(image, document.createTextNode(String(index)));
    fragment.append(button);
    if (observer) observer.observe(image);
    else {
      visibleThumbnails.add(image);
      showThumbnail(image);
    }
    return button;
  });
  track.prepend(fragment);

  function scrub(clientX) {
    const { left, width } = track.getBoundingClientRect();
    const x = Math.max(
      filmstrip.scrollLeft,
      Math.min(filmstrip.scrollLeft + filmstrip.clientWidth - 1, clientX - left),
    );
    track.style.setProperty("--pointer-x", `${x}px`);
    select(Math.floor((x / width) * frames.length), { follow: false });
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
    select(Number(button.dataset.tick), { follow: false });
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
    if (gesture?.pointerId === event.pointerId && gesture.moved) scrub(event.clientX);
    finishScrub(event);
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
  regions.addEventListener("click", () => {
    showRegions = !showRegions;
    regions.setAttribute("aria-checked", String(showRegions));
    for (const image of visibleThumbnails) showThumbnail(image);
    void render(false);
  });
  viewer.addEventListener("keydown", (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const onFrame = Boolean(event.target.closest(".frame"));
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      step(tick + (event.key === "ArrowLeft" ? -1 : 1), onFrame);
    } else if (event.key === " " && (onFrame || !event.target.closest("button, a"))) {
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
