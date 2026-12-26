"use strict";

const DETSLICE_SVG_NAMESPACE = "http://www.w3.org/2000/svg";
// Stim draws detector anticommutations as magenta circles outside the slice groups.
const DETSLICE_REGIONS = '.ds-det, circle[stroke="magenta"][fill="none"]';
const DETSLICE_SVG_ELEMENTS = new Set(`svg g defs clipPath rect circle ellipse path line
  polyline polygon text tspan title desc use radialGradient linearGradient stop`.split(/\s+/));
const DETSLICE_SVG_ATTRIBUTES = new Set(`xmlns xmlns:xlink viewBox version preserveAspectRatio
  id class data-det data-basis data-gate-id d points x y x1 x2 y1 y2 dx dy cx cy r rx ry fx fy fr
  width height transform opacity fill fill-opacity fill-rule stroke stroke-width
  stroke-opacity stroke-linecap stroke-linejoin stroke-dasharray clip-path clip-rule
  clipPathUnits gradientUnits gradientTransform spreadMethod offset stop-color
  stop-opacity font-family font-size font-weight font-style dominant-baseline
  baseline-shift text-anchor href xlink:href`.split(/\s+/));

function makeDetsliceSvg(svgText, { showRegions = true, prefix = "", operationId } = {}) {
  const parsed = new DOMParser().parseFromString(svgText, "image/svg+xml");
  const source = parsed.documentElement;
  if (source.localName !== "svg" || source.namespaceURI !== DETSLICE_SVG_NAMESPACE || parsed.querySelector("parsererror")) {
    throw new Error("Invalid detector slice SVG");
  }

  if (!showRegions) source.querySelectorAll(DETSLICE_REGIONS).forEach((region) => region.remove());
  if (Number.isInteger(operationId) && source.querySelector(`.ds-op-${operationId}`)) {
    for (const gate of source.querySelectorAll(`.ds-gate:not(.ds-op-${operationId})`)) {
      gate.setAttribute("opacity", "0.17");
    }
  }
  // Only Stim's drawing primitives and local fragment references enter the
  // interactive canvas or exported documents. Keep IDs unique during fades
  // and within combined SVGs, where fragment references share a namespace.
  for (const element of [source, ...source.querySelectorAll("*")]) {
    if (element.namespaceURI !== DETSLICE_SVG_NAMESPACE || !DETSLICE_SVG_ELEMENTS.has(element.localName)) {
      element.remove();
      continue;
    }
    for (const attr of [...element.attributes]) {
      const value = attr.value;
      if (!DETSLICE_SVG_ATTRIBUTES.has(attr.name)) {
        element.removeAttributeNode(attr);
      } else if (attr.localName === "href") {
        if (/^#[\w:.-]+$/.test(value)) attr.value = `#${prefix}${value.slice(1)}`;
        else element.removeAttributeNode(attr);
      } else if (/url\s*\(/i.test(value)) {
        const local = value.match(/^url\(\s*(['"]?)#([\w:.-]+)\1\s*\)$/i);
        if (local) attr.value = `url(#${prefix}${local[2]})`;
        else element.removeAttributeNode(attr);
      } else if (attr.name === "id") {
        attr.value = `${prefix}${value}`;
      }
    }
  }
  return source;
}

function installDetsliceTrace({ canvas, strip, frames }) {
  const viewer = strip.closest("#viewer");
  const chips = document.createElement("div");
  chips.className = "detector-chips";
  chips.setAttribute("role", "group");
  chips.setAttribute("aria-label", "Detectors for this tick");
  const legend = document.createElement("div");
  legend.className = "detector-legend";
  legend.setAttribute("aria-label", "Pauli basis legend");
  for (const basis of ["X", "Z", "Y"]) {
    const label = document.createElement("span");
    label.dataset.basis = basis.toLowerCase();
    label.textContent = basis;
    legend.append(label);
  }
  strip.append(chips, legend);

  const byTick = new Map();
  let pinned = null;
  let hovered = null;
  let showRegions = true;
  let currentTick = -1;

  function currentGraphic() {
    return canvas.querySelector(".diagram:not(.outgoing)");
  }

  function applyFocus() {
    const graphic = currentGraphic();
    const id = showRegions ? hovered ?? pinned : null;
    const region = id === null ? null : graphic?.querySelector(`[data-det="${id}"]`);
    graphic?.querySelector(".ds-focus")?.classList.remove("ds-focus");
    region?.classList.add("ds-focus");
    graphic?.toggleAttribute("data-detector-focus", Boolean(region));
    for (const chip of chips.children) {
      chip.setAttribute("aria-pressed", String(chip.dataset.det === pinned));
    }
  }

  function regionAt(target) {
    const region = target instanceof Element ? target.closest(".ds-det") : null;
    return region && currentGraphic()?.contains(region) ? region.dataset.det : null;
  }

  function selectDetector(id) {
    pinned = pinned === id ? null : id;
    applyFocus();
  }

  function clearHover() {
    if (hovered === null) return;
    hovered = null;
    applyFocus();
  }

  canvas.addEventListener("pointerover", (event) => {
    if (!showRegions || event.pointerType !== "mouse" || event.buttons) return;
    const id = regionAt(event.target);
    if (id !== hovered) {
      hovered = id;
      applyFocus();
    }
  });
  canvas.addEventListener("pointerleave", clearHover);
  canvas.addEventListener("click", (event) => {
    if (showRegions) selectDetector(regionAt(event.target));
  });
  chips.addEventListener("click", (event) => {
    const chip = event.target.closest("button[data-det]");
    if (chip) selectDetector(chip.dataset.det);
  });

  function update(tick, visible) {
    const focused = chips.contains(document.activeElement) ? document.activeElement.dataset.det : null;
    if (visible !== showRegions) pinned = null;
    showRegions = visible;
    if (tick !== currentTick || !visible) hovered = null;
    currentTick = tick;
    strip.hidden = !visible;
    if (!visible) {
      if (focused !== null) viewer?.focus({ preventScroll: true });
      return;
    }

    if (!byTick.has(tick)) {
      const found = new Map();
      for (const [, id, basis] of frames[tick].matchAll(/data-det="(\d+)" data-basis="([xyz]|mixed)"/g)) {
        found.set(id, basis);
      }
      byTick.set(tick, [...found].sort(([a], [b]) => Number(a) - Number(b)));
    }
    const buttons = byTick.get(tick).map(([id, basis]) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.dataset.det = id;
      chip.dataset.basis = basis;
      chip.textContent = `D${id}`;
      return chip;
    });
    chips.replaceChildren(...buttons);
    applyFocus();
    if (focused !== null) {
      const next = buttons.find((button) => button.dataset.det === focused) ?? viewer;
      next?.focus({ preventScroll: true });
    }
  }

  return { update, applyFocus, clearHover };
}
