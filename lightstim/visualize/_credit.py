"""Colophon shared by the standalone HTML viewers."""

CREDIT_HTML = """<footer class="lightstim-credit">
  <span class="lightstim-credit-line">Built with <a href="https://github.com/QuTone/LightStim" target="_blank" rel="noopener noreferrer">LightStim</a> · <a href="https://github.com/QuTone" target="_blank" rel="noopener noreferrer">QuTone</a></span>
</footer>"""

CREDIT_CSS = """
.lightstim-credit {
  margin: 12px auto 0;
  padding: 8px 12px;
  border-top: 1px solid #d6dbd5;
  background: #f5f2ea;
  color: #34494d;
  font: 12px/1.5 "DM Sans", system-ui, sans-serif;
  text-align: right;
}
.lightstim-credit-line { opacity: .55; transition: opacity 160ms ease; }
.lightstim-credit:hover .lightstim-credit-line,
.lightstim-credit:focus-within .lightstim-credit-line { opacity: .9; }
.lightstim-credit a { color: inherit; text-underline-offset: .15em; }
.lightstim-credit a:focus-visible { outline: 1px solid currentColor; outline-offset: 2px; }
@media (prefers-color-scheme: dark) {
  .lightstim-credit { background: #0b1215; color: #c9d3d2; border-color: #344348; }
}
@media (prefers-reduced-motion: reduce) {
  .lightstim-credit-line { transition: none; }
}
"""
