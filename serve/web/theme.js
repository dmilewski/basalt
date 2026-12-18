// A light/dark theme button; the choice is kept in the browser.
(() => {
  const root = document.documentElement, L = ':root[data-theme="light"]';
  const style = document.createElement("style");
  style.textContent = `
${L} { --basalt-950: #FFFFFF; --basalt-900: #F4F6F7; --basalt-800: #E6EAED; --basalt-700: #D3DADF; --basalt-500: #8A959F; --basalt-300: #56616C;
  --line: #D5DBE0; --line-soft: #E3E8EB; --fg: #14181C; --fg-2: #46515B; --fg-3: #65717C; --accent: #C94A12; --accent-line: rgba(201, 74, 18, .5);
  --sulfur: #8A6A00; --olivine: #5E7015; --garnet: #B8223F; --glass: #2F6699; --t-vram: #56616C; --t-cpu: #B4BDC5; color-scheme: light; }
${L} .top, ${L} footer { background: rgba(255, 255, 255, .97); }
${L} #dec-v:not(.idle) { color: var(--accent) !important; }
${L} .auth button { color: #FFFFFF; }
:where(${L}) :is(#p-cfg .cec, #p-cfg .cl i, #chat .bb th, #chat .bb code, #chat .cc, #chat .tr, #chat .bb .cfg) { background: var(--basalt-900); }
#theme { font-size: 18px; line-height: 1; padding: 6px; }`;
  document.head.append(style);
  const saved = () => { try { return localStorage.getItem("theme"); } catch { return null; } };
  const set = t => { root.dataset.theme = t; button.textContent = t === "light" ? "🌙" : "☀️"; button.title = t === "light" ? "Dark theme" : "Light theme"; };
  const button = document.createElement("button");
  button.type = "button"; button.id = "theme";
  button.onclick = () => { const t = root.dataset.theme === "light" ? "dark" : "light"; try { localStorage.setItem("theme", t); } catch {} set(t); };
  set(saved() === "light" ? "light" : "dark");
  window.themeButton = button;   // topbar.js adds it again each time it rebuilds the bar
  const add = () => (document.querySelector("header.top, header") || document.body).append(button);
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", add) : add();
})();
