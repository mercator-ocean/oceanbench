// SPDX-FileCopyrightText: 2026 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

document.body.prepend(document.querySelector(".skip-link"));

const siteMenu = document.getElementById("navbarCollapse");

function closeSiteMenu() {
  if (siteMenu.classList.contains("show")) bootstrap.Collapse.getOrCreateInstance(siteMenu).hide();
}

// On a phone the open menu closes when the page moves or after a choice.
window.addEventListener("scroll", closeSiteMenu, { passive: true });
siteMenu.addEventListener("click", (event) => {
  if (event.target.closest("a:not(.dropdown-toggle)")) closeSiteMenu();
});

window.addEventListener("load", () => {
  document.querySelector(".quarto-color-scheme-toggle")?.setAttribute("aria-label", "Switch between light and dark colors");
  document.querySelector(".aa-DetachedSearchButton")?.setAttribute("aria-label", "Search");
  // The links beside the titles only show under the mouse.
  document.querySelectorAll(".anchorjs-link").forEach((link) => { link.tabIndex = -1; });
});

// Quarto asks the network for the dark style at every switch. Here it is loaded once, and a switch only changes the media of the loaded style.
const darkStyles = [...document.querySelectorAll("link.quarto-color-alternate")];
darkStyles.forEach((style) => { style.classList.remove("quarto-color-scheme"); });
let darkStylesReady = null;

function loadDarkStyles() {
  darkStylesReady ??= Promise.all(darkStyles.map((style) => new Promise((resolve) => {
    if (style.sheet) return resolve();
    style.addEventListener("load", resolve, { once: true });
    style.media = "not all";
    style.rel = "stylesheet";
  })));
  return darkStylesReady;
}

function showColors(isDark = window.hasAlternateSentinel()) {
  if (isDark && !darkStyles.every((style) => style.sheet)) return loadDarkStyles().then(() => showColors());
  darkStyles.forEach((style) => { if (style.sheet) style.sheet.media.mediaText = isDark ? "all" : "not all"; });
  document.body.classList.toggle("quarto-dark", isDark);
  document.body.classList.toggle("quarto-light", !isDark);
  window.setColorSchemeToggle(isDark);
}

window.quartoToggleColorScheme = () => {
  localStorage.setItem("quarto-color-scheme", window.hasAlternateSentinel() ? "default" : "alternate");
  showColors();
};
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => showColors());
showColors();

// The paper is white.
window.addEventListener("beforeprint", () => showColors(false));
window.addEventListener("afterprint", () => showColors());

// The dark style waits for the scores, so that it does not slow down the first view.
window.addEventListener("load", () => {
  const scores = document.querySelector("#score-sections:empty");
  if (scores) new MutationObserver(loadDarkStyles).observe(scores, { childList: true });
  else loadDarkStyles();
});
