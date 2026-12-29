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
