// SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

const CONSENT_STORAGE_KEY = "oceanbench-cookie-consent";
const CONSENT_SETTINGS_SELECTOR = "[data-cookie-settings]";
const BANNER_IDENTIFIER = "cookie-consent-banner";

const Consent = Object.freeze({
  ACCEPTED: "accepted",
  REJECTED: "rejected",
});

function storedConsent() {
  return Object.values(Consent).find((consent) => consent === localStorage.getItem(CONSENT_STORAGE_KEY));
}

function applyConsent(consent) {
  ({
    [Consent.ACCEPTED]: installIntercomWidget,
    [Consent.REJECTED]: uninstallIntercomWidget,
  })[consent]();
}

function removeBanner() {
  document.getElementById(BANNER_IDENTIFIER)?.remove();
}

function chooseConsent(consent) {
  localStorage.setItem(CONSENT_STORAGE_KEY, consent);
  removeBanner();
  applyConsent(consent);
}

function consentButton(label, consent) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "btn btn-primary";
  button.textContent = label;
  button.addEventListener("click", () => chooseConsent(consent));
  return button;
}

function showBanner() {
  removeBanner();
  const banner = document.createElement("div");
  banner.id = BANNER_IDENTIFIER;
  banner.setAttribute("role", "dialog");
  banner.setAttribute("aria-label", "Cookie consent");
  const message = document.createElement("p");
  message.textContent =
    "We would like to use cookies to provide the EDITO support chat. " +
    "If you reject them, no cookie is stored and the chat is disabled. " +
    "You can change your choice at any time with the “Cookie settings” link at the bottom of the page.";
  const actions = document.createElement("div");
  actions.className = "cookie-consent-actions";
  actions.append(consentButton("Accept", Consent.ACCEPTED), consentButton("Reject", Consent.REJECTED));
  banner.append(message, actions);
  document.body.appendChild(banner);
}

function bindConsentSettings() {
  document.querySelectorAll(CONSENT_SETTINGS_SELECTOR).forEach((link) =>
    link.addEventListener("click", (event) => {
      event.preventDefault();
      showBanner();
    })
  );
}

bindConsentSettings();
const consent = storedConsent();
if (consent) applyConsent(consent);
else showBanner();
