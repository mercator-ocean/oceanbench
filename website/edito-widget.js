// SPDX-FileCopyrightText: 2025 Mercator Ocean International <https://www.mercator-ocean.eu/>
//
// SPDX-License-Identifier: EUPL-1.2

const INTERCOM_APPLICATION_IDENTIFIER = "nd4ejzt6";
const INTERCOM_API_BASE_URL = "https://api-iam.intercom.io";
const INTERCOM_WIDGET_URL = `https://widget.intercom.io/widget/${INTERCOM_APPLICATION_IDENTIFIER}`;

window.intercomSettings = {
  api_base: INTERCOM_API_BASE_URL,
  app_id: INTERCOM_APPLICATION_IDENTIFIER,
};

function loadIntercomWidget() {
  const script = document.createElement("script");
  script.async = true;
  script.src = INTERCOM_WIDGET_URL;
  document.head.appendChild(script);
}

function installIntercomWidget() {
  if (typeof window.Intercom === "function") {
    window.Intercom("boot", window.intercomSettings);
    return;
  }
  const intercom = (...args) => intercom.c(args);
  intercom.q = [];
  intercom.c = (args) => intercom.q.push(args);
  window.Intercom = intercom;
  if (document.readyState === "complete") loadIntercomWidget();
  else window.addEventListener("load", loadIntercomWidget);
}

const INTERCOM_COOKIE_PREFIX = "intercom-";

function intercomCookieNames() {
  return document.cookie
    .split(";")
    .map((cookie) => cookie.split("=")[0].trim())
    .filter((name) => name.startsWith(INTERCOM_COOKIE_PREFIX));
}

function cookieDomains() {
  const labels = window.location.hostname.split(".");
  return labels.slice(0, -1).map((_, index) => labels.slice(index).join("."));
}

function deleteCookie(name) {
  const expired = `${name}=; expires=Thu, 01 Jan 1970 00:00:00 GMT; path=/`;
  document.cookie = expired;
  cookieDomains().forEach((domain) => (document.cookie = `${expired}; domain=${domain}`));
}

function uninstallIntercomWidget() {
  if (typeof window.Intercom === "function") window.Intercom("shutdown");
  intercomCookieNames().forEach(deleteCookie);
}
