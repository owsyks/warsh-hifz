const V = "warsh-v3";
const CORE = [
  "./",
  "index.html",
  "mel.js",
  "verifier.js",
  "engine.js",
  "manifest.webmanifest",
  "icon.svg",
  "icon-192.png",
  "icon-512.png"
];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(V).then((c) => c.addAll(CORE)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(
    caches.keys()
      .then((ks) => Promise.all(ks.filter((k) => k !== V && k !== "warsh-acoustic-model-v1").map((k) => caches.delete(k))))
      .then(() => clients.claim())
  );
});

self.addEventListener("fetch", (e) => {
  const r = e.request;
  if (r.method !== "GET") return;
  const u = new URL(r.url);
  if (u.origin === location.origin) {
    // Cache-first for immutable surah phonetic data, network-first for app shell
    if (u.pathname.includes("/data/")) {
      e.respondWith(
        caches.match(r).then((m) => m || fetch(r).then((x) => {
          if (x.ok) { const c = x.clone(); caches.open(V).then((ch) => ch.put(r, c)); }
          return x;
        }))
      );
    } else {
      e.respondWith(
        fetch(r).then((x) => {
          if (x.ok) { const c = x.clone(); caches.open(V).then((ch) => ch.put(r, c)); }
          return x;
        }).catch(() => caches.match(r))
      );
    }
  }
});
