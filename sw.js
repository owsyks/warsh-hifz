const V="warsh-v1",CORE=["./","index.html","manifest.webmanifest","icon.svg","icon-192.png","icon-512.png"];
const DATA="https://raw.githubusercontent.com/owsyks/warsh-hifz/main/warsh.json";
self.addEventListener("install",e=>{e.waitUntil(caches.open(V).then(c=>Promise.all([c.addAll(CORE),c.add(DATA)])).then(()=>self.skipWaiting()))});
self.addEventListener("activate",e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x!==V).map(x=>caches.delete(x)))).then(()=>clients.claim()))});
self.addEventListener("fetch",e=>{
  const r=e.request; if(r.method!=="GET")return;
  const u=new URL(r.url);
  if(u.origin===location.origin||r.url===DATA||u.host.includes("fonts.g")){
    // network-first for the page, cache-first for data/fonts
    const first=u.origin===location.origin?"net":"cache";
    e.respondWith(first==="net"
      ? fetch(r).then(x=>{const c=x.clone();caches.open(V).then(ch=>ch.put(r,c));return x}).catch(()=>caches.match(r))
      : caches.match(r).then(m=>m||fetch(r).then(x=>{const c=x.clone();caches.open(V).then(ch=>ch.put(r,c));return x})));
  }
});
