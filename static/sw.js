self.addEventListener("install", function(event) {
    console.log("Service Worker yüklendi.");
});

self.addEventListener("fetch", function(event) {
    event.respondWith(fetch(event.request));
});