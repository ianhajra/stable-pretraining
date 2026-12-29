/* Keep badge labels readable when a third-party badge host is unavailable. */
document.addEventListener("DOMContentLoaded", () => {
  for (const image of document.querySelectorAll(".typography img")) {
    if (!image.alt || !/badge|shields\.io/.test(image.src)) continue;
    const fallback = () => {
      if (!image.isConnected) return;
      const label = document.createElement("span");
      label.className = "site-badge";
      label.textContent = image.alt;
      image.replaceWith(label);
    };
    image.addEventListener("error", fallback, { once: true });
    if (image.complete && image.naturalWidth === 0) fallback();
  }
});
