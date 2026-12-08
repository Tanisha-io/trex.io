(function () {
  const PDFJS_SRC = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
  const PDFJS_WORKER = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";

  const viewer = document.createElement("div");
  viewer.className = "viewer";
  viewer.hidden = true;
  viewer.innerHTML =
    '<div class="viewer-backdrop" data-close></div>' +
    '<div class="viewer-dialog" role="dialog" aria-modal="true" aria-labelledby="viewer-title">' +
    '<header class="viewer-bar">' +
    '<h2 id="viewer-title">Document</h2>' +
    '<button type="button" class="viewer-close" data-close>Close</button>' +
    "</header>" +
    '<div class="viewer-pages" id="viewer-pages"></div>' +
    "</div>";
  document.body.appendChild(viewer);

  const pages = viewer.querySelector("#viewer-pages");
  const title = viewer.querySelector("#viewer-title");
  const closeButton = viewer.querySelector(".viewer-close");
  let lastFocus = null;
  let session = 0;
  let currentPdf = null;
  let pageObserver = null;
  let pdfjsPromise = null;

  function loadPdfJs() {
    if (window.pdfjsLib) {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS_WORKER;
      return Promise.resolve(window.pdfjsLib);
    }
    if (!pdfjsPromise) {
      pdfjsPromise = new Promise(function (resolve, reject) {
        const script = document.createElement("script");
        script.src = PDFJS_SRC;
        script.async = true;
        script.onload = function () {
          if (!window.pdfjsLib) {
            pdfjsPromise = null;
            reject(new Error("PDF viewer failed to load"));
            return;
          }
          window.pdfjsLib.GlobalWorkerOptions.workerSrc = PDFJS_WORKER;
          resolve(window.pdfjsLib);
        };
        script.onerror = function () {
          pdfjsPromise = null;
          reject(new Error("PDF viewer failed to load"));
        };
        document.head.appendChild(script);
      });
    }
    return pdfjsPromise;
  }

  function resetDocument() {
    if (pageObserver) {
      pageObserver.disconnect();
      pageObserver = null;
    }
    if (currentPdf) {
      currentPdf.destroy().catch(function () {});
      currentPdf = null;
    }
    pages.replaceChildren();
  }

  function showStatus(message) {
    pages.replaceChildren();
    const status = document.createElement("p");
    status.className = "viewer-status";
    status.textContent = message;
    pages.appendChild(status);
  }

  function safeHttpUrl(url) {
    if (!url) return "";
    try {
      const parsed = new URL(url, window.location.href);
      if (parsed.protocol === "http:" || parsed.protocol === "https:" || parsed.protocol === "mailto:") {
        return parsed.href;
      }
    } catch (error) {
      return "";
    }
    return "";
  }

  function linkBox(cssViewport, ann) {
    if (!ann || !ann.rect) return null;
    const rect = cssViewport.convertToViewportRectangle(ann.rect);
    const box = {
      left: Math.min(rect[0], rect[2]),
      top: Math.min(rect[1], rect[3]),
      width: Math.abs(rect[0] - rect[2]),
      height: Math.abs(rect[1] - rect[3])
    };
    if (box.width < 2 || box.height < 2) return null;
    return box;
  }

  function destinationPage(pdf, dest) {
    const explicit = typeof dest === "string" ? pdf.getDestination(dest) : Promise.resolve(dest);
    return explicit
      .then(function (target) {
        if (!target || !target.length) return 0;
        const ref = target[0];
        if (ref && typeof ref === "object") {
          return pdf.getPageIndex(ref).then(function (index) {
            return index + 1;
          });
        }
        return Number.isInteger(ref) ? ref + 1 : 0;
      })
      .catch(function () {
        return 0;
      });
  }

  function appendExternalLink(layer, url, box) {
    const padX = 4;
    const padY = 3;
    const link = document.createElement("a");
    link.className = "viewer-link";
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.title = url;
    link.setAttribute("aria-label", "Open " + url);
    link.style.left = Math.max(0, box.left - padX) + "px";
    link.style.top = Math.max(0, box.top - padY) + "px";
    link.style.width = box.width + padX * 2 + "px";
    link.style.height = Math.max(box.height, 14) + padY * 2 + "px";
    // Keep trex.io open; browser opens the real URL in a new tab.
    link.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    layer.appendChild(link);
  }

  function addLinkLayer(pdf, page, holder, cssViewport, token) {
    return page.getAnnotations({ intent: "display" }).then(function (annotations) {
      if (token !== session) return;
      const jobs = annotations.map(function (ann) {
        const isLink = ann && (ann.subtype === "Link" || ann.annotationType === 2);
        const box = isLink ? linkBox(cssViewport, ann) : null;
        if (!box) return Promise.resolve(null);
        const url = safeHttpUrl(ann.url || ann.unsafeUrl || "");
        if (url) return Promise.resolve({ box: box, url: url, page: 0 });
        if (!ann.dest) return Promise.resolve(null);
        return destinationPage(pdf, ann.dest).then(function (pageNumber) {
          return pageNumber ? { box: box, url: "", page: pageNumber } : null;
        });
      });
      return Promise.all(jobs).then(function (items) {
        if (token !== session) return;
        const layer = document.createElement("div");
        layer.className = "viewer-links";
        items.forEach(function (item) {
          if (!item) return;
          if (item.url) {
            appendExternalLink(layer, item.url, item.box);
            return;
          }
          const link = document.createElement("a");
          link.className = "viewer-link";
          link.href = "#page-" + item.page;
          link.title = "Page " + item.page;
          link.style.left = item.box.left + "px";
          link.style.top = item.box.top + "px";
          link.style.width = item.box.width + "px";
          link.style.height = item.box.height + "px";
          link.addEventListener("click", function (event) {
            event.preventDefault();
            event.stopPropagation();
            const target = pages.querySelector('.viewer-page[data-page="' + item.page + '"]');
            if (target) target.scrollIntoView({ block: "start" });
          });
          layer.appendChild(link);
        });
        if (layer.childNodes.length) holder.appendChild(layer);
      });
    });
  }

  function paintPage(pdf, pageNumber, holder, token) {
    return pdf.getPage(pageNumber).then(function (page) {
      if (token !== session) return;
      const unscaled = page.getViewport({ scale: 1 });
      const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      const cssWidth = Math.max(holder.clientWidth || 0, 280);
      const cssScale = cssWidth / unscaled.width;
      const cssViewport = page.getViewport({ scale: cssScale });
      const viewport = page.getViewport({ scale: cssScale * pixelRatio });
      const canvas = document.createElement("canvas");
      canvas.width = Math.floor(viewport.width);
      canvas.height = Math.floor(viewport.height);
      holder.style.aspectRatio = unscaled.width + " / " + unscaled.height;
      holder.replaceChildren(canvas);
      return page
        .render({
          canvasContext: canvas.getContext("2d"),
          viewport: viewport
        })
        .promise.then(function () {
          return addLinkLayer(pdf, page, holder, cssViewport, token);
        });
    });
  }

  function showDocument(pdf, token) {
    pages.replaceChildren();
    pageObserver = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (!entry.isIntersecting || token !== session) return;
          const holder = entry.target;
          if (holder.dataset.rendered === "1") return;
          holder.dataset.rendered = "1";
          pageObserver.unobserve(holder);
          paintPage(pdf, Number(holder.dataset.page), holder, token).catch(function () {
            if (token !== session) return;
            holder.textContent = "This page could not be shown.";
          });
        });
      },
      { root: pages, rootMargin: "800px 0px" }
    );

    return pdf.getPage(1).then(function (firstPage) {
      if (token !== session) return;
      const base = firstPage.getViewport({ scale: 1 });
      for (let i = 1; i <= pdf.numPages; i += 1) {
        const holder = document.createElement("div");
        holder.className = "viewer-page";
        holder.dataset.page = String(i);
        holder.style.aspectRatio = base.width + " / " + base.height;
        pages.appendChild(holder);
        pageObserver.observe(holder);
      }
    });
  }

  function openViewer(fileUrl, label) {
    const token = ++session;
    lastFocus = document.activeElement;
    title.textContent = label || "Document";
    resetDocument();
    showStatus("Loading…");
    viewer.hidden = false;
    document.body.style.overflow = "hidden";
    closeButton.focus();

    loadPdfJs()
      .then(function (pdfjs) {
        if (token !== session) return null;
        return pdfjs.getDocument({ url: fileUrl, withCredentials: false }).promise;
      })
      .then(function (pdf) {
        if (!pdf || token !== session) {
          if (pdf) pdf.destroy().catch(function () {});
          return;
        }
        currentPdf = pdf;
        return showDocument(pdf, token);
      })
      .catch(function () {
        if (token !== session) return;
        showStatus("This document could not be opened.");
      });
  }

  function closeViewer() {
    if (viewer.hidden) return;
    session += 1;
    viewer.hidden = true;
    resetDocument();
    document.body.style.overflow = "";
    if (lastFocus && typeof lastFocus.focus === "function") lastFocus.focus();
  }

  function openDocument(fileName, titleText) {
    const raw = String(fileName || "").trim();
    if (!raw || raw.indexOf("..") !== -1 || /^[a-z][a-z0-9+.-]*:/i.test(raw)) return;
    const fileUrl = new URL(raw, window.location.href).href;
    const baseName = raw.split("/").pop() || "Document";
    openViewer(fileUrl, titleText || baseName.replace(/[_-]+/g, " ").replace(/\.pdf$/i, ""));
  }

  function openFromQuery() {
    const params = new URLSearchParams(window.location.search);
    const doc = params.get("doc");
    if (!doc) return;
    const safeName = String(doc).replace(/^.*[\\/]/, "");
    if (!/^[A-Za-z0-9._-]+$/.test(safeName)) return;
    const links = document.querySelectorAll("a[data-pdf]");
    let link = null;
    for (let i = 0; i < links.length; i += 1) {
      const pdf = links[i].getAttribute("data-pdf") || "";
      if (pdf === safeName || pdf.endsWith("/" + safeName)) {
        link = links[i];
        break;
      }
    }
    if (!link) return;
    const heading = link.querySelector("h3");
    openDocument(link.getAttribute("data-pdf"), heading ? heading.textContent.trim() : "");
  }

  document.addEventListener("click", function (event) {
    if (event.target.closest("a.viewer-link")) return;
    const link = event.target.closest("a[data-pdf]");
    if (link) {
      event.preventDefault();
      const heading = link.querySelector("h3");
      openDocument(
        link.getAttribute("data-pdf"),
        heading ? heading.textContent.trim() : "Document"
      );
      return;
    }
    if (event.target.closest("[data-close]")) closeViewer();
  });

  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") closeViewer();
  });

  pages.addEventListener("contextmenu", function (event) {
    if (event.target.closest("a.viewer-link")) return;
    event.preventDefault();
  });

  openFromQuery();
})();
