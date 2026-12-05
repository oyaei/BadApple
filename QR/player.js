(function () {
  "use strict";

  const { QArtSolver } = window.QArtEngine;
  const {
    brailleSizeForVersion,
    brailleArtFromRgba,
    getPayload,
    maxPrefixBytesForMode,
  } = window.BadAppleLyrics;

  const FPS = 30;
  const QUIET_ZONE = 4;

  const video = document.getElementById("sourceVideo");
  const qrCanvas = document.getElementById("qrCanvas");
  const qrCtx = qrCanvas.getContext("2d", { alpha: false });
  const srcPreviewCanvas = document.getElementById("srcPreviewCanvas");
  const srcPreviewCtx = srcPreviewCanvas.getContext("2d");

  const sampleCanvas = document.createElement("canvas");
  const sampleCtx = sampleCanvas.getContext("2d", { willReadFrequently: true });
  const aaCanvas = document.createElement("canvas");
  const aaCtx = aaCanvas.getContext("2d", { willReadFrequently: true });

  const btnPlay = document.getElementById("btnPlay");
  const btnPrev = document.getElementById("btnPrev");
  const btnNext = document.getElementById("btnNext");
  const btnSavePng = document.getElementById("btnSavePng");
  const fileInput = document.getElementById("fileInput");
  const seekBar = document.getElementById("seekBar");
  const timeLabel = document.getElementById("timeLabel");
  const speedSelect = document.getElementById("speedSelect");
  const modeSelect = document.getElementById("modeSelect");
  const versionSelect = document.getElementById("versionSelect");
  const layoutSelect = document.getElementById("layoutSelect");
  const thresholdSlider = document.getElementById("thresholdSlider");
  const thresholdVal = document.getElementById("thresholdVal");
  const invertCheck = document.getElementById("invertCheck");
  const previewCheck = document.getElementById("previewCheck");
  const previewWrap = document.getElementById("previewWrap");
  const corsBanner = document.getElementById("corsBanner");

  const payloadTextEl = document.getElementById("payloadText");
  const statMaskEl = document.getElementById("statMask");
  const statAccEl = document.getElementById("statAcc");
  const statRsEl = document.getElementById("statRs");
  const statMsEl = document.getElementById("statMs");

  let solver = null;
  let canvasW = 0;
  let canvasH = 0;
  let aaCols = 16;
  let aaRows = 6;
  let canvasBin = null;
  let imgData = null;
  let lastRenderedFrame = -1;
  let corsBlocked = false;
  let objectUrl = null;
  let rafId = null;

  function rebuildSolver() {
    const version = parseInt(versionSelect.value, 10);
    const layout = layoutSelect.value;
    const mode = modeSelect.value;
    const maxPrefix = maxPrefixBytesForMode(mode, version);
    solver = new QArtSolver(version, layout, maxPrefix);
    [canvasW, canvasH] = solver.canvasSize;
    [aaCols, aaRows] = brailleSizeForVersion(version);
    sampleCanvas.width = canvasW;
    sampleCanvas.height = canvasH;
    aaCanvas.width = aaCols * 2;
    aaCanvas.height = aaRows * 4;
    srcPreviewCanvas.width = canvasW;
    srcPreviewCanvas.height = canvasH;
    canvasBin = new Uint8Array(canvasW * canvasH);

    const totalMods = solver.n + 2 * QUIET_ZONE;
    const modPx = Math.max(6, Math.floor(760 / totalMods));
    const pxSize = totalMods * modPx;
    qrCanvas.width = pxSize;
    qrCanvas.height = pxSize;
    imgData = qrCtx.createImageData(pxSize, pxSize);
    lastRenderedFrame = -1;
  }

  function formatTime(sec) {
    const s = Math.max(0, sec);
    const m = Math.floor(s / 60);
    const rem = (s % 60).toFixed(2).padStart(5, "0");
    return `${String(m).padStart(2, "0")}:${rem}`;
  }

  function updateTimeUi() {
    const cur = video.currentTime || 0;
    const dur = Number.isFinite(video.duration) ? video.duration : 0;
    timeLabel.textContent = `${formatTime(cur)} / ${formatTime(dur)}`;
    if (dur > 0) {
      seekBar.value = String((cur / dur) * 1000);
    }
  }

  function renderQrMatrix(matrix, n) {
    const totalMods = n + 2 * QUIET_ZONE;
    const pxSize = qrCanvas.width;
    const modPx = Math.floor(pxSize / totalMods);
    const data = imgData.data;

    // Fill pure white background
    data.fill(255);

    for (let r = 0; r < n; r++) {
      const py0 = (r + QUIET_ZONE) * modPx;
      const rowOff = r * n;
      for (let c = 0; c < n; c++) {
        if (matrix[rowOff + c] === 1) {
          const px0 = (c + QUIET_ZONE) * modPx;
          for (let dy = 0; dy < modPx; dy++) {
            let p = ((py0 + dy) * pxSize + px0) * 4;
            for (let dx = 0; dx < modPx; dx++) {
              data[p] = 0;
              data[p + 1] = 0;
              data[p + 2] = 0;
              data[p + 3] = 255;
              p += 4;
            }
          }
        }
      }
    }
    qrCtx.putImageData(imgData, 0, 0);
  }

  function renderCurrentFrame(force = false) {
    if (!solver || video.readyState < 2) return;

    const timeSec = video.currentTime || 0;
    const frameIdx = Math.max(0, Math.round(timeSec * FPS));
    if (!force && frameIdx === lastRenderedFrame) {
      return;
    }

    let rgba;
    try {
      sampleCtx.drawImage(video, 0, 0, canvasW, canvasH);
      rgba = sampleCtx.getImageData(0, 0, canvasW, canvasH).data;
      if (corsBlocked) {
        corsBlocked = false;
        corsBanner.classList.remove("visible");
      }
    } catch (err) {
      if (!corsBlocked) {
        corsBlocked = true;
        corsBanner.classList.add("visible");
        video.pause();
        btnPlay.textContent = "▶ Play";
      }
      return;
    }

    if (previewCheck.checked) {
      srcPreviewCtx.imageSmoothingEnabled = false;
      srcPreviewCtx.drawImage(video, 0, 0, canvasW, canvasH);
    }

    const thresh = parseInt(thresholdSlider.value, 10);
    const invert = invertCheck.checked;
    let edgeSum = 0;
    let edgeCount = 0;
    for (let r = 0; r < canvasH; r++) {
      for (let c = 0; c < canvasW; c++) {
        const i = r * canvasW + c;
        const p = i * 4;
        const luma = 0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2];
        let bit = luma < thresh ? 1 : 0;
        if (invert) bit ^= 1;
        canvasBin[i] = bit;
        if (r === 0 || r === canvasH - 1 || c === 0 || c === canvasW - 1) {
          edgeSum += luma;
          edgeCount++;
        }
      }
    }
    let borderPol = edgeCount > 0 && edgeSum / edgeCount < thresh ? 1 : 0;
    if (invert) borderPol ^= 1;

    const mode = modeSelect.value;
    let asciiArt = "";
    if (mode === "lyrics_aa") {
      aaCtx.drawImage(video, 0, 0, aaCols * 2, aaRows * 4);
      const aaRgba = aaCtx.getImageData(0, 0, aaCols * 2, aaRows * 4).data;
      asciiArt = brailleArtFromRgba(aaRgba, aaCols, aaRows, thresh, invert);
    }
    const payload = getPayload(frameIdx, timeSec, mode, asciiArt);
    const t0 = performance.now();
    const res = solver.solve(canvasBin, payload, borderPol, true);
    const dt = performance.now() - t0;

    renderQrMatrix(res.matrix, res.n);
    lastRenderedFrame = frameIdx;

    payloadTextEl.textContent = res.payload;
    statMaskEl.textContent = `Mask ${res.maskId} (V${solver.version}-L)`;
    statAccEl.textContent = `${(res.canvasAccuracy * 100).toFixed(1)}% (${canvasW}×${canvasH})`;
    statRsEl.textContent = res.rsValid ? "0 Errors (Valid)" : "RS Error!";
    statRsEl.style.color = res.rsValid ? "var(--ok)" : "var(--accent)";
    statMsEl.textContent = `${dt.toFixed(2)} ms`;
    updateTimeUi();
  }

  function loop() {
    renderCurrentFrame(false);
    if (!video.paused && !video.ended) {
      rafId = requestAnimationFrame(loop);
    } else {
      rafId = null;
    }
  }

  function startLoop() {
    if (rafId === null) {
      rafId = requestAnimationFrame(loop);
    }
  }

  function togglePlay() {
    if (video.paused || video.ended) {
      video.play().then(() => {
        btnPlay.textContent = "⏸ Pause";
        startLoop();
      }).catch(() => {});
    } else {
      video.pause();
      btnPlay.textContent = "▶ Play";
    }
  }

  function stepFrame(delta) {
    video.pause();
    btnPlay.textContent = "▶ Play";
    const dur = Number.isFinite(video.duration) ? video.duration : 220;
    video.currentTime = Math.max(0, Math.min(dur, (video.currentTime || 0) + delta / FPS));
  }

  btnPlay.addEventListener("click", togglePlay);
  btnPrev.addEventListener("click", () => stepFrame(-1));
  btnNext.addEventListener("click", () => stepFrame(1));

  btnSavePng.addEventListener("click", () => {
    const link = document.createElement("a");
    const frameIdx = Math.max(0, Math.round((video.currentTime || 0) * FPS));
    link.download = `badapple_qr_${String(frameIdx).padStart(5, "0")}.png`;
    link.href = qrCanvas.toDataURL("image/png");
    link.click();
  });

  fileInput.addEventListener("change", (ev) => {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    video.src = objectUrl;
    video.load();
  });

  seekBar.addEventListener("input", () => {
    if (!Number.isFinite(video.duration)) return;
    video.currentTime = (parseFloat(seekBar.value) / 1000) * video.duration;
    updateTimeUi();
  });

  speedSelect.addEventListener("change", () => {
    video.playbackRate = parseFloat(speedSelect.value);
  });

  for (const el of [modeSelect, versionSelect, layoutSelect]) {
    el.addEventListener("change", () => {
      rebuildSolver();
      renderCurrentFrame(true);
    });
  }

  thresholdSlider.addEventListener("input", () => {
    thresholdVal.textContent = thresholdSlider.value;
    renderCurrentFrame(true);
  });

  invertCheck.addEventListener("change", () => renderCurrentFrame(true));
  previewCheck.addEventListener("change", () => {
    previewWrap.classList.toggle("visible", previewCheck.checked);
    renderCurrentFrame(true);
  });

  video.addEventListener("loadeddata", () => {
    btnPlay.disabled = false;
    btnPrev.disabled = false;
    btnNext.disabled = false;
    btnSavePng.disabled = false;
    video.playbackRate = parseFloat(speedSelect.value);
    renderCurrentFrame(true);
  });

  video.addEventListener("seeked", () => renderCurrentFrame(true));
  video.addEventListener("ended", () => {
    btnPlay.textContent = "▶ Play";
  });

  video.addEventListener("error", () => {
    corsBanner.classList.add("visible");
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT")) {
      return;
    }
    if (ev.code === "Space") {
      ev.preventDefault();
      if (!btnPlay.disabled) togglePlay();
    } else if (ev.code === "ArrowLeft") {
      ev.preventDefault();
      if (!btnPrev.disabled) stepFrame(-1);
    } else if (ev.code === "ArrowRight") {
      ev.preventDefault();
      if (!btnNext.disabled) stepFrame(1);
    }
  });

  // Init
  rebuildSolver();
  video.src = "../badapple.webm";
  video.load();
})();
