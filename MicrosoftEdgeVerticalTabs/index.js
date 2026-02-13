const btnPrepare = document.getElementById("btnPrepare");
const btnStart = document.getElementById("btnStart");
const previewCanvas = document.getElementById("previewCanvas");
const ctx = previewCanvas.getContext("2d", { willReadFrequently: true });

// === ↓↓↓ SETTINGS ↓↓↓ ===
const PLAY_SPEED = 1.0;
const BRAILLE_WIDTH = 100;
const TAB_COUNT = 20;
const PIXEL_WIDTH = BRAILLE_WIDTH * 2;
const PIXEL_HEIGHT = TAB_COUNT * 4;
// === ↑↑↑ SETTINGS ↑↑↑ ===

const video = document.createElement("video");
video.muted = true;
video.playsInline = true;
video.preload = "auto";
video.loop = false;

let tabWindows = [];
let animationId = null;

video.onloadedmetadata = () => {
  previewCanvas.width = PIXEL_WIDTH;
  previewCanvas.height = PIXEL_HEIGHT;
};

video.src = "badapple.webm";

// Map 8 bits to Braille character
const getBraille = (bits, x) => {
  // bits order in input (array of 8 bools):
  // 0 3
  // 1 4
  // 2 5
  // 6 7
  // Braille offset mapping:
  // 1 4
  // 2 5
  // 3 6
  // 7 8
  let offset = 0;
  if (bits[0]) offset |= 1 << 0;
  if (bits[1]) offset |= 1 << 1;
  if (bits[2]) offset |= 1 << 2;
  if (bits[3]) offset |= 1 << 3;
  if (bits[4]) offset |= 1 << 4;
  if (bits[5]) offset |= 1 << 5;
  if (bits[6]) offset |= 1 << 6;
  if (bits[7]) offset |= 1 << 7;

  const SPACE_MODE = "MIX_4_3_HAIR"; // Fixed spacing mode
  if (offset === 0) {
    const val = SPACE_MODE;
    if (val.startsWith("MIX_")) {
      // Format: MIX_interval_count_type
      // Example: MIX_4_3_HAIR -> Insert on 3 out of 4 chars
      const parts = val.split("_");
      const interval = parseInt(parts[1]);
      const count = parseInt(parts[2]);

      // Use modulus to determine if we should add the extra space
      if (x % interval < count) {
        return "\u2800\u200A"; // Braille + Hair Space
      } else {
        return "\u2800"; // Just Braille
      }
    }
    return val;
  }
  return String.fromCharCode(0x2800 + offset);
};

btnPrepare.addEventListener("click", () => {
  // Close existing if alive
  tabWindows.forEach((win) => {
    if (win && !win.closed) win.close();
  });
  tabWindows = [];

  for (let i = 0; i < TAB_COUNT; i++) {
    // Giving a unique name like 'bad_apple_tab_i' ensures separate windows/tabs
    const win = window.open("about:blank", `bad_apple_tab_${i}`);
    if (win) {
      win.document.write(
        "<html><head><title>Tab Ready</title></head><body></body></html>",
      );
      // Revert to push to match standard top-to-bottom tab creation order
      tabWindows.push(win);
    } else {
      alert(
        `Failed to open tab ${i + 1}. Please enable pop-ups in browser settings.`,
      );
      break;
    }
  }

  if (tabWindows.length > 0) {
    btnStart.disabled = false;
    window.focus();
  }
});

function processFrame() {
  if (video.paused || video.ended) {
    animationId = null;
    return;
  }

  // Draw video to canvas
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, PIXEL_WIDTH, PIXEL_HEIGHT);
  ctx.drawImage(video, 0, 0, PIXEL_WIDTH, PIXEL_HEIGHT);

  let imageData;
  try {
    imageData = ctx.getImageData(0, 0, PIXEL_WIDTH, PIXEL_HEIGHT);
  } catch (e) {
    video.pause();
    return;
  }
  const data = imageData.data;

  // Process rows for each tab
  for (let t = 0; t < tabWindows.length; t++) {
    if (tabWindows[t].closed) continue;

    let rowTitle = "";
    const startY = t * 4;

    for (let x = 0; x < BRAILLE_WIDTH; x++) {
      const startX = x * 2;
      const bits = new Array(8).fill(false);

      for (let dy = 0; dy < 4; dy++) {
        for (let dx = 0; dx < 2; dx++) {
          const px = startX + dx;
          const py = startY + dy;
          const idx = (py * PIXEL_WIDTH + px) * 4;

          const r = data[idx];
          const g = data[idx + 1];
          const b = data[idx + 2];
          const brightness = (r + g + b) / 3;

          // Threshold adjusted to 60 for better detection
          if (brightness > 60) {
            let finalBitIdx;
            if (dy < 3) {
              finalBitIdx = dx * 3 + dy;
            } else {
              finalBitIdx = 6 + dx;
            }
            bits[finalBitIdx] = true;
          }
        }
      }
      rowTitle += getBraille(bits, x);
    }
    // Update title only if changed
    if (tabWindows[t].document.title !== rowTitle) {
      tabWindows[t].document.title = rowTitle;
    }
  }

  animationId = requestAnimationFrame(processFrame);
}

// Ensure loop starts when video is actually playing
video.addEventListener("playing", () => {
  if (!animationId) {
    processFrame();
  }
});

btnStart.addEventListener("click", () => {
  video.playbackRate = PLAY_SPEED;
  video.muted = false;
  video
    .play()
    .then(() => {
      btnStart.disabled = true;
    })
    .catch((err) => {
      alert("Error playing video: " + err.message);
    });
});
