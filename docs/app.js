"use strict";

const byId = id => document.getElementById(id);
const canvas = byId("canvas");
const context = canvas.getContext("2d");
const threshold = byId("threshold");
const mode = byId("mode");
const progress = byId("progress");
const detectButton = byId("detect");
let current = null;
let predictions = null;
let generation = 0;
let worker = null;
let running = false;

function draw(boxes = []) {
  if (!current) return;
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(current, 0, 0, canvas.width, canvas.height);
  if (!byId("overlay").checked) return;
  const unit = Math.max(14, Math.round(Math.max(canvas.width, canvas.height) / 42));
  context.font = "bold " + unit + "px sans-serif";
  context.lineWidth = Math.max(2, unit / 6);
  boxes.forEach(({x, y, w, h, score}, index) => {
    context.strokeStyle = context.fillStyle = "#cafa63";
    context.strokeRect(x, y, w, h);
    const label = (index + 1) + " · " + Math.round(score * 100) + "%";
    const tagWidth = context.measureText(label).width + 12;
    const tagX = Math.max(0, Math.min(x, canvas.width - tagWidth));
    const tagY = Math.max(unit + 9, y);
    context.fillRect(tagX, tagY - unit - 9, tagWidth, unit + 9);
    context.fillStyle = "#10201c";
    context.fillText(label, tagX + 6, tagY - 5);
  });
}

function intersection(a, b) {
  const width = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const height = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  return width * height;
}

function isDuplicate(a, b) {
  const shared = intersection(a, b);
  return shared / (a.w * a.h + b.w * b.h - shared) > 0.5;
}

function isFragment(crop, full) {
  const area = crop.w * crop.h;
  const ratio = area / (full.w * full.h);
  return ratio >= 0.25 && ratio < 0.8 && intersection(crop, full) / area > 0.88;
}

function showResults() {
  byId("percent").textContent = threshold.value + "%";
  if (!predictions) { draw(); return; }
  const visible = predictions.filter(box => box.score >= Number(threshold.value) / 100);
  const full = visible.filter(box => !box.tiled);
  const boxes = [];
  for (const box of visible) {
    if (box.tiled && full.some(other => other.name === box.name && isFragment(box, other))) continue;
    if (boxes.some(other => other.name === box.name && isDuplicate(box, other))) continue;
    boxes.push(box);
    if (boxes.length === 50) break;
  }
  draw(boxes);
  byId("count").textContent = String(boxes.length);
  byId("status").textContent = boxes.length ? "Объекты выше выбранного порога." : "При этом пороге объекты не найдены.";
  byId("labels").replaceChildren(...boxes.map((box, index) => {
    const row = document.createElement("li");
    const number = document.createElement("span");
    const name = document.createElement("span");
    const score = document.createElement("b");
    number.className = "result-index";
    number.textContent = index + 1;
    name.textContent = box.name.toLowerCase() === "gun" ? "Огнестрельное оружие" : box.name;
    score.textContent = Math.round(box.score * 100) + "%";
    row.append(number, name, score);
    return row;
  }));
}

function resetResult(status) {
  predictions = null;
  byId("status").textContent = status;
  byId("labels").replaceChildren();
  byId("count").textContent = "";
  draw();
}

function setRunning(value) {
  running = value;
  detectButton.disabled = running || !current;
  detectButton.textContent = running ? "Выполняется анализ…" : "Запустить детекцию";
  progress.hidden = !running;
  if (running) progress.removeAttribute("value");
}

async function selectPhoto(file, runAnalysis = false) {
  const token = ++generation;
  if (running && worker) {
    worker.terminate();
    worker = null;
  }
  current = null;
  canvas.width = canvas.height = 1;
  setRunning(false);
  byId("filename").textContent = file ? file.name : "Демонстрационное фото";
  byId("dimensions").textContent = "";
  resetResult("Открываем фото…");
  let url;
  try {
    if (file && (file.size > 15 * 1024 * 1024 || !["image/jpeg", "image/png", "image/webp"].includes(file.type))) {
      throw new Error("Выберите JPG, PNG или WebP размером до 15 МБ.");
    }
    const photo = new Image();
    photo.src = file ? (url = URL.createObjectURL(file)) : "example.jpg?v=3";
    await photo.decode();
    if (token !== generation) return;
    if (photo.naturalWidth * photo.naturalHeight > 40000000) throw new Error("Выберите фото до 40 мегапикселей.");
    const scale = Math.min(1, 1800 / Math.max(photo.naturalWidth, photo.naturalHeight));
    canvas.width = Math.max(1, Math.round(photo.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(photo.naturalHeight * scale));
    current = photo;
    byId("dimensions").textContent = photo.naturalWidth + " × " + photo.naturalHeight;
    resetResult("Фото готово к проверке.");
    setRunning(false);
    if (runAnalysis) detect();
  } catch (error) {
    if (token === generation) {
      resetResult(error.name === "EncodingError" ? "Не удалось прочитать изображение." : error.message);
    }
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
}

function showError(error) {
  resetResult("Ошибка детекции. Проверьте загрузку файлов модели и обновите браузер.");
  setRunning(false);
  console.error(error);
}

function getWorker() {
  if (!worker) {
    const detector = new Worker("detector-worker.js?v=3");
    worker = detector;
    detector.onmessage = ({data}) => {
      if (data.request !== generation) return;
      if (data.error) {
        showError(data.error);
      } else if (data.predictions) {
        setRunning(false);
        predictions = data.predictions;
        showResults();
      } else {
        progress.max = data.total;
        progress.value = data.progress;
      }
    };
    detector.onerror = event => {
      if (worker !== detector) return;
      detector.terminate();
      worker = null;
      showError(event.message);
    };
  }
  return worker;
}

async function detect() {
  if (running || !current) return;
  const token = ++generation;
  const width = canvas.width, height = canvas.height;
  setRunning(true);
  resetResult("Модель обрабатывает изображение…");
  try {
    const photo = await createImageBitmap(current, {resizeWidth: width, resizeHeight: height, resizeQuality: "high"});
    if (token !== generation) { photo.close(); return; }
    try {
      getWorker().postMessage({request: token, photo, width, height, detailed: mode.value === "detail"}, [photo]);
    } catch (error) {
      photo.close();
      throw error;
    }
  } catch (error) {
    if (token === generation) showError(error);
  }
}

byId("file").onchange = event => {
  const file = event.target.files[0];
  if (file) selectPhoto(file);
  event.target.value = "";
};
byId("example").onclick = () => selectPhoto(null, true);
detectButton.onclick = detect;
byId("overlay").onchange = showResults;
threshold.oninput = showResults;
mode.onchange = () => {
  byId("mode-hint").textContent = mode.value === "detail" ?
    "Проверяет фото целиком и по фрагментам." : "Проверяет фото целиком за один проход.";
  if (!current) return;
  if (running) {
    ++generation;
    if (worker) worker.terminate();
    worker = null;
    setRunning(false);
  }
  resetResult("Фото готово к проверке.");
};
const drop = byId("drop");
drop.ondragover = event => { event.preventDefault(); drop.classList.add("drag"); };
drop.ondragleave = () => drop.classList.remove("drag");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("drag");
  if (event.dataTransfer.files[0]) selectPhoto(event.dataTransfer.files[0]);
};
selectPhoto(null, true);
