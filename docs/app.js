"use strict";

const byId = (id) => document.getElementById(id);
const canvas = byId("canvas");
const context = canvas.getContext("2d");
const threshold = byId("threshold");
let current = null;
let predictions = null;
let generation = 0;
let enginePromise = null;

async function engine() {
  if (!enginePromise) {
    enginePromise = (async () => {
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = new URL("vendor/", document.baseURI).href;
      const response = await fetch("model/model.json");
      if (!response.ok) throw new Error("Не удалось загрузить описание модели.");
      const config = await response.json();
      const session = await ort.InferenceSession.create("model/model.onnx", {executionProviders:["wasm"]});
      return {session, ...config};
    })().catch(error => { enginePromise = null; throw error; });
  }
  return enginePromise;
}

function draw(boxes = []) {
  if (!current) return;
  context.drawImage(current, 0, 0, canvas.width, canvas.height);
  if (!byId("overlay").checked) return;
  const unit = Math.max(12, Math.round(Math.max(canvas.width, canvas.height) / 42));
  context.font = "bold " + unit + "px sans-serif";
  context.lineWidth = Math.max(2, unit / 6);
  for (const {x, y, w, h, name, score} of boxes) {
    context.strokeStyle = context.fillStyle = "#cafa63";
    context.strokeRect(x, y, w, h);
    const text = name + " " + Math.round(score * 100) + "%";
    const tw = context.measureText(text).width + 8;
    const tx = Math.max(0, Math.min(x, canvas.width - tw));
    const ty = Math.max(unit + 7, y);
    context.fillRect(tx, ty - unit - 7, tw, unit + 7);
    context.fillStyle = "#10201c";
    context.fillText(text, tx + 4, ty - 4);
  }
}

function iou(a, b) {
  const width = Math.max(0, Math.min(a.x+a.w,b.x+b.w)-Math.max(a.x,b.x));
  const height = Math.max(0, Math.min(a.y+a.h,b.y+b.h)-Math.max(a.y,b.y));
  const overlap = width * height;
  return overlap / (a.w*a.h + b.w*b.h - overlap || 1);
}

function showResults() {
  byId("percent").textContent = threshold.value + "%";
  if (!predictions) { draw(); return; }
  const boxes = [];
  for (const box of predictions) {
    if (box.score < Number(threshold.value)/100) break;
    if (boxes.some(other => other.name === box.name && iou(box, other) > 0.5)) continue;
    boxes.push(box);
    if (boxes.length === 5) break;
  }
  draw(boxes);
  byId("count").textContent = String(boxes.length);
  byId("status").textContent = boxes.length ? "Объекты выше выбранного порога" : "При этом пороге объекты не найдены.";
  byId("labels").replaceChildren(...boxes.map(box => {
    const row = document.createElement("li"), score = document.createElement("b");
    score.textContent = Math.round(box.score * 100) + "%";
    row.append(box.name, score);
    return row;
  }));
}

async function selectPhoto(file) {
  const token = ++generation;
  current = null;
  predictions = null;
  canvas.width = canvas.height = 1;
  byId("detect").disabled = true;
  byId("filename").textContent = file ? file.name : "Демонстрационное фото";
  byId("dimensions").textContent = byId("count").textContent = "";
  byId("labels").replaceChildren();
  byId("status").textContent = "Открываем фото…";
  let url;
  try {
    if (file && (file.size > 15*1024*1024 || !["image/jpeg","image/png","image/webp"].includes(file.type)))
      throw new Error("Выберите JPG, PNG или WebP размером до 15 МБ.");
    const photo = new Image();
    photo.src = file ? (url = URL.createObjectURL(file)) : "example.jpg";
    await photo.decode();
    if (token !== generation) return;
    if (photo.naturalWidth * photo.naturalHeight > 40000000) throw new Error("Выберите фото до 40 мегапикселей.");
    const scale = Math.min(1, 1800/Math.max(photo.naturalWidth,photo.naturalHeight));
    canvas.width = Math.max(1, Math.round(photo.naturalWidth*scale));
    canvas.height = Math.max(1, Math.round(photo.naturalHeight*scale));
    current = photo;
    draw();
    byId("dimensions").textContent = photo.naturalWidth + " × " + photo.naturalHeight;
    byId("status").textContent = "Фото готово к проверке.";
    byId("detect").disabled = false;
  } catch (error) {
    if (token === generation) byId("status").textContent = error.name === "EncodingError" ? "Не удалось прочитать изображение." : error.message;
  } finally { if (url) URL.revokeObjectURL(url); }
}

async function detect() {
  const token = generation;
  byId("detect").disabled = true;
  byId("status").textContent = "Модель обрабатывает изображение…";
  let tensor, outputs;
  try {
    const {session, size, classes} = await engine();
    if (token !== generation) return;
    const input = document.createElement("canvas");
    input.width = input.height = size;
    const ctx = input.getContext("2d", {willReadFrequently:true});
    const scale = Math.min(size/canvas.width, size/canvas.height);
    const w = Math.max(1,Math.round(canvas.width*scale)), h = Math.max(1,Math.round(canvas.height*scale));
    const dx = Math.floor((size-w)/2), dy = Math.floor((size-h)/2);
    ctx.fillStyle = "#727272";
    ctx.fillRect(0,0,size,size);
    ctx.drawImage(current,dx,dy,w,h);
    const rgba = ctx.getImageData(0,0,size,size).data;
    const area = size*size, rgb = new Float32Array(3*area);
    for (let i=0; i<area; i++) {
      for (let c=0; c<3; c++) rgb[c*area+i] = rgba[i*4+c]/255;
    }
    tensor = new ort.Tensor("float32",rgb,[1,3,size,size]);
    outputs = await session.run({[session.inputNames[0]]:tensor});
    if (token !== generation) return;
    const {dims,data} = outputs[session.outputNames[0]];
    if (dims.length !== 3 || dims[1] !== 4 + classes.length) throw new Error("Формат выхода модели несовместим.");
    const n = dims[2], candidates = [];
    for (let i=0; i<n; i++) {
      let best = 0;
      for (let c=1; c<classes.length; c++) if (data[(4+c)*n+i] > data[(4+best)*n+i]) best=c;
      const score=data[(4+best)*n+i];
      if (score < 0.05) continue;
      const bw=data[2*n+i], bh=data[3*n+i];
      const x=Math.max(0,(data[i]-bw/2-dx)*canvas.width/w);
      const y=Math.max(0,(data[n+i]-bh/2-dy)*canvas.height/h);
      const right=Math.min(canvas.width,(data[i]+bw/2-dx)*canvas.width/w);
      const bottom=Math.min(canvas.height,(data[n+i]+bh/2-dy)*canvas.height/h);
      if (right>x && bottom>y) candidates.push({x,y,w:right-x,h:bottom-y,name:classes[best],score});
    }
    predictions = candidates.sort((a,b)=>b.score-a.score);
    showResults();
  } catch (error) {
    if (token === generation) {
      predictions=null; draw(); byId("labels").replaceChildren(); byId("count").textContent="";
      byId("status").textContent = "Ошибка детекции. Проверьте загрузку файлов модели и обновите браузер.";
      console.error(error);
    }
  } finally {
    tensor?.dispose();
    if (outputs) Object.values(outputs).forEach(output=>output.dispose());
    if (token === generation) byId("detect").disabled = false;
  }
}

byId("file").onchange = e => { const file=e.target.files[0]; if(file) selectPhoto(file); e.target.value=""; };
byId("example").onclick = () => selectPhoto(null);
byId("detect").onclick = detect;
byId("overlay").onchange = showResults;
threshold.oninput = showResults;
const drop = byId("drop");
drop.ondragover = e => { e.preventDefault(); drop.classList.add("drag"); };
drop.ondragleave = () => drop.classList.remove("drag");
drop.ondrop = e => { e.preventDefault(); drop.classList.remove("drag"); if(e.dataTransfer.files[0]) selectPhoto(e.dataTransfer.files[0]); };
selectPhoto(null);
