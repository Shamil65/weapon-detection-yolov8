"use strict";

importScripts("vendor/ort.wasm.min.js");
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("vendor/", self.location.href).href;

let loading;

function getEngine() {
  if (!loading) {
    loading = (async () => {
      const response = await fetch("model/model.json?v=3");
      if (!response.ok) throw new Error("Описание модели недоступно");
      const {size, classes} = await response.json();
      const session = await ort.InferenceSession.create("model/model.onnx?v=3", {
        executionProviders: ["wasm"],
      });
      return {session, size, classes};
    })().catch(error => {
      loading = null;
      throw error;
    });
  }
  return loading;
}

function regions(width, height, detailed) {
  const frames = [{x: 0, y: 0, w: width, h: height}];
  if (!detailed || Math.min(width, height) < 32) return frames;
  const w = Math.round(width * 0.52), h = Math.round(height * 0.52);
  for (const y of [0, Math.round((height - h) / 2), height - h]) {
    for (const x of [0, Math.round((width - w) / 2), width - w]) {
      frames.push({x, y, w, h});
    }
  }
  return frames;
}

async function infer(engine, ctx, photo, region, view) {
  const {size, classes, session} = engine;
  const scale = Math.min(size / region.w, size / region.h);
  const w = Math.max(1, Math.round(region.w * scale));
  const h = Math.max(1, Math.round(region.h * scale));
  const dx = Math.floor((size - w) / 2);
  const dy = Math.floor((size - h) / 2);
  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);
  ctx.drawImage(photo, region.x, region.y, region.w, region.h, dx, dy, w, h);
  const rgba = ctx.getImageData(0, 0, size, size).data;
  const area = size * size;
  const rgb = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    for (let c = 0; c < 3; c++) rgb[c * area + i] = rgba[i * 4 + c] / 255;
  }

  const tensor = new ort.Tensor("float32", rgb, [1, 3, size, size]);
  let outputs;
  try {
    outputs = await session.run({[session.inputNames[0]]: tensor});
    const {dims, data} = outputs[session.outputNames[0]];
    if (dims.length !== 3 || dims[1] !== 4 + classes.length) {
      throw new Error("Формат выхода модели несовместим");
    }
    const n = dims[2], boxes = [];
    const mx = region.w / w, my = region.h / h;
    for (let i = 0; i < n; i++) {
      let cls = 0;
      for (let c = 1; c < classes.length; c++) {
        if (data[(4 + c) * n + i] > data[(4 + cls) * n + i]) cls = c;
      }
      const score = data[(4 + cls) * n + i];
      if (!Number.isFinite(score) || score < 0.05) continue;
      const bw = data[2 * n + i], bh = data[3 * n + i];
      const left = (data[i] - bw / 2 - dx) * mx;
      const top = (data[n + i] - bh / 2 - dy) * my;
      const right = (data[i] + bw / 2 - dx) * mx;
      const bottom = (data[n + i] + bh / 2 - dy) * my;
      // The overlapping crop next to this one can see a box cut by an internal edge.
      if ((region.x > 0 && left <= mx) ||
          (region.y > 0 && top <= my) ||
          (region.x + region.w < photo.width && right >= region.w - mx) ||
          (region.y + region.h < photo.height && bottom >= region.h - my)) continue;
      const x = (region.x + Math.max(0, left)) * view.x;
      const y = (region.y + Math.max(0, top)) * view.y;
      const width = (region.x + Math.min(region.w, right)) * view.x - x;
      const height = (region.y + Math.min(region.h, bottom)) * view.y - y;
      if (width > 0 && height > 0) {
        const tiled = region.w !== photo.width || region.h !== photo.height;
        boxes.push({x, y, w: width, h: height, name: classes[cls], score, tiled});
      }
    }
    return boxes;
  } finally {
    tensor.dispose();
    if (outputs) Object.values(outputs).forEach(output => output.dispose());
  }
}

self.onmessage = async ({data: {request, photo, width, height, detailed}}) => {
  try {
    const engine = await getEngine();
    const ctx = new OffscreenCanvas(engine.size, engine.size).getContext("2d", {willReadFrequently: true});
    const frames = regions(photo.width, photo.height, detailed);
    const view = {x: width / photo.width, y: height / photo.height};
    const predictions = [];
    for (const [index, frame] of frames.entries()) {
      predictions.push(...await infer(engine, ctx, photo, frame, view));
      self.postMessage({request, progress: index + 1, total: frames.length});
    }
    predictions.sort((a, b) => b.score - a.score);
    self.postMessage({request, predictions});
  } catch (error) {
    self.postMessage({request, error: error.message});
  } finally {
    photo.close();
  }
};
