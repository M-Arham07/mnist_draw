import argparse
import base64
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from mnist import MNISTModel


def tensor_payload(tensor, transpose=None):
    array = tensor.detach().cpu().numpy().astype(np.float32)
    if transpose is not None:
        array = np.transpose(array, transpose)
    return {
        "shape": list(array.shape),
        "data": base64.b64encode(array.tobytes()).decode("ascii"),
    }


def load_state_dict(model_path):
    if model_path.is_dir():
        with tempfile.NamedTemporaryFile(suffix=".pth") as temp_file:
            with zipfile.ZipFile(temp_file.name, "w", strict_timestamps=False) as archive:
                for path in model_path.rglob("*"):
                    if path.is_file():
                        archive.write(path, Path(model_path.name) / path.relative_to(model_path))
            return torch.load(temp_file.name, map_location="cpu")

    return torch.load(model_path, map_location="cpu")


def load_payload(model_path):
    model = MNISTModel()
    state = load_state_dict(model_path)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    weights = model.state_dict()
    return {
        "conv1Kernel": tensor_payload(weights["net.0.weight"], (2, 3, 1, 0)),
        "conv1Bias": tensor_payload(weights["net.0.bias"]),
        "conv2Kernel": tensor_payload(weights["net.3.weight"], (2, 3, 1, 0)),
        "conv2Bias": tensor_payload(weights["net.3.bias"]),
        "dense1Kernel": tensor_payload(weights["net.7.weight"], (1, 0)),
        "dense1Bias": tensor_payload(weights["net.7.bias"]),
        "dense2Kernel": tensor_payload(weights["net.9.weight"], (1, 0)),
        "dense2Bias": tensor_payload(weights["net.9.bias"]),
    }


def build_html(payload, normalize):
    model_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    normalize_json = "true" if normalize else "false"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MNIST TensorFlow.js</title>
  <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js"></script>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #111318;
      --panel: #1b1f27;
      --line: #343a46;
      --text: #f4f7fb;
      --muted: #9fa8b8;
      --accent: #40c9a2;
      --hot: #ffcc5c;
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font: 16px/1.4 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      display: grid;
      place-items: center;
      padding: 24px;
    }}

    main {{
      width: min(980px, 100%);
      display: grid;
      grid-template-columns: minmax(300px, 420px) minmax(300px, 1fr);
      gap: 24px;
      align-items: start;
    }}

    .workspace,
    .outputs {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
    }}

    h1 {{
      grid-column: 1 / -1;
      margin: 0;
      font-size: 24px;
      font-weight: 700;
      letter-spacing: 0;
    }}

    canvas {{
      display: block;
      width: 100%;
      aspect-ratio: 1;
      background: #000;
      border: 1px solid #4a5261;
      border-radius: 6px;
      touch-action: none;
      cursor: crosshair;
    }}

    .toolbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-top: 14px;
    }}

    button {{
      border: 1px solid #4a5261;
      background: #252b35;
      color: var(--text);
      border-radius: 6px;
      min-height: 40px;
      padding: 0 14px;
      font: inherit;
      cursor: pointer;
    }}

    button:hover {{
      border-color: var(--accent);
    }}

    .prediction {{
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}

    .prediction strong {{
      color: var(--hot);
      font-size: 28px;
      vertical-align: -2px;
    }}

    .outputs {{
      display: grid;
      gap: 10px;
    }}

    .neuron {{
      display: grid;
      grid-template-columns: 32px 1fr 64px;
      gap: 12px;
      align-items: center;
      min-height: 34px;
    }}

    .digit {{
      width: 32px;
      height: 32px;
      border-radius: 50%;
      display: grid;
      place-items: center;
      background: #252b35;
      border: 1px solid #4a5261;
      font-weight: 700;
    }}

    .bar {{
      height: 16px;
      overflow: hidden;
      border-radius: 999px;
      background: #0e1015;
      border: 1px solid #343a46;
    }}

    .fill {{
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--accent), var(--hot));
      transition: width 80ms linear, filter 80ms linear;
    }}

    .prob {{
      color: var(--muted);
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}

    .neuron.top .digit {{
      background: var(--hot);
      border-color: var(--hot);
      color: #15120a;
      box-shadow: 0 0 18px rgba(255, 204, 92, 0.55);
    }}

    .neuron.top .fill {{
      filter: brightness(1.25);
    }}

    @media (max-width: 760px) {{
      body {{
        padding: 14px;
        align-items: start;
      }}

      main {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <main>
    <h1>MNIST TensorFlow.js digit recognizer</h1>

    <section class="workspace" aria-label="Drawing area">
      <canvas id="draw" width="280" height="280"></canvas>
      <div class="toolbar">
        <button id="clear" type="button">Clear</button>
        <div class="prediction">Prediction: <strong id="best">-</strong></div>
      </div>
    </section>

    <section class="outputs" id="outputs" aria-label="Neuron probabilities"></section>
  </main>

  <script id="model-data" type="application/json">{model_json}</script>
  <script>
    const USE_MNIST_NORMALIZE = {normalize_json};
    const MODEL = JSON.parse(document.getElementById('model-data').textContent);
    const canvas = document.getElementById('draw');
    const ctx = canvas.getContext('2d', {{ willReadFrequently: true }});
    const outputs = document.getElementById('outputs');
    const bestEl = document.getElementById('best');
    const neurons = [];
    const drawSize = canvas.width;
    let drawing = false;
    let lastPoint = null;
    let pending = false;
    let weights;

    function decodeTensor(item) {{
      const binary = atob(item.data);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return tf.tensor(new Float32Array(bytes.buffer), item.shape);
    }}

    function initModel() {{
      weights = {{
        conv1Kernel: decodeTensor(MODEL.conv1Kernel),
        conv1Bias: decodeTensor(MODEL.conv1Bias),
        conv2Kernel: decodeTensor(MODEL.conv2Kernel),
        conv2Bias: decodeTensor(MODEL.conv2Bias),
        dense1Kernel: decodeTensor(MODEL.dense1Kernel),
        dense1Bias: decodeTensor(MODEL.dense1Bias),
        dense2Kernel: decodeTensor(MODEL.dense2Kernel),
        dense2Bias: decodeTensor(MODEL.dense2Bias),
      }};
    }}

    function predict(inputValues) {{
      return tf.tidy(() => {{
        const x = tf.tensor4d(inputValues, [1, 28, 28, 1]);
        const y1 = tf.maxPool(
          tf.relu(tf.add(tf.conv2d(x, weights.conv1Kernel, 1, 'same'), weights.conv1Bias)),
          [2, 2],
          [2, 2],
          'valid'
        );
        const y2 = tf.maxPool(
          tf.relu(tf.add(tf.conv2d(y1, weights.conv2Kernel, 1, 'same'), weights.conv2Bias)),
          [2, 2],
          [2, 2],
          'valid'
        );
        const flat = y2.transpose([0, 3, 1, 2]).reshape([1, 64 * 7 * 7]);
        const h = tf.relu(tf.add(tf.matMul(flat, weights.dense1Kernel), weights.dense1Bias));
        const logits = tf.add(tf.matMul(h, weights.dense2Kernel), weights.dense2Bias);
        return tf.softmax(logits).dataSync();
      }});
    }}

    function buildOutputs() {{
      for (let digit = 0; digit < 10; digit++) {{
        const row = document.createElement('div');
        row.className = 'neuron';
        row.innerHTML = `
          <div class="digit">${{digit}}</div>
          <div class="bar"><div class="fill"></div></div>
          <div class="prob">0.0%</div>
        `;
        outputs.appendChild(row);
        neurons.push({{
          row,
          fill: row.querySelector('.fill'),
          prob: row.querySelector('.prob')
        }});
      }}
    }}

    function clearCanvas() {{
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, drawSize, drawSize);
      updateProbabilities(new Float32Array(10));
      bestEl.textContent = '-';
    }}

    function pointerPosition(event) {{
      const rect = canvas.getBoundingClientRect();
      return {{
        x: (event.clientX - rect.left) * canvas.width / rect.width,
        y: (event.clientY - rect.top) * canvas.height / rect.height
      }};
    }}

    function drawStroke(point) {{
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = '#fff';
      ctx.fillStyle = '#fff';
      ctx.lineWidth = 24;

      if (!lastPoint) {{
        ctx.beginPath();
        ctx.arc(point.x, point.y, 12, 0, Math.PI * 2);
        ctx.fill();
      }} else {{
        ctx.beginPath();
        ctx.moveTo(lastPoint.x, lastPoint.y);
        ctx.lineTo(point.x, point.y);
        ctx.stroke();
      }}

      lastPoint = point;
      schedulePrediction();
    }}

    function extractMnistInput() {{
      const image = ctx.getImageData(0, 0, drawSize, drawSize);
      const data = image.data;
      let minX = drawSize, minY = drawSize, maxX = -1, maxY = -1;

      for (let y = 0; y < drawSize; y++) {{
        for (let x = 0; x < drawSize; x++) {{
          const value = data[(y * drawSize + x) * 4];
          if (value > 40) {{
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }}
        }}
      }}

      if (maxX < 0) return new Float32Array(28 * 28);

      const width = maxX - minX + 1;
      const height = maxY - minY + 1;
      const scale = 20 / Math.max(width, height);
      const targetW = Math.max(1, Math.round(width * scale));
      const targetH = Math.max(1, Math.round(height * scale));
      const offsetX = Math.floor((28 - targetW) / 2);
      const offsetY = Math.floor((28 - targetH) / 2);

      const scratch = document.createElement('canvas');
      scratch.width = 28;
      scratch.height = 28;
      const sctx = scratch.getContext('2d', {{ willReadFrequently: true }});
      sctx.imageSmoothingEnabled = true;
      sctx.imageSmoothingQuality = 'high';
      sctx.fillStyle = '#000';
      sctx.fillRect(0, 0, 28, 28);
      sctx.drawImage(canvas, minX, minY, width, height, offsetX, offsetY, targetW, targetH);

      const small = sctx.getImageData(0, 0, 28, 28).data;
      const input = new Float32Array(28 * 28);
      for (let i = 0; i < input.length; i++) {{
        let value = small[i * 4] / 255;
        if (USE_MNIST_NORMALIZE) value = (value - 0.1307) / 0.3081;
        input[i] = value;
      }}
      return input;
    }}

    function schedulePrediction() {{
      if (pending) return;
      pending = true;
      requestAnimationFrame(() => {{
        pending = false;
        const probabilities = predict(extractMnistInput());
        updateProbabilities(probabilities);
      }});
    }}

    function updateProbabilities(probabilities) {{
      let bestDigit = 0;
      let bestProbability = -1;

      for (let i = 0; i < 10; i++) {{
        if (probabilities[i] > bestProbability) {{
          bestProbability = probabilities[i];
          bestDigit = i;
        }}
      }}

      for (let i = 0; i < 10; i++) {{
        const percent = probabilities[i] * 100;
        neurons[i].row.classList.toggle('top', i === bestDigit && bestProbability > 0);
        neurons[i].fill.style.width = `${{Math.max(0, Math.min(100, percent))}}%`;
        neurons[i].prob.textContent = `${{percent.toFixed(1)}}%`;
      }}

      bestEl.textContent = bestProbability > 0 ? String(bestDigit) : '-';
    }}

    canvas.addEventListener('pointerdown', (event) => {{
      drawing = true;
      lastPoint = null;
      canvas.setPointerCapture(event.pointerId);
      drawStroke(pointerPosition(event));
    }});

    canvas.addEventListener('pointermove', (event) => {{
      if (!drawing) return;
      drawStroke(pointerPosition(event));
    }});

    function stopDrawing() {{
      drawing = false;
      lastPoint = null;
    }}

    canvas.addEventListener('pointerup', stopDrawing);
    canvas.addEventListener('pointercancel', stopDrawing);
    document.getElementById('clear').addEventListener('click', clearCanvas);

    tf.ready().then(() => {{
      initModel();
      buildOutputs();
      clearCanvas();
    }});
  </script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(
        description="Convert mnist_model.pth into a single TensorFlow.js HTML digit recognizer."
    )
    parser.add_argument("--model", default="mnist_model.pth", help="Path to PyTorch state_dict file.")
    parser.add_argument("--output", default="mnist_tfjs.html", help="Output HTML file.")
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Normalize drawn pixels with MNIST mean/std like get_img.py. Default matches mnist.py training.",
    )
    args = parser.parse_args()

    payload = load_payload(Path(args.model))
    Path(args.output).write_text(build_html(payload, args.normalize), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
