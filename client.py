import base64
import hashlib
import io
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

port, report_path = sys.argv[1:]
output_dir = Path(report_path).parent
model = 'MiniMaxAI/MiniMax-H3-Image'
image = Image.new('RGB', (1024, 1024), (232, 207, 171))
draw = ImageDraw.Draw(image)
draw.rectangle((180, 180, 844, 844), fill=(52, 86, 122))
draw.ellipse((290, 290, 734, 734), fill=(222, 109, 56))
reference = io.BytesIO()
image.save(reference, format='PNG')
reference = reference.getvalue()
(output_dir / 'reference.png').write_bytes(reference)

def sample(workload, prompt, seed, *, arm=None):
    values = dict(model=model, prompt=prompt, seed=seed, size='2048x2048', num_inference_steps=6,
                  generator_device='cpu', guidance_scale=1, output_format='png', response_format='b64_json')
    if workload == 'edit':
        endpoint = '/v1/images/edits'
        boundary = 'minimax-h3-adaln-validation'
        body = b''.join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in values.items()
        )
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="reference.png"\r\n'
                 'Content-Type: image/png\r\n\r\n').encode()
        body += reference + f'\r\n--{boundary}--\r\n'.encode()
        content_type = f'multipart/form-data; boundary={boundary}'
    else:
        endpoint = '/v1/images/generations'
        body = json.dumps(values).encode()
        content_type = 'application/json'
    request = urllib.request.Request(f'http://127.0.0.1:{port}{endpoint}', data=body,
                                     headers={'Content-Type': content_type})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=480) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{workload} seed={seed}: HTTP {exc.code}: {exc.read(2000)!r}") from exc
    seconds = time.perf_counter() - start
    result_items = json.loads(payload)['data']
    assert len(result_items) == 1, (workload, seed, len(result_items))
    output = result_items[0]['b64_json']
    decoded = base64.b64decode(output)
    with Image.open(io.BytesIO(decoded)) as result:
        assert result.size == (2048, 2048) and result.format == 'PNG', (result.size, result.format)
        digest = hashlib.sha256(result.convert('RGB').tobytes()).hexdigest()
    if arm is not None:
        (output_dir / f'{workload}-{seed}-{arm}.png').write_bytes(decoded)
    return {'seconds': seconds, 'rgb_sha256': digest, 'seed': seed, 'prompt': prompt}

report = {}
workloads = {
    't2i': ['A red bicycle on an empty city street at dawn.', 'A cup of tea on a stone table beside a window.',
            'A paper boat floating on a still woodland pond.'],
    'edit': ['<Picture 1> Change the orange circle to yellow.', '<Picture 1> Change the square to dark green.',
             '<Picture 1> Make the background pale gray.'],
}

control = Path(os.environ["H3_PLAN_MODE_PATH"])
for workload, prompts in workloads.items():
    out = []
    for item in range(2):
        for mode in ("before", "after"):
            control.write_text(mode)
            warmup = sample(workload, prompts[0], 42)
            print(f"{workload} warmup {item + 1}/2 {mode}: {warmup['seconds']:.3f}s", flush=True)
    for index in range(3):
        pair = {}
        first, second = ("before", "after") if index % 2 == 0 else ("after", "before")
        for mode in (first, second):
            control.write_text(mode)
            pair[mode] = sample(workload, prompts[index % len(prompts)], 42 + index, arm=mode)
        out.append(pair)
        print(
            f"{workload} pair {index + 1}/3: "
            f"{pair['before']['seconds']:.3f}s -> {pair['after']['seconds']:.3f}s",
            flush=True,
        )
    report[workload] = out
    Path(report_path).write_text(json.dumps(report, indent=2) + "\n")
