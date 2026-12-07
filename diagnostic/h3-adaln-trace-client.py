import base64
import hashlib
import io
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

port, folder = sys.argv[1:]
output_dir = Path(folder)
model = 'MiniMaxAI/MiniMax-H3-Image'
image = Image.new('RGB', (1024, 1024), (232, 207, 171))
draw = ImageDraw.Draw(image)
draw.rectangle((180, 180, 844, 844), fill=(52, 86, 122))
draw.ellipse((290, 290, 734, 734), fill=(222, 109, 56))
reference = io.BytesIO()
image.save(reference, format='PNG')
reference = reference.getvalue()
(output_dir / 'reference.png').write_bytes(reference)

def sample(workload, prompt, seed, *, measured=False):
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
    with urllib.request.urlopen(request, timeout=240) as response:
        payload = response.read()
    seconds = time.perf_counter() - start
    output = json.loads(payload)['data'][0]['b64_json']
    decoded = base64.b64decode(output)
    with Image.open(io.BytesIO(decoded)) as result:
        assert result.size == (2048, 2048), result.size
        digest = hashlib.sha256(result.convert('RGB').tobytes()).hexdigest()
    if measured:
        (output_dir / f'{workload}-{seed}.png').write_bytes(decoded)
    return {'seconds': seconds, 'rgb_sha256': digest, 'seed': seed, 'prompt': prompt}

prompt = '<Picture 1> Change the orange circle to yellow.'
for name, prefill, capture in (
    ("warmup", False, False),
    ("lazy-a", False, True),
    ("prefill-a", True, True),
    ("lazy-b", False, True),
    ("prefill-b", True, True),
):
    mode = output_dir / "next-mode.json"
    mode.write_text(json.dumps(dict(name=name, prefill=prefill, capture=capture)))
    mode.replace(output_dir / "mode.json")
    result = sample("edit", prompt, 42)
    print(name, result, flush=True)

reference = json.loads((output_dir / "lazy-a.json").read_text())
for name in ("prefill-a", "lazy-b", "prefill-b"):
    result = json.loads((output_dir / f"{name}.json").read_text())
    a = reference["projections"]
    b = result["projections"]
    changed = sorted(key for key in set(a) | set(b) if a.get(key) != b.get(key))
    print(name, "projection mismatch", len(changed), "out of", len(a), changed[:3])
    for stage in ("references", "text", "denoise_inputs", "denoised", "pixels"):
        print(name, stage, reference[stage] == result[stage])
