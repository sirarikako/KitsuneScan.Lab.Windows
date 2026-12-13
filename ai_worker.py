"""Separate inference process; imports upstream only after explicit local installation."""
import argparse
import hashlib
import json
import os
import time
import sys
from pathlib import Path

# Direct invocations also must not dirty the shared upstream checkout.
sys.dont_write_bytecode = True

import numpy as np
from PIL import Image

from lab.recompose import apply_policy
from lab.ai_config import SOURCE, WEIGHT, MANIFEST, REVISION, STR_WEIGHT, STR_MANIFEST, TILE_SIZES, tile_halo


def report_progress(stage, done=0, total=0):
    print("KITSUNESCAN_PROGRESS " + json.dumps({"stage": stage, "done": done, "total": total}), flush=True)


def tiled_predict(image, predict, tile=512, halo=64, progress=None, padding="edge", stitch="crop"):
    if tile % 128 or halo < 0 or tile <= 2 * halo:
        raise ValueError("Invalid tile size/halo")
    if stitch not in ("crop", "blend", "android_blend", "float_blend"):
        raise ValueError("Invalid stitching mode")
    height, width = image.shape[:2]
    step = tile - 2 * halo
    # Edge padding works for very narrow images too.
    padded = np.pad(image, ((halo, halo + (-height % step)), (halo, halo + (-width % step)), (0, 0)), mode=padding)
    if stitch in ("android_blend", "float_blend"):
        return tiled_predict_band(image, padded, predict, tile, halo, progress, stitch)
    output = np.empty_like(image)
    probability = np.empty((height, width), dtype=np.float32)
    margin = min(48, halo // 2) if stitch == "blend" else 0
    if margin:
        sums = np.zeros((height, width, 4), np.float32)
        weights = np.zeros((height, width), np.float32)
        axis = np.ones(step + 2 * margin, np.float32)
        ramp = (np.arange(2 * margin, dtype=np.float32) + 0.5) / (2 * margin)
        axis[:2 * margin] = ramp
        axis[-2 * margin:] = ramp[::-1]
        window = axis[:, None] * axis[None, :]
    total = ((height + step - 1) // step) * ((width + step - 1) // step)
    done = 0
    if progress:
        progress("tiles", done, total)
    for y in range(0, height, step):
        for x in range(0, width, step):
            patch = padded[y:y + tile, x:x + tile]
            restored, score = predict(patch)
            if restored.shape != patch.shape or score.shape != patch.shape[:2]:
                raise ValueError("Unexpected model output shape")
            if not np.isfinite(score).all():
                raise ValueError("Nonfinite model mask")
            ch, cw = min(step, height - y), min(step, width - x)
            if margin:
                y0, y1 = max(0, y - margin), min(height, y + step + margin)
                x0, x1 = max(0, x - margin), min(width, x + step + margin)
                yy, xx = y0 - y + halo, x0 - x + halo
                hh, ww = y1 - y0, x1 - x0
                wy, wx = y0 - y + margin, x0 - x + margin
                weight = window[wy:wy + hh, wx:wx + ww]
                sums[y0:y1, x0:x1, :3] += restored[yy:yy + hh, xx:xx + ww] * weight[..., None]
                sums[y0:y1, x0:x1, 3] += score[yy:yy + hh, xx:xx + ww] * weight
                weights[y0:y1, x0:x1] += weight
            else:
                output[y:y + ch, x:x + cw] = restored[halo:halo + ch, halo:halo + cw]
                probability[y:y + ch, x:x + cw] = score[halo:halo + ch, halo:halo + cw]
            done += 1
            if progress:
                progress("tiles", done, total)
    if margin:
        # Normalize in strips to avoid a second full-sized float RGB allocation.
        for y in range(0, height, 128):
            sl = slice(y, min(height, y + 128))
            output[sl] = np.rint(sums[sl, :, :3] / weights[sl, :, None]).clip(0, 255).astype(np.uint8)
            probability[sl] = (sums[sl, :, 3] / weights[sl]).clip(0, 1)
    return output, probability


def tiled_predict_band(image, padded, predict, tile, halo, progress, stitch):
    """rc5 fixed-margin band; true float blend is a separate experiment."""
    h, w = image.shape[:2]
    step, margin = tile - 2 * halo, 32
    if halo < margin:
        raise ValueError("Band fusion requires halo >= 32")
    n = step + 2 * margin
    axis = np.minimum((np.minimum(np.arange(n), np.arange(n)[::-1]).astype(np.float32) + .5) / (2 * margin), 1)
    window = axis[:, None] * axis[None, :]
    band = np.zeros((n, w, 5), np.float32)
    out = np.empty_like(image)
    scores = np.empty((h, w), np.float32)
    total = ((h + step - 1) // step) * ((w + step - 1) // step)
    done = 0
    if progress:
        progress("tiles", done, total)
    for y in range(0, h, step):
        for x in range(0, w, step):
            patch = padded[y:y+tile, x:x+tile]
            rgb, score = predict(patch)
            if (rgb.shape != patch.shape or score.shape != patch.shape[:2]
                    or rgb.dtype != np.float32 or not np.isfinite(rgb).all() or not np.isfinite(score).all()):
                raise ValueError("Invalid float tile output")
            y0,y1 = max(0,y-margin), min(h,y+step+margin)
            x0,x1 = max(0,x-margin), min(w,x+step+margin)
            yy,xx = y0-y+halo,x0-x+halo
            hh,ww = y1-y0,x1-x0
            by,bx = y0-y+margin,x0-x+margin
            weight = window[by:by+hh,bx:bx+ww]
            colors = np.clip(rgb[yy:yy+hh,xx:xx+ww],0,1)
            if stitch == "android_blend":
                colors = np.rint(colors.astype(np.float64) * 255).astype(np.float32)
            else:
                colors = colors * np.float32(255)
            dest = band[by:by+hh,x0:x1]
            dest[...,:3] += colors * weight[...,None]
            dest[...,3] += np.clip(score[yy:yy+hh,xx:xx+ww],0,1) * weight
            dest[...,4] += weight
            done += 1
            if progress:
                progress("tiles",done,total)
        first = max(0,y-margin)
        end = h if y+step >= h else y+step-margin
        if end > first:
            rows = band[first-y+margin:end-y+margin]
            weights = rows[...,4]
            if not np.isfinite(weights).all() or np.any(weights <= 0):
                raise ValueError("Invalid fusion weights")
            out[first:end] = np.rint(rows[...,:3]/weights[...,None]).clip(0,255).astype(np.uint8)
            scores[first:end] = (rows[...,3]/weights).clip(0,1)
        if y+step < h:
            band[:2*margin] = band[step:step+2*margin].copy()
            band[2*margin:] = 0
    return out,scores


def handwriting_score(mask):
    # compute_mask.py stores clean=1, but loss/Loss.py trains mm against 1-mask.
    # mm already passes through Sigmoid. The loss applies another sigmoid.
    # This is an uncalibrated handwriting score, NOT a probability.
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim != 3 or mask.shape[0] != 3 or not np.isfinite(mask).all():
        raise ValueError("Invalid model mask")
    return np.clip(mask.mean(axis=0), 0, 1)


def load_predictor(device="cpu", threads=1, horizontal_flip=False, model_name="straidr", float_rgb=False):
    if device == "cpu":
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "FLAGS_paddle_num_threads"):
            os.environ[key] = str(threads)
    import paddle
    weight, manifest_path = (STR_WEIGHT, STR_MANIFEST) if model_name == "strnet2" else (WEIGHT, MANIFEST)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["revision"] != REVISION:
        raise RuntimeError("Unexpected model source revision")
    with weight.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["weight_sha256"]:
            raise RuntimeError("Weight integrity check failed")
    sys.path.insert(0, str(SOURCE))
    if device == "gpu":
        if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
            raise RuntimeError("CUDA GPU is unavailable")
        paddle.set_device("gpu:0")
    else:
        paddle.set_device("cpu")
    if model_name == "strnet2":
        from models.sa_gan import STRnet2
        model = STRnet2(3)
    else:
        from models.sa_aidr import STRAIDR
        model = STRAIDR(num_c=96)
    weights = paddle.load(str(weight))
    expected = model.state_dict()
    if set(weights) != set(expected) or any(tuple(weights[k].shape) != tuple(expected[k].shape) for k in expected):
        raise RuntimeError("Checkpoint keys/shapes do not match model")
    model.set_state_dict(weights)
    model.eval()

    def predict(patch):
        tensor = paddle.to_tensor(np.ascontiguousarray(patch.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0)
        with paddle.no_grad():
            outputs = model(tensor)
            rgb = outputs[3].numpy()[0].transpose(1, 2, 0)
            score = handwriting_score(outputs[4].numpy()[0])
            if horizontal_flip:
                flipped = model(paddle.flip(tensor, axis=[3]))
                rgb = (rgb + flipped[3].numpy()[0].transpose(1, 2, 0)[:, ::-1]) / 2
                score = (score + handwriting_score(flipped[4].numpy()[0])[:, ::-1]) / 2
        if not np.isfinite(rgb).all() or not np.isfinite(score).all():
            raise ValueError("Nonfinite model output")
        return (rgb.astype(np.float32, copy=False) if float_rgb else np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)), score
    return predict, {"device": paddle.get_device(), "paddle_version": paddle.__version__,
                     "cpu_threads_requested": threads if device == "cpu" else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--mode", choices=["masked", "full"], default="masked")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--score-output", type=Path)
    parser.add_argument("--model-input", type=Path)
    parser.add_argument("--preset", choices=["fast", "upstream"], default="fast")
    parser.add_argument("--tile", type=int, choices=TILE_SIZES, default=512)
    parser.add_argument("--model", choices=["straidr", "strnet2"], default="straidr")
    parser.add_argument("--stitch", choices=["crop", "blend", "android_blend", "float_blend"], default="crop")
    parser.add_argument("--halo", type=int, choices=[64,96,106,128,192])
    parser.add_argument("--padding", choices=["edge","reflect"])
    parser.add_argument("--mirror", choices=["none","horizontal_flip"])
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold out of range")
    if not 1 <= args.threads <= 256:
        parser.error("threads out of range")
    halo = tile_halo(args.tile, args.preset) if args.halo is None else args.halo
    padding = args.padding or ("reflect" if args.preset == "upstream" else "edge")
    mirror = args.mirror or ("horizontal_flip" if args.preset == "upstream" else "none")
    if halo >= args.tile / 2:
        parser.error("halo incompatible with tile")
    report_progress("loading")
    started = time.perf_counter()
    predict, metrics = load_predictor(args.device, args.threads, mirror == "horizontal_flip", args.model,
                                      float_rgb=args.stitch in ("android_blend", "float_blend"))
    metrics["model_load_seconds"] = round(time.perf_counter() - started, 6)
    if args.smoke:
        size = args.tile if args.device == "gpu" else 128
        image = np.full((size, size, 3), 255, dtype=np.uint8)
        image[40:45, 10:100] = 0
        restored, score = predict(image)
        assert restored.shape == image.shape and score.shape == image.shape[:2]
        assert np.isfinite(score).all()
        print(f"Real checkpoint forward pass OK ({size} x {size}, {metrics['device']}).", flush=True)
        print(json.dumps(metrics), flush=True)
        return
    if not all((args.input, args.output, args.mask)):
        parser.error("input, output and mask are required")
    with Image.open(args.input) as source:
        image = np.array(source.convert("RGB"))
    model_input = image
    if args.model_input:
        with Image.open(args.model_input) as source:
            model_input = np.array(source.convert("RGB"))
        if model_input.shape != image.shape:
            raise ValueError("Model input dimensions must match source")
    started = time.perf_counter()
    restored, score = tiled_predict(model_input, predict, args.tile, halo, report_progress, padding, args.stitch)
    metrics["inference_seconds"] = round(time.perf_counter() - started, 6)
    step = args.tile - 2 * halo
    metrics["tiles"] = ((image.shape[0] + step - 1) // step) * ((image.shape[1] + step - 1) // step)
    metrics["model_forwards"] = metrics["tiles"] * (2 if mirror == "horizontal_flip" else 1)
    metrics.update({"halo": halo, "padding": padding, "mirror": mirror, "stitch": args.stitch})
    metrics["score_min"] = float(score.min())
    metrics["score_max"] = float(score.max())
    metrics["score_mean"] = float(score.mean())
    result, mask = apply_policy(image, restored, score, args.threshold, args.mode)
    report_progress("saving")
    Image.fromarray(result).save(args.output)
    Image.fromarray(mask).save(args.mask)
    if args.raw_output:
        Image.fromarray(restored).save(args.raw_output)
    if args.score_output:
        np.save(args.score_output, score.astype(np.float32), allow_pickle=False)
    if args.metrics:
        args.metrics.write_text(json.dumps(metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
