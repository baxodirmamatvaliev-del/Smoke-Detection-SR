# Tasdiqlangan mahalliy ma'lumotlarda Model C ni baholash va sozlash.
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/model_c_finetune"
ARCHIVE = ROOT.parent / "company_smoke_v1_YOLO.zip"
MODEL = ROOT.parent / "Smoke/industrial_fire_smoke.pt"
GIB = 1024 ** 3


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def free_space(*_):
    free = shutil.disk_usage(OUT).free
    if free < 2 * GIB:
        raise SystemExit("Disk below 2 GiB. Stopped before the next operation.")
    return free / GIB


# Arxivdagi tasdiqlangan guruhlar va YOLO yorliqlarini tekshiramiz.
def prepare():
    assert digest(ARCHIVE) == "d39e9011d2d97be9ba8cf4a0381000c0a2178a5067afec03df7c8419447bcbc6"
    assert digest(MODEL) == "e9bbc813759db4f55543aa218c4b4e1dfd12ca64aaf2b7818802ad5e279eab05"
    data = OUT / "data"
    counts, groups, hashes = Counter(), {}, set()
    boxes = 0
    positives, negatives = [], []
    with ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        assert archive.read("classes.txt").decode().strip() == "smoke"
        expected = set()
        for item in json.loads(archive.read("export_manifest.json")):
            split, name = item["split"], item["file"]
            assert split in {"train", "val"} and Path(name).name == name
            group = item["group"]
            assert group and groups.setdefault(group, split) == split
            image = Path("images", split, name)
            label = Path("labels", split, image.with_suffix(".txt").name)
            content = archive.read(image.as_posix())
            image_hash = sha256(content).hexdigest()
            assert image_hash == item["sha256"] and image_hash not in hashes
            hashes.add(image_hash)
            labels = archive.read(label.as_posix())
            rows = labels.decode().splitlines()
            for row in rows:
                cls, x, y, w, h = map(float, row.split())
                assert cls == 0 and w > 0 and h > 0
                assert 0 <= x-w/2+1e-6 and x+w/2 <= 1+1e-6
                assert 0 <= y-h/2+1e-6 and y+h/2 <= 1+1e-6
            assert item["state"] == ("smoke" if rows else "no_smoke")
            counts[split, bool(rows)] += 1
            boxes += len(rows)
            for relative, payload in ((image, content), (label, labels)):
                expected.add(relative.as_posix())
                target = data / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_bytes(payload)
                assert target.read_bytes() == payload
            if split == "train":
                (positives if rows else negatives).append(image)
        actual = {n for n in archive.namelist() if n.startswith(("images/", "labels/")) and not n.endswith("/")}
        assert actual == expected
    assert counts == {("train", True): 52, ("train", False): 757,
                      ("val", True): 86, ("val", False): 38} and boxes == 215

    # Faqat treningdagi musbat kadrlar uchun uchta qattiq havola qo'shamiz.
    training = positives + negatives
    for source in positives:
        for repetition in range(1, 4):
            alias = source.with_name(f"repeat{repetition}_{source.name}")
            for src, dst in ((source, alias), (
                Path("labels/train") / source.with_suffix(".txt").name,
                Path("labels/train") / alias.with_suffix(".txt").name,
            )):
                if not (data / dst).exists():
                    (data / dst).hardlink_to(data / src)
                assert (data / dst).samefile(data / src)
            training.append(alias)
    for name, images in (("full", training), ("sanity", positives[:8] + negatives[:8])):
        (data / f"{name}.txt").write_text("".join(f"{data / p}\n" for p in images))
        (data / f"{name}.yaml").write_text(
            f"path: {json.dumps(str(data))}\ntrain: {name}.txt\nval: images/val\nnames: {{0: smoke}}\n"
        )
    print(f"Verified 933 images / {boxes} boxes / {len(groups)} groups; free {free_space():.2f} GiB", flush=True)
    return data


# Yong'in sinfini baholashdan chiqaramiz, smoke sinfi o'z raqamini saqlaydi.
def evaluate(model, name, data):
    model.add_callback("on_val_batch_start", free_space)
    metrics = model.val(data=str(data / "full.yaml"), device="mps", imgsz=960,
                        batch=4, classes=[0], conf=0.001, iou=0.7,
                        project=str(OUT), name=name, exist_ok=True, plots=False)
    scores = {key: float(value) for key, value in metrics.results_dict.items()}
    (OUT / f"{name}.json").write_text(json.dumps(scores, indent=2))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    free_space()
    data = prepare()
    if args.verify_only:
        return
    os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
                      YOLO_CONFIG_DIR=str(OUT / "config"), MPLCONFIGDIR=str(OUT / "matplotlib"),
                      PYTORCH_ENABLE_MPS_FALLBACK="1")
    import psutil
    import torch
    from ultralytics import YOLO, settings

    assert torch.backends.mps.is_available(), "Apple MPS is unavailable"
    settings.update({"sync": False, "tensorboard": False, "mlflow": False, "wandb": False,
                     "clearml": False, "comet": False, "raytune": False,
                     "dvc": False})
    print(f"MPS ready, PyTorch {torch.__version__}", flush=True)

    # Har bir batch oldidan joyni, har bir epoch oxirida xotirani nazorat qilamiz.
    def monitor(trainer):
        print(f"epoch={trainer.epoch + 1} disk_free={free_space():.2f} GiB "
              f"mps_driver={torch.mps.driver_allocated_memory()/GIB:.2f} GiB "
              f"system_available={psutil.virtual_memory().available/GIB:.2f} GiB", flush=True)

    def configure(trainer):
        trainer.args.workers = 2

    def train(model, name, epochs, **options):
        model.add_callback("on_pretrain_routine_start", configure)
        model.add_callback("on_train_batch_start", free_space)
        model.add_callback("on_val_batch_start", free_space)
        model.add_callback("on_fit_epoch_end", monitor)
        return model.train(data=str(data / f"{name}.yaml"), device="mps", imgsz=960,
                           batch=4, workers=2, optimizer="AdamW", lr0=0.001, patience=10,
                           epochs=epochs, project=str(OUT), name=name, exist_ok=False,
                           amp=False, plots=False, **options)

    if args.resume:
        train(YOLO(OUT / "full/weights/last.pt"), "full", 30, resume=True)
    else:
        if (OUT / "full").exists():
            parser.error("Full run already exists. Use --resume for an interrupted run.")
        original = YOLO(MODEL)
        assert original.names == {0: "smoke", 1: "fire"}, original.names
        evaluate(original, "baseline", data)
        del original
        torch.mps.empty_cache()
        train(YOLO(MODEL), "sanity", 1)
        torch.mps.empty_cache()
        train(YOLO(MODEL), "full", 30)
    scores = evaluate(YOLO(OUT / "full/weights/best.pt"), "finetuned", data)
    baseline = json.loads((OUT / "baseline.json").read_text())
    comparison = {"baseline": baseline, "finetuned": scores,
                  "delta": {key: scores[key] - baseline[key] for key in scores},
                  "split": "provisional validation"}
    (OUT / "comparison.json").write_text(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
