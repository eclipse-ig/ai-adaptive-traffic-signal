# Fine-tuning on your own toy cars

The COCO-pretrained model does not work for small die-cast toys. Measured with
`yolo26n` on real die-cast photos, a car seen from above at 8–13% of the frame scores
**2–5%**, which is noise — it confidently reports `cell phone` and `bed` instead. No
threshold or resolution change fixes that, because the model was never trained on
anything resembling the view.

Fine-tuning does fix it, and your case is the easy one: the pretrained model already
draws boxes in the right places, it just picks the wrong label. Retraining the
classification on a few hundred of your own photos is fast and reliable.

## The workflow

| Step | Where | Script | Time |
| --- | --- | --- | --- |
| 1. Collect photos | Pi | `capture.py` | 15–20 min |
| 2. Pre-label them | laptop | `autolabel.py` | 5–10 min |
| 3. Review and fix | laptop | `check_dataset.py` + a labelling tool | 20–40 min |
| 4. Train and export | laptop or Colab | `train.py` | 10 min on GPU, 1–2 h on CPU |

## Before you start: decide your classes

`classes.txt` defines the class names, and **line order defines the class ids**. It ships
with `car` and `truck`. Treat it as append-only: adding a new class at the **end** keeps
every existing label valid, but inserting or reordering lines changes the ids and breaks
every label file. Decide before capturing if you can, because old photos that happen to
show the new type will still need it boxed.

`prompts.txt` maps each class to the text prompts used for auto-labelling. Several
prompts per class is better than one — whichever scores highest for a given object wins.

If you want more than two types, gather more toys now rather than later.

## Step 1: collect photos (on the Pi)

```bash
cd ~/PI-Yolo-Vehicle-V2
source venv/bin/activate
python training/capture.py --count 250 --interval 2 --focus 4.0
```

It saves a frame every 2 seconds into `training/data/images/`, and prints a URL where
you can watch the camera while you work.

The preview needs `flask`. If it is missing, capture still runs and tells you so — install it
with `pip install flask`, or pass `--no-preview` to skip it entirely. Rearrange the cars between shots — the script
prints a reminder every 15 photos and **skips frames that look identical to the last one
saved**, so a static scene produces nothing. It also **waits for the scene to be still**
before each shot, so you never get a blur of fingers placing a car: take your hand out of
shot and it fires a moment later (`--max-motion` / `--settle` tune this).

What makes a dataset that actually works:

- Every position, rotation, and angle you care about, especially the overhead view that
  the pretrained model cannot do.
- Each car alone, and in groups, and overlapping/touching.
- A range of distances, from filling the frame to fairly small.
- Two or three lighting conditions. Move a lamp, open a curtain.
- A few frames of the empty table. Those become background examples and cut false
  positives.

150 is a workable minimum, 250–300 is comfortable. Then copy the folder to your laptop:

```powershell
scp -r <pi-user>@<pi-ip>:~/PI-Yolo-Vehicle-V2/training/data/images training\data\
```

## Step 2: pre-label (on your laptop)

```bash
python training/autolabel.py
```

This uses YOLO-World, an open-vocabulary detector, prompted with the text from
`prompts.txt`. It downloads about 340 MB on first run. Far too heavy for the Pi, which
does not matter — it runs once and only writes label files.

It writes YOLO-format `.txt` files into `training/data/labels/`, merges boxes where
several prompts fired on the same object, drops boxes that are absurdly small or that
cover most of the frame, and saves `autolabel_preview.jpg` so you can see what it did.

Where it finds **nothing**, it writes **no** label file and lists the photo. That is
deliberate: an empty label file means "this photo has no vehicle", and a photo where the
model simply *missed* the car would then teach the model to ignore that car. Open each
listed photo in labelImg and either box the vehicle, or just save it if the photo is
genuinely empty (that writes the empty file on purpose). `--write-empty` restores the old
behaviour if you know your misses really are empty scenes.

Re-running skips images that already have labels, so your manual corrections survive.
Use `--overwrite` to force a redo.

**This output is a draft, not ground truth.** It will confuse car and truck sometimes and
miss awkward angles. Which is what step 3 is for.

## Step 3: review and fix

```bash
python training/check_dataset.py
```

It validates every label (class ids in range, coordinates inside 0–1, no zero-size or
out-of-bounds boxes), reports the class balance and typical box size, flags images with no
label file, and renders `check_samples.jpg` — a grid of labelled images. **Open that file.**
Bad labels are worse than fewer labels, and this is where you catch them.

Two checks worth knowing about:

- **Too many "no vehicle" photos.** If more than 15% of photos have an empty label file it
  stops and lists them, because that usually means missed vehicles saved as background.
  Box the ones that show a vehicle; pass `--allow-background` once you have checked.
- **labelImg's class list.** labelImg keeps its own `classes.txt` inside the labels folder
  and numbers classes by *its* order. The checker confirms it matches `training/classes.txt`,
  since a mismatch would silently give every edited label the wrong class.

To fix mistakes, open labelImg through the project's launcher:

```bash
python training/label.py          # on Windows with several Pythons: py -3.12 training/label.py
```

Use the launcher rather than running labelImg directly. labelImg 1.8.6, the current
release, crashes on Python 3.10 and newer the moment you draw a box, scroll or zoom, and it
also crashes opening YOLO labels unless a `classes.txt` sits in the labels folder. The
launcher works around both without modifying the installed package, and opens the right
photo, class and save folders. (Install labelImg first if needed: `pip install labelImg`.)

In labelImg, check the format button on the left says **YOLO** (`Ctrl+Y` toggles it). Turn on
*View → Auto Save mode*, then walk the photos with `D`, correcting classes and boxes: `W`
draws a box, select one and press `Delete` to remove it.
[Label Studio](https://labelstud.io/) and [Roboflow](https://roboflow.com/) work too if you
prefer a browser.

Re-run `check_dataset.py` until it prints `[ready]`.

## Step 4: train and export

```bash
python training/train.py
```

It splits 80/20 into `training/dataset/`, writes `data.yaml`, fine-tunes `yolo26n` for 100
epochs at 320 px, prints validation mAP, and exports the result to
`models/toycars_ncnn_model/`.

The split keeps **runs of 10 consecutive photos together** (`--split-block`). Consecutive
captures are near copies of each other, and a plain random split puts those twins in both
training and validation, so the validation score measures memory and comes out far too
optimistic. On this dataset that cut the twin pairs split across the two sets from 65 to 6.

Keep `--imgsz` the same as what you will run on the Pi. 320 is the sweet spot there.

On CPU expect an hour or two. For a GPU, upload `training/` to
[Colab](https://colab.research.google.com/), `pip install ultralytics`, and run the same
command — about ten minutes, then download the exported folder.

Useful variations:

```bash
python training/train.py --epochs 150 --batch 8      # smaller batch for low RAM
python training/train.py --device cpu                # force CPU
python training/train.py --no-export                 # train only
python training/train.py --export-only runs/detect/toycars/weights/best.pt
```

**Reading the result:** mAP50 above 0.9 is what you should get for a fixed camera and a
handful of objects. Below 0.7 means too few images, inconsistent labels, or not enough
variety — more data beats more epochs, every time.

## Step 5: run it on the Pi

```powershell
scp -r models\toycars_ncnn_model <pi-user>@<pi-ip>:~/PI-Yolo-Vehicle-V2/models/
```

```bash
./run.sh --model models/toycars_ncnn_model --imgsz 320 --classes all --conf 0.4
```

Two things to note. `--classes all` matters: the class filter exists to strip COCO's other
76 classes, but your model only knows your own classes, so there is nothing to filter and
filtering by COCO names would remove everything. And a fine-tuned model is confident, so
`--conf 0.4` or higher works — the 0.25 default only exists to cope with the pretrained
model's weak toy scores.

Everything else keeps working untouched: counting, the tracker, the web view, recording.
Only the weights change.

## Limits worth knowing

A model trained this way learns your setup, not toy cars in general. A different table
under different light will degrade it. The fix is to include that variation in step 1.

To add a new toy later: capture 40–60 photos of it, `autolabel.py`, review, retrain. If it
needs a new class, append it to the end of `classes.txt` (and add prompts in `prompts.txt`)
first. Existing ids do not change, so old labels stay valid; only older photos that happen
to show the new type need it boxed.

## Layout

```
training/
├── classes.txt              class names; line order = class id
├── prompts.txt              text prompts per class, for auto-labelling
├── capture.py               step 1, runs on the Pi
├── autolabel.py             step 2, YOLO-World pre-labelling
├── check_dataset.py         step 3, validation + preview grid
├── label.py                 step 3, opens labelImg (with crash workarounds)
├── train.py                 step 4, split + train + NCNN export
├── common.py                shared helpers
├── data/images/             your photos
├── data/labels/             YOLO .txt labels
├── dataset/                 generated 80/20 split
└── data.yaml                generated
```
