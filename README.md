# Snowy Plover photo sorter

A website where staff upload trail-camera photos and videos. The Snowy Plover model sorts them into
**Bird**, **Unsure (please check)** and **Empty**. Nothing needs to be installed and no account is needed.

What a visitor sees:

1. **Upload:** a whole folder (subfolders included) or a zip file, shown as a folder tree.
2. **Choose a folder** to check.
3. **Results:** counts and photo galleries for Bird, Unsure and Empty, and one download: a zip with `1_bird`,
   `2_unsure_please_check`, `3_empty` and a spreadsheet of every file.
4. **Accuracy check**, only if the photos already have true labels (`empty` / `non_empty` subfolders or a
   spreadsheet with a label column): the confusion matrix in plain words, and `TP`, `TN`, `FP`, `FN` folders in
   the zip. If some of the photos were used to train the model, the site says so and also shows the result for
   only the photos the model never saw.

## The model

The final model from CMPT 401 notebooks 05–11: the 5 EfficientNetV2-S fold models of run `final_v1`, photos
brightened and resized to 384×576, each scored with its mirror image, plus a 2×2 zoom for borderline photos. The
rule (`final/final_model/rule.json`, safety margin 1.3×):

* **Empty:** score below 0.0736 (unless the score is at least 0.0300 and the best zoomed-in tile reaches 0.0749)
* **Unsure:** everything else below 0.5
* **Bird:** 0.5 and above

On the 109 test photos (never used for training) this gave **38 of 38 birds found and 53 of 71 empty photos
cleared**. The Unsure pile is mostly empty photos that look a little like birds. It cannot be made much smaller
with this model without starting to miss birds (notebooks 10 and 12).

Videos are checked one frame per second; the video takes its most bird-like frame. The model never saw an empty
video in training (every video frame it learned from had a bird), so empty videos often go to Unsure.

### Safety checks built in

* The site uses the **same TensorFlow (2.21.0) and Keras (3.13.2) as training**, so its scores match the notebooks.
* `model_check.json` (made by notebook 13) holds the fingerprints of the 5 right model files. With it in the
  model repo, the site **refuses to sort with any other files**, such as the `second_model_v1` folds, which are
  exactly the same size as the right ones.
* It refuses `rule.json` files other than the final one, and model files of the wrong photo size.
* **About the model (for the site administrator)** at the bottom of the page shows whether the model files were
  verified, the cutoffs, and the package versions.

---

## Setup (Evan, one time)

The website runs free on **Streamlit Community Cloud** from a GitHub repo. The model is in a **private** Hugging
Face model repo, so the website can be public while the model stays private.

### 1. The model repo on Hugging Face

The repo (e.g. `emorrison210/snpl-final-model`, **Private**) must hold exactly these files:

| File | From Drive |
|---|---|
| `rule.json` | `Revised Code/final/final_model/rule.json` |
| `fold_1.keras` … `fold_5.keras` | `Revised Code/final/final_v1/folds/fold_1/model.keras` … `fold_5` (renamed) |
| `model_check.json` | made by notebook 13 in `Revised Code/final/final_model/for_huggingface` |

**Run notebook 13 (`13_check_website_model.ipynb`) in Colab.** It checks the files already in the repo,
runs this website's code on the 109 test photos to make sure it reproduces notebook 11 exactly, and puts the
files to upload (and, if any repo file is wrong, the right ones) in `for_huggingface`.

Make a **Read** token: profile → Settings → Access Tokens → Create new token → type Read.

### 2. The code on GitHub

Upload everything in this folder to the GitHub repo (`app.py`, `requirements.txt`, `README.md`, `Dockerfile`, and
the `snpl_app` and `tests` folders). Keep the `.streamlit` folder that is already there.

### 3. The website on Streamlit Community Cloud

At <https://share.streamlit.io>: **Create app → Deploy a public app from GitHub**, main file `app.py`,
**Advanced settings → Python 3.13**, and these **Secrets**:

```toml
HF_TOKEN = "hf_your_read_token"
MODEL_REPO = "emorrison210/snpl-final-model"
```

After changing the model repo or the code: app menu (⋮) → **Reboot app**.

### 4. Check the website itself

Notebook 13 also copies the 109 test photos into `Revised Code/app_test_photos/test_photos` (`empty` and
`non_empty`). Download that folder from Drive (it comes as a zip), upload the zip to the website and sort it.
Expected: **birds found 38 of 38, empties cleared 53 of 71**, and no warning about training photos.

Don't judge the model with photos from `SNPL_26FA/images`: most of them were used to train it, so they don't show
how it does on new photos. The site warns when this happens.

## Good to know

* **Speed (free server):** about 1.5 s per photo, about 6 s for a borderline photo that needs the zoom, 20–40 s
  per video. A progress bar shows the time left. Sorting the same files again is instant.
* **Sleeping:** the app sleeps after 12 hours without visitors; the next visitor clicks the wake-up button and
  waits a few minutes.
* **Memory:** the free server has about 2.7 GB. If it says it went over its resource limits, reboot the app and
  upload in smaller parts.
* **Privacy:** each visitor only sees their own uploads; they are deleted after 12 hours, or right away with
  **Delete my files**.
* **Retrained the model?** Replace the files in the model repo, run notebook 13 for the new run, upload its
  `model_check.json`, and reboot the app.
* `Dockerfile` is only for running the site somewhere else (for example a paid Hugging Face Space).

## Labels the site understands

* **Subfolders** named like `empty` / `non_empty` (also `bird` / `no_bird`, `birds` / `empty`, and so on).
* **A spreadsheet (.csv)** in the chosen folder with a file-name column and a label column such as
  `empty`/`non_empty`, `0`/`1` or `no`/`yes`.
* **Change how the true labels are read** lets staff pick these by hand or turn the accuracy check off.

## Running it on your own computer (optional)

```bash
pip install -r requirements.txt
# put rule.json, fold_1.keras ... fold_5.keras and model_check.json in a models/ folder next to app.py
streamlit run app.py
```

Tests (fake and tiny models): `pip install pytest && python -m pytest tests`
