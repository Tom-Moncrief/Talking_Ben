Original prompt: The current left-hand scene layout looks visually wrong and needs a proper compositional fix, not just random coordinate nudging. Refactor the left scene so the character and props look naturally staged and visually coherent, like a proper 2D puppet scene. Build a cleaner layer/anchor system, keep the same assets, preserve responsiveness, and make Ben look seated naturally with sensible depth ordering and aligned hotspots.

- Rebuilt the left scene around a `scene-tableau` with explicit `chair-anchor`, `character-anchor`, and `desk-anchor` containers instead of independent free-floating assets.
- Re-rigged Ben into `body-shell`, `neck-shell`, and `head-shell` layers inside a parent `character-rig` so the torso owns the head overlap and the chair reads as the support object.
- Moved desk props onto a foreground `desk-surface` plane so food/drink/phone stage as tabletop items rather than intersecting the chair.
- Hotspots were repositioned to match the new head/torso/paw zones.
- Replaced the generic Ben prompt with a much stricter Talking Ben character prompt covering classic short replies, talkative mode, rambling mode, reluctant explanations, and scene awareness.
- Added an accent selector in the UI and threaded the selected accent through chat and TTS requests. Backend now uses accent profiles to prefer matching Piper/eSpeak voices when available and falls back gracefully when they are not.
- Wired the user-provided pre-made audio clips from `generated_audio/Predone sounds` into the app. Interactions now prefer matching prop/reaction sounds, the phone button uses the pre-made ring and pickup/drop clips, and `/api/speak` now returns short stock clips like `yes`, `no`, `hmm`, and `ho ho ho` before falling back to generated TTS.
- Added a new `voice_finetune` pipeline focused on lightweight Piper voice adaptation/fine-tuning for local use. It includes dataset inspection, manifest bootstrapping, optional ASR transcript filling, audio preparation, train/val splitting, Piper preprocess/train/export wrappers, inference testing, and WSL setup docs/scripts.
- Ran the lightweight parts of that pipeline: generated `voice_finetune/workspace/manifests/dataset_summary.json`, `dataset_inventory.csv`, and a first-pass `manifest.csv`. Current inventory shows 74 MP3 clips, about 2.6 MB total, with only 13 auto-identified speech candidates.
- Replaced `prepare_dataset.py`'s `pydub` dependency with a PyAV + NumPy decoding/resampling path so dataset prep works in the current environment without Python 3.13 `audioop` issues.
- Validation done: HTML parse passed. Full browser screenshot verification was not run from this environment because `node`/`npx` are not installed, so the Playwright loop from the web-game skill is unavailable here.
- Validation done for this pass: backend Python compile passed after prompt/TTS changes.

TODOs / next suggestions:
- Run the app locally and visually check fine alignment of head-to-neck overlap on the actual monitor; the structural fix is in place, but final polish may still need a small scale adjustment per asset crop.
- If the head still feels too separate, split the head art further into upper head + muzzle/jaw for cleaner puppet articulation.
