# CatTalk AI — Third-Party Licenses & Attribution

CatTalk AI application code (`src/`, `worker/`, `ml/scripts/`, `e2e/`) is original code authored for this project under the **MIT License**.

All externally sourced datasets, models, icons, and runtime libraries are documented and attributed below:

---

## 1. Pretrained Models & Weights

- **YAMNet (AudioSet-521 MobileNetV1)**
  - Source: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet
  - License: **Apache License 2.0** (Code & Model Weights `yamnet.h5`)
  - AudioSet Ontology Class Labels (`yamnet_class_map.csv`): **Creative Commons Attribution 4.0 International (CC BY 4.0)** / **CC BY-SA 4.0**
- **TensorFlow.js COCO-SSD (`@tensorflow-models/coco-ssd`, optional camera mode)**
  - Source: https://github.com/tensorflow/tfjs-models/tree/master/coco-ssd
  - License: **Apache License 2.0**

---

## 2. Audio Datasets Used for Training & Evaluation (Not Redistributed in Repo)

- **CatMeows: A Publicly-Available Dataset of Cat Vocalizations (`v1.0.2`)**
  - Creators: Luca Andrea Ludovico, Giorgio Presti, Simona Cannas, Monica Battini, Silvana Mattiello (University of Milan)
  - Source: https://zenodo.org/records/4008297 (DOI: `10.5281/zenodo.4008297`)
  - License: **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**
- **ESC-50: Dataset for Environmental Sound Classification**
  - Creator: Karol J. Piczak
  - Source: https://github.com/karolpiczak/ESC-50
  - License: **Creative Commons Attribution-NonCommercial 3.0 Unported (CC BY-NC 3.0)** (ESC-10 subset: **CC BY 3.0**)
- **Cat Sound Classification Dataset V2 (Samples)**
  - Creators: Yagya Raj Pandeya, Dongwhoon Kim, Joonwhoan Lee
  - Source: https://zenodo.org/records/4724180 (DOI: `10.3390/app8101949`)
  - License: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Google Speech Commands v0.02 Test Set**
  - Source: http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz
  - License: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Wikimedia Commons Feline Recordings (Evaluation & Playback Cues)**
  - `public/cues/gentle-purr-pd.wav`: Derived from `File:Purring cat.oga` (Wikimedia Commons, **Public Domain**)
  - `public/cues/soft-greeting-cc0.wav`: Derived from `File:Meow of a Siamese cat - freemaster2.wav` (Wikimedia Commons, **CC0 1.0 Public Domain Dedication**)
  - Additional Wikimedia CC BY-SA 3.0 / 4.0 / CC0 evaluation probes are fetched locally during ML reproduction only and not redistributed.

---

## 3. Core Frontend & ML Libraries

- `onnxruntime-web` — MIT License (Microsoft Corporation)
- `@tensorflow/tfjs` — Apache 2.0
- `react`, `react-dom` — MIT License
- `dexie` — Apache 2.0
- `lucide-react` — ISC License
- `tailwindcss` — MIT License
- `zod` — MIT License
