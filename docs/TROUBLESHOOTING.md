# CatTalk AI — Troubleshooting Guide

### 1. Microphone Permission Denied on iPhone Safari
- **Cause:** Safari requires HTTPS (or `localhost`), user tap gesture, and Settings → Safari → Microphone set to **Allow** or **Ask**.
- **Fix:** Ensure the URL starts with `https://`, tap the central microphone button directly, and check iOS Settings → Safari → Microphone. You can also upload `.m4a` / `.wav` / `.mp3` files via **Analyze Audio File**.

### 2. "Listening stopped because the app left the foreground"
- **Cause:** iOS Safari and iOS Home Screen PWAs automatically suspend microphone streams when the screen locks or another app moves to the foreground.
- **Fix:** Keep CatTalk AI in the foreground during Live Listening sessions, or record focused single clips.

### 3. Audio Cue Plays No Sound on iPhone
- **Cause:** iPhone hardware Silent/Ring switch mutes Web Audio / media elements in some configurations, or device volume is turned down, or the 4-second anti-startle cooldown is active.
- **Fix:** Flip the side Ring/Silent switch off, wait for the 4s cooldown timer, or verify **"She seemed startled (Pause playback)"** is not turned on.

### 4. Camera Mode Reports "Lighting too dim" or "No clear cat bounding box"
- **Cause:** Local COCO-SSD requires adequate indoor lighting and a recognizable cat silhouette without heavy occlusion.
- **Fix:** Increase room light slightly or use the **Scottish Fold-Adapted Manual Observation Checklist** directly without camera access.

### 5. Storage Quota Reached (`QuotaExceededError`)
- **Cause:** Storing many raw WAV clips in IndexedDB can approach Safari's browser storage allocation.
- **Fix:** Open **Profile**, export a JSON backup via **Export All Data**, toggle **Store raw audio clips locally** OFF (keeps compact 1024-dim embeddings & acoustic features while skipping raw blobs), or clear older unused recordings.

### 6. Model Loading Error Offline
- **Cause:** Browser cache was cleared or app was opened offline before models finished caching on first visit.
- **Fix:** Connect briefly to Wi-Fi, open the app, wait for **Profile → Offline & Local Storage** to display `ONNX Models Ready`, then disconnect.
