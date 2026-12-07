import { expect, test } from '@playwright/test';

test.describe('CatTalk AI — iPhone PWA & End-to-End Verification', () => {
  test('renders mobile-first home layout without horizontal overflow and verifies PWA metadata', async ({
    page,
  }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'CatTalk AI' })).toBeVisible();
    await expect(page.getByText('Understand her world. Speak her way.')).toBeVisible();
    await expect(page.getByText('Record her voice to understand what she might need.')).toBeVisible();
    await expect(page.getByText('Send her a message using gentle cat-like sounds.')).toBeVisible();

    // Preconfigured female Scottish Fold profile
    await expect(page.getByText(/Domestic cat · Scottish Fold · Female/i)).toBeVisible();

    // Verify no horizontal overflow on iPhone 390px viewport
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > window.innerWidth
    );
    expect(overflow).toBe(false);

    // Verify PWA manifest & apple-touch-icon are reachable
    const manifestRes = await page.request.get('/manifest.webmanifest');
    expect(manifestRes.status()).toBe(200);
    const manifest = await manifestRes.json();
    expect(manifest.display).toBe('standalone');
    expect(manifest.short_name).toBe('CatTalk AI');

    const iconRes = await page.request.get('/icons/apple-touch-icon.png');
    expect(iconRes.status()).toBe(200);
  });

  test('supports Talk to Her cue mapping, unsupported message guidance, and Conversation persistence', async ({
    page,
  }) => {
    await page.goto('/');

    const input = page.getByLabel('Message for your cat');
    await input.fill('Hello, my baby');
    await page.getByLabel('Prepare gentle cat cue').click();

    await expect(page.getByText('Friendly greeting')).toBeVisible();
    await expect(page.getByText(/slow-blink/i)).toBeVisible();
    await expect(page.getByRole('button', { name: 'Play Sound' })).toBeVisible();

    // Unsupported abstract command must recommend familiar voice instead
    await input.fill('Schedule my tax report for Tuesday morning');
    await page.getByLabel('Prepare gentle cat cue').click();
    await expect(page.getByText('Abstract or command message')).toBeVisible();
    await expect(page.getByText(/Familiar human voice \+ gesture recommended/i)).toBeVisible();

    // Verify messages persisted to Conversation tab
    await page.getByRole('button', { name: 'Conversation' }).click();
    await expect(page.getByText('Hello, my baby')).toBeVisible();
    await expect(page.getByText('Schedule my tax report for Tuesday morning')).toBeVisible();
  });

  test('handles microphone and camera permission denial gracefully without crashing', async ({
    page,
    context,
  }) => {
    await context.clearPermissions();
    await page.addInitScript(() => {
      Object.defineProperty(navigator, 'mediaDevices', {
        configurable: true,
        value: {
          getUserMedia: () => Promise.reject(new DOMException('Permission denied', 'NotAllowedError')),
        },
      });
    });

    await page.goto('/');
    await page.getByLabel('Start recording her voice').click();
    await expect(page.getByText(/Permission denied|Microphone permission/i)).toBeVisible();

    // Camera permission denied -> fallback to manual Scottish Fold observation guide
    await page.getByRole('button', { name: 'Learn' }).click();
    await page.getByLabel('Enable local camera framing check').click();
    await expect(page.getByText(/Camera unavailable|Permission denied/i)).toBeVisible();
    await expect(page.getByText(/Scottish Fold Ear Adaptation/i)).toBeVisible();
  });

  test('loads real ONNX models and classifies an uploaded WAV audio clip end-to-end', async ({
    page,
  }) => {
    await page.goto('/');
    // Upload verified public domain purr cue through file analysis input to test full browser ONNX pipeline
    const fileInput = page.getByLabel('Upload audio clip for analysis');
    await fileInput.setInputFiles('public/cues/gentle-purr-pd.wav');

    // Wait for local ONNX inference result card
    await expect(page.getByLabel('Interpretation result')).toBeVisible({ timeout: 30000 });
    await expect(page.getByText(/Observed sound:/i)).toBeVisible();
    await expect(page.getByText(/purr/i).first()).toBeVisible();

    // Inspect telemetry & spectrogram
    await page.getByRole('button', { name: /Inspect acoustic telemetry/i }).click();
    await expect(page.getByLabel('Log-Mel spectrogram (125 to 7500 Hz)')).toBeVisible();

    // Submit owner feedback ('Incorrect' -> choose observation)
    await page.getByRole('button', { name: 'Incorrect' }).click();
    await page.getByRole('button', { name: 'Save Personal Example' }).click();
    await expect(page.getByText(/Saved: incorrect/i)).toBeVisible();
  });

  test('activates Scottish Fold urgent wellbeing banner override and verifies profile export/wipe', async ({
    page,
  }) => {
    await page.goto('/');

    // Go to Insights -> Wellbeing -> log urgent symptom
    await page.getByRole('button', { name: 'Insights' }).click();
    await page.getByRole('button', { name: 'Wellbeing' }).click();
    await page.getByLabel(/Difficulty breathing/i).check();
    await page.getByRole('button', { name: 'Log Wellbeing Observation' }).click();
    await expect(page.getByText(/URGENT VETERINARY CARE ADVISED/i)).toBeVisible();

    // Return to Home -> safety override banner must be visible at top
    await page.getByRole('button', { name: 'Home' }).click();
    await expect(page.getByRole('alert')).toContainText(/Urgent Veterinary Assessment Needed/i);

    // Edit Profile name and test full wipe
    await page.getByRole('button', { name: 'Profile', exact: true }).click();
    const nameInput = page.getByLabel('Name');
    await nameInput.fill('Elli');
    await page.getByRole('button', { name: 'Save Profile & Routine Memory' }).click();
    await expect(page.getByText(/Profile and behavioral memory saved/i)).toBeVisible();

    await page.getByRole('button', { name: 'Delete All Data' }).click();
    await page.getByRole('button', { name: 'Confirm Permanent Wipe' }).click();
    await expect(page.getByText(/All personal data deleted permanently/i)).toBeVisible();
  });

  test('remains functional offline after initial load', async ({ page, context }) => {
    await page.goto('/');
    await expect(page.getByRole('heading', { name: 'CatTalk AI' })).toBeVisible();

    await context.setOffline(true);
    await expect(page.getByText('Offline')).toBeVisible();

    await page.getByLabel('Message for your cat').fill('Come here');
    await page.getByLabel('Prepare gentle cat cue').click();
    await expect(page.getByText('Gentle attention invitation')).toBeVisible();

    await context.setOffline(false);
  });
});
