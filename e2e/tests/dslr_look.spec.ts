import { expect, test } from '@playwright/test';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const FIXTURES = path.resolve(__dirname, '../fixtures');

test.describe('Photo Studio DSLR Look E2E', () => {
  test('Make it DSLR on face fixture, Compare at 100%, Strength slider, and Portrait->Landscape fallback', async ({
    page,
    isMobile,
  }) => {
    await page.goto('/');
    await page.waitForLoadState('networkidle');
    await page.getByTestId('landing-open-photo-studio-btn').click();
    await expect(page.getByTestId('photo-studio-workspace')).toBeVisible();

    // 1. Upload face fixture and run Make it DSLR
    await page.getByTestId('photo-studio-upload-input').setInputFiles(path.join(FIXTURES, 'photo_face_synthetic.png'));
    await expect(page.getByTestId('before-after-slider')).toBeVisible({ timeout: 15000 });

    await page.getByTestId('chip-make-it-dslr').click();
    if (isMobile) {
      await page.getByTestId('photo-mobile-tools-btn').click();
    }
    await expect(page.getByTestId('dslr-look-panel')).toBeVisible();
    await expect(page.getByTestId('dslr-active-preset-chip')).toHaveText(/Natural DSLR/i);

    // Open Advanced panel and verify steps are visible
    await page.getByTestId('dslr-advanced-toggle').click();
    await expect(page.getByText(/1\. Auto WB & Exposure/i)).toBeVisible();
    await expect(page.getByText(/8\. Color Grade & Vignette/i)).toBeVisible();

    // Wait for initial preview image
    const afterImg = page.getByTestId('before-after-slider').locator('img').nth(1);
    await expect(afterImg).toBeVisible({ timeout: 15000 });
    const previewFull = await afterImg.getAttribute('src');
    expect(previewFull).toBeTruthy();

    // Adjust Strength slider to 0% -> preview updates to a different image
    const strengthSlider = page.getByTestId('dslr-strength-slider').locator('input[type="range"]');
    await strengthSlider.fill('0');
    await strengthSlider.dispatchEvent('change');
    await page.waitForTimeout(600);
    const previewZero = await afterImg.getAttribute('src');
    expect(previewZero).toBeTruthy();
    expect(previewZero).not.toEqual(previewFull);

    if (isMobile) {
      const backdrop = page.locator('.MuiBackdrop-root').last();
      if (await backdrop.isVisible().catch(() => false)) {
        await backdrop.click({ position: { x: 10, y: 10 } });
      }
    }

    // Before/after handle and Compare at 100% toggle work
    await expect(page.getByTestId('before-after-handle')).toBeVisible();
    const compareBtn = page.getByTestId('compare-100-toggle');
    await compareBtn.click();
    await expect(compareBtn).toHaveClass(/MuiChip-filled/);
    await compareBtn.click();
    await expect(compareBtn).toHaveClass(/MuiChip-outlined/);

    // 2. Upload non-face fixture: Portrait DSLR auto-switches to Landscape DSLR
    await page.getByTestId('photo-studio-upload-input').setInputFiles(path.join(FIXTURES, 'sample.png'));
    await expect(page.getByTestId('before-after-slider')).toBeVisible({ timeout: 15000 });
    await page.getByTestId('chip-make-it-dslr').click();
    if (isMobile) {
      await page.getByTestId('photo-mobile-tools-btn').click();
    }
    await page.getByTestId('dslr-preset-portrait').click();
    await expect(page.getByTestId('dslr-auto-landscape-note')).toBeVisible({ timeout: 15000 });
    await expect(page.getByTestId('dslr-active-preset-chip')).toHaveText(/Landscape DSLR/i);
  });
});
