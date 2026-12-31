import { test, expect } from '@playwright/test';

test('explorer home renders its navigation', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('link', { name: /environments/i }).first()).toBeVisible();
});
