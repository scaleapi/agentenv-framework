import { test, expect } from '@playwright/test';

const COMMANDS = [
  'agent-env up',
  'agent-env env deploy --id <env-id>',
  'agent-env task run --id <task-id>',
];

test('home shows the quick start commands, each with a copy button', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/');

  const card = page.getByRole('region', { name: 'Quick start' });
  await expect(card).toBeVisible();
  for (const command of COMMANDS) {
    await expect(card.getByText(command, { exact: true })).toBeVisible();
    await expect(card.getByRole('button', { name: `Copy ${command}` })).toBeVisible();
  }

  await card.getByRole('button', { name: `Copy ${COMMANDS[0]}` }).click();
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText())).toBe(COMMANDS[0]);
});
