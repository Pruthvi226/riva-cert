import { expect, test } from "@playwright/test";

test("loads measured results, acquires labels, spends budget and downloads a report", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "OfficeHome dataset" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Loaded model" })).toBeVisible();
  await expect(page.getByRole("meter").first()).toBeVisible();
  await page.getByLabel("Additional label units").fill("1");
  await page.getByRole("button", { name: "Start replay" }).click();
  await expect(page.getByRole("heading", { name: "Entropy replay" })).toBeVisible();
  await page.getByRole("button", { name: "Run acquisition round" }).click();
  await expect(page.getByRole("status")).toContainText("Purchased label");
  await expect(page.getByText("1 / 1 added units")).toBeVisible();
  await expect(page.getByRole("button", { name: "Run acquisition round" })).toBeDisabled();
  const download = page.waitForEvent("download");
  await page.getByRole("link", { name: "Download report" }).click();
  await expect((await download).suggestedFilename()).toMatch(/^riva-replay-\d+\.json$/);

  await page.getByLabel("Policy").selectOption("random");
  await page.getByRole("button", { name: "Start replay" }).click();
  await expect(page.getByRole("heading", { name: "Random replay" })).toBeVisible();
  await page.getByRole("button", { name: "Run acquisition round" }).click();
  await expect(page.getByRole("status")).toContainText("Purchased label");
  await expect(page.getByRole("button", { name: "Entropy · 1/1 units" }).first()).toBeVisible();
});

test("rejects unbounded replay and makes retrying a purchase idempotent", async ({ request }) => {
  const tooLarge = await request.post("/api/replays", { data: { policy: "random", additional_units: 200 } });
  expect(tooLarge.status()).toBe(422);
  const initial = await request.post("/api/replays", { data: { policy: "random", additional_units: 1 } });
  const session = await initial.json();
  const first = await request.post(`/api/replays/${session.id}/round`, { data: { expected_round: 1 } });
  expect(first.ok()).toBeTruthy();
  const retried = await request.post(`/api/replays/${session.id}/round`, { data: { expected_round: 1 } });
  expect(await retried.json()).toEqual(await first.json());
  const exhausted = await request.post(`/api/replays/${session.id}/round`, { data: { expected_round: 2 } });
  expect(exhausted.status()).toBe(409);
});
