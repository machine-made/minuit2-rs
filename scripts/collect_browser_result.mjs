import puppeteer from "../target/tools/npm/node_modules/puppeteer-core/lib/puppeteer/puppeteer-core.js";
const browser = await puppeteer.launch({
  executablePath: process.env.CHROMIUM || "/usr/bin/chromium",
  headless: true,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
try {
  const page = await browser.newPage();
  await page.goto(process.argv[2]);
  await page.waitForFunction(
    () => document.querySelector("#result")?.textContent !== "waiting",
    { timeout: 120000 },
  );
  console.log(await page.$eval("#result", (element) => element.textContent));
} finally {
  await browser.close();
}
