import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "vite";
import react from "@vitejs/plugin-react";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const websiteDir = path.resolve(__dirname, "..");
const distHtmlPath = path.join(websiteDir, "dist", "index.html");
const ssrOutDir = path.join(websiteDir, ".ssr-tmp");

const APP_PLACEHOLDER = "<!--app-html-->";

try {
  await build({
    root: websiteDir,
    configFile: false,
    logLevel: "warn",
    plugins: [react()],
    resolve: {
      alias: {
        "@": path.resolve(websiteDir, "src"),
      },
    },
    build: {
      ssr: path.resolve(websiteDir, "src", "entry-server.tsx"),
      outDir: ssrOutDir,
      emptyOutDir: true,
    },
  });

  const serverEntryPath = path.join(ssrOutDir, "entry-server.js");
  const { render } = await import(pathToFileURL(serverEntryPath).href);
  if (typeof render !== "function") {
    throw new Error("SSR bundle did not export a render() function.");
  }

  const template = await fs.readFile(distHtmlPath, "utf8");
  if (!template.includes(APP_PLACEHOLDER)) {
    throw new Error(`Expected ${APP_PLACEHOLDER} placeholder in ${distHtmlPath}.`);
  }

  const appHtml = render();
  const renderedHtml = template.replace(APP_PLACEHOLDER, () => appHtml);

  const requiredMarkers = [
    "<header",
    "<main",
    "<footer",
    "Junkie",
    "CentroidSteer",
    "Polysom Studio",
    "max-image-preview:large",
  ];
  for (const marker of requiredMarkers) {
    if (!renderedHtml.includes(marker)) {
      throw new Error(`Prerendered HTML is missing expected marker: ${marker}`);
    }
  }

  if (renderedHtml.includes("<div hidden>") || renderedHtml.includes(APP_PLACEHOLDER)) {
    throw new Error("Prerendered HTML still contains hidden stub or unreplaced placeholder.");
  }

  await fs.writeFile(distHtmlPath, renderedHtml, "utf8");
  console.log(`Prerendered full site into ${path.relative(websiteDir, distHtmlPath)} (${renderedHtml.length} bytes).`);
} finally {
  await fs.rm(ssrOutDir, { recursive: true, force: true });
}
