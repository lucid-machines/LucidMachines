import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";

const manifestUrl = new URL("../release-manifest.json", import.meta.url);
const manifest = JSON.parse(await readFile(manifestUrl, "utf8"));

const headers = {
  Accept: "application/vnd.github+json",
  "X-GitHub-Api-Version": "2022-11-28",
};

if (process.env.GITHUB_TOKEN) {
  headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;
}

const response = await fetch(
  `https://api.github.com/repos/${manifest.repository}/releases/tags/${encodeURIComponent(manifest.tag)}`,
  { headers },
);

if (!response.ok) {
  throw new Error(
    `Could not read GitHub release ${manifest.repository}@${manifest.tag}: ${response.status} ${response.statusText}`,
  );
}

const release = await response.json();
if (release.tag_name !== manifest.tag) {
  throw new Error(`Expected release ${manifest.tag}, received ${release.tag_name}.`);
}

const publishedAssets = new Map(
  release.assets.map((asset) => [
    asset.name,
    typeof asset.digest === "string" ? asset.digest.replace(/^sha256:/, "").toLowerCase() : null,
  ]),
);

const expectedAssets = [
  ...manifest.assets,
  {
    filename: manifest.checksumFilename,
    sha256: manifest.checksumSha256,
    label: "release checksum manifest",
  },
];

for (const expected of expectedAssets) {
  const publishedDigest = publishedAssets.get(expected.filename);
  if (publishedDigest === undefined) {
    throw new Error(`${expected.filename} is referenced by the website but is not published on ${manifest.tag}.`);
  }
  if (publishedDigest === null) {
    throw new Error(`GitHub did not provide a SHA-256 digest for ${expected.filename}.`);
  }
  if (publishedDigest !== expected.sha256.toLowerCase()) {
    throw new Error(
      `${expected.filename} has an out-of-date website digest. Expected ${expected.sha256}, GitHub reports ${publishedDigest}.`,
    );
  }
}

for (const asset of manifest.assets) {
  if (!asset.filename.endsWith(".pdf")) continue;
  for (const relDir of ["../public/papers/", "../papers/"]) {
    const localUrl = new URL(`${relDir}${asset.filename}`, import.meta.url);
    const localBytes = await readFile(localUrl);
    const localDigest = createHash("sha256").update(localBytes).digest("hex").toLowerCase();
    if (localDigest !== asset.sha256.toLowerCase()) {
      throw new Error(
        `Local ${relDir}${asset.filename} digest (${localDigest}) does not match release-manifest.json (${asset.sha256}).`,
      );
    }
  }
}

console.log(`Verified ${expectedAssets.length} published release artifacts and local paper PDFs for ${manifest.repository}@${manifest.tag}.`);
